"""Attention pooling and client-wise federated router training."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .adapters import N


class AttnPoolMLPRouter(nn.Module):
    def __init__(self, d_model: int, n_out: int = N, hidden: int = 256):
        super().__init__()
        self.q = nn.Parameter(torch.randn(d_model) * (1.0 / math.sqrt(d_model)))
        self.ln = nn.LayerNorm(d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_out),
        )

    def forward(self, seqs: list[torch.Tensor], device: torch.device) -> torch.Tensor:
        pooled = []
        scale = 1.0 / math.sqrt(self.q.numel())
        for s in seqs:
            h = self.ln(s.to(device=device, dtype=torch.float32))
            attn = F.softmax(torch.matmul(h, self.q) * scale, dim=0)
            pooled.append(torch.matmul(attn, h))
        return self.net(torch.stack(pooled, dim=0))


def make_router(width, seed, device):
    torch.manual_seed(seed + 7200 + 7700)
    # Preserve the parameter initialization stream used for both backbones.
    nn.Linear(width, 256)
    nn.Linear(256, N)
    return AttnPoolMLPRouter(width, n_out=N).to(device)


def pack(seqs, dev):
    lengths = torch.tensor([len(x) for x in seqs], device=dev)
    x = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True).to(dev, dtype=torch.float32)
    mask = torch.arange(x.size(1), device=dev)[None, :] < lengths[:, None]
    # Affine terms are applied after pooling, so normalized token states can be cached.
    return F.layer_norm(x, (x.size(-1),)), mask


def logits(params, pack, idx, arm=slice(None)):
    x, mask = pack
    x = x.index_select(0, idx)
    mask = mask.index_select(0, idx)
    q, scale, bias = [params[k][arm] for k in ("q", "ln.weight", "ln.bias")]
    # ln.bias dot q is constant across tokens and cancels inside softmax.
    a = (x @ (q * scale).T) / math.sqrt(x.size(-1))
    a = a.masked_fill(~mask[:, :, None], -torch.inf).softmax(1)
    z = torch.bmm(a.transpose(1, 2), x).transpose(0, 1) * scale[:, None, :] + bias[:, None, :]
    for k in ("net.0", "net.2"):
        z = (
            torch.bmm(z, params[k + ".weight"][arm].transpose(1, 2))
            + params[k + ".bias"][arm][:, None, :]
        )
        if k == "net.0":
            z = F.gelu(z)
    return z


def router_round(params, packed, labels, active, lr, dev, rng):
    mass = sum(len(labels[c]) for c in active)
    local = {k: torch.nn.Parameter(t.detach().clone()) for k, t in params.items()}
    acc = {k: torch.zeros_like(t) for k, t in params.items()}
    for c in active:
        y = labels[c]
        n = len(y)
        with torch.no_grad():
            for k, t in local.items():
                t.copy_(params[k])
        opt = torch.optim.AdamW(
            list(local.values()), lr=lr, weight_decay=1e-4, fused=dev.type == "cuda"
        )
        # Preserve the original stream of minibatches for the attention router.
        rng.integers(0, n, size=(30, min(n, 32)))
        inds = torch.as_tensor(rng.integers(0, n, size=(30, min(n, 32))), device=dev)
        for ids in inds.unbind():
            opt.zero_grad(set_to_none=True)
            pred = logits(local, packed[c], ids)[0]
            loss = torch.nn.functional.cross_entropy(pred, y[ids])
            loss.backward()
            opt.step()
        with torch.no_grad():
            for k, t in local.items():
                acc[k].add_(t, alpha=n / mass)
    assert torch.isfinite(loss) and all(torch.isfinite(t).all() for t in acc.values())
    return acc


@torch.no_grad()
def predict(router, seqs, device):
    return np.concatenate(
        [router(seqs[i : i + 64], device).argmax(1).cpu().numpy() for i in range(0, len(seqs), 64)]
    )
