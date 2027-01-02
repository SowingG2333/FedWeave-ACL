"""Frozen prompt features and one-time expert alignment by probe updates."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import nn

from . import adapters
from . import model as core
from .adapters import EVAL_BATCH_SIZE, MAX_LENGTH, K, N


def _layerwise_b_signatures(sd: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    """Return list of L2-normalized flattened LoRA-B tensors sorted by layer key."""
    vecs = []
    for k in sorted(sd.keys()):
        if "lora_B_experts" in k:
            v = sd[k].float().reshape(-1)
            n = float(v.norm().item())
            vecs.append(v / max(n, 1e-12))
    return vecs


@torch.inference_mode()
def prompt_features(
    model: nn.Module,
    tokenizer,
    rows: list[dict[str, Any]],
    device: torch.device,
    *,
    middle: bool = False,
    max_seq_pool: int = 128,
) -> np.ndarray | list[torch.Tensor]:
    """Return final-layer means for local clustering or middle-layer sequences for routing."""
    model.eval()
    base_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base_lm, "model", None) or getattr(base_lm, "transformer", None)
    prompts = [core.render_prompt(r["prompt"], add_generation_prompt=True) for r in rows]
    means: list[np.ndarray] = []
    seqs: list[torch.Tensor] = []
    with model.disable_adapter():
        for start in range(0, len(prompts), EVAL_BATCH_SIZE):
            chunk = prompts[start : start + EVAL_BATCH_SIZE]
            enc = tokenizer(
                chunk, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LENGTH
            )
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)
            out = backbone(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=middle,
                use_cache=False,
                return_dict=True,
            )
            hs = (
                out.hidden_states[model.config.num_hidden_layers // 2]
                if middle
                else out.last_hidden_state
            )
            if not middle:
                mask_f = attn_mask.unsqueeze(-1).to(hs.dtype)
                mean_v = (hs * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
                means.append(mean_v.float().cpu().numpy())
            else:
                for b in range(hs.size(0)):
                    h_b = hs[b][attn_mask[b].bool()]
                    vlen = int(h_b.size(0))
                    if vlen > max_seq_pool:
                        idx = torch.linspace(0, vlen - 1, max_seq_pool, device=hs.device).long()
                        h_b = h_b.index_select(0, idx)
                    seqs.append(h_b.to(torch.float16).cpu())
    return seqs if middle else np.concatenate(means, axis=0)


def cluster_signatures_weighted_spectral(
    sim_mat: np.ndarray, sizes: np.ndarray, k_experts: int, seed: int = 42
) -> np.ndarray:
    """Size-weighted spectral clustering on M x M cosine similarity matrix.

    Weight the final k-means step by the number of examples in each local cluster.
    """
    # Shift cosine similarity to non-negative affinity [0, 2] and build normalized Laplacian eigenvectors
    aff = np.clip(sim_mat, -1.0, 1.0).astype(np.float64) + 1.0
    np.fill_diagonal(aff, 2.0)
    deg = aff.sum(axis=1)
    inv_sqrt_d = 1.0 / np.sqrt(np.clip(deg, 1e-8, None))
    norm_aff = (inv_sqrt_d[:, None] * aff) * inv_sqrt_d[None, :]
    norm_aff = 0.5 * (norm_aff + norm_aff.T)
    _eigvals, eigvecs = np.linalg.eigh(norm_aff)
    # Top-k eigenvectors (largest eigenvalues)
    top_k = eigvecs[:, -k_experts:]
    # Row-normalize spectral coordinates (Ng-Jordan-Weiss)
    row_norms = np.linalg.norm(top_k, axis=1, keepdims=True)
    emb = top_k / np.clip(row_norms, 1e-8, None)

    km = KMeans(n_clusters=k_experts, random_state=seed, n_init=30)
    km.fit(emb, sample_weight=sizes.astype(np.float64))
    return km.labels_.astype(np.int64)


def discover(model, tokenizer, collate, device, clients, seed):
    """Fit shared-A probes once. Keep only the per-example assignments."""
    client_embs = [prompt_features(model, tokenizer, c["examples"], device) for c in clients]
    warm_e0 = adapters.get_expert_sd(model, 0)
    shared_a_e1_sd = adapters.make_zero_expert_sd(warm_e0, target_eid=1, seed_val=seed + 555)
    seed_base = seed + 5500
    k_experts = K
    n_routes = N
    overcluster_mult = 2
    sig_steps = 4
    records = []
    for cid, (c, embs) in enumerate(zip(clients, client_embs)):
        e16 = embs.astype(np.float16).astype(np.float32)
        k_loc = min(
            overcluster_mult * k_experts, max(2, len(e16) // 8), len(np.unique(e16, axis=0))
        )
        km = KMeans(n_clusters=k_loc, random_state=0, n_init=10).fit(e16)
        labels = km.labels_.astype(np.int64)
        exs = adapters.to_examples(c["examples"])
        for lc in range(k_loc):
            idxs = [i for i, lb in enumerate(labels.tolist()) if lb == lc]
            if not idxs:
                continue
            sub_exs = [exs[i] for i in idxs]
            adapters.load_expert_sd(model, 0, warm_e0)
            adapters.load_expert_sd(model, 1, shared_a_e1_sd)
            params = adapters.set_trainable_experts(model, [1], b_only=True)
            opt = torch.optim.AdamW(params, lr=adapters.SIG_LR, weight_decay=0.0)
            rng = np.random.default_rng(seed_base + cid * 100 + lc)
            model.train()
            n_sub = len(sub_exs)
            for _ in range(sig_steps):
                bs = min(adapters.BATCH_SIZE, n_sub)
                bi = (
                    rng.integers(0, n_sub, size=bs)
                    if n_sub < adapters.BATCH_SIZE
                    else rng.choice(n_sub, size=bs, replace=False)
                )
                batch = core.move_batch_to_device(collate([sub_exs[int(i)] for i in bi]), device)
                w = torch.zeros((bs, n_routes), device=device, dtype=torch.float32)
                w[:, 0] = 1.0
                w[:, 1] = 1.0
                opt.zero_grad(set_to_none=True)
                with core.layerwise_lora_routing_context(
                    weights=w, default_expert=1, active_experts=[0, 1]
                ):
                    out = model(
                        input_ids=batch.input_ids,
                        attention_mask=batch.attention_mask,
                        use_cache=False,
                    )
                    loss = core.compute_ce_loss(out.logits, batch.labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, adapters.GRAD_CLIP)
                opt.step()
                del loss, out
            sd_c = adapters.get_expert_sd(model, 1)
            records.append(
                {
                    "cid": cid,
                    "lc": lc,
                    "size": len(idxs),
                    "idxs": idxs,
                    "sigs": _layerwise_b_signatures(sd_c),
                }
            )

    m = len(records)
    n_layers = len(records[0]["sigs"])
    sim_avg = torch.zeros((m, m), dtype=torch.float32)
    for li in range(n_layers):
        lm = torch.stack([rec["sigs"][li] for rec in records], dim=0)
        sim_avg.add_(lm @ lm.T)
    sim_avg.div_(float(max(1, n_layers)))
    sizes = np.array([rec["size"] for rec in records], dtype=np.float64)
    g_labels = cluster_signatures_weighted_spectral(
        sim_avg.numpy(), sizes, k_experts=k_experts, seed=seed_base % 10000
    )

    assignments = [torch.zeros(len(c["examples"]), dtype=torch.long) for c in clients]
    for rec, label in zip(records, g_labels):
        assignments[rec["cid"]][rec["idxs"]] = int(label) + 1
    if set(torch.cat(assignments).tolist()) != set(range(1, N)):
        raise RuntimeError("Incomplete expert assignment")
    return assignments
