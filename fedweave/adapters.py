"""Rank allocation, local adapter updates and sample-weighted aggregation."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from . import model as core

MAX_LENGTH = 1024
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 48
GRAD_CLIP = 1.0
SIG_LR = 3e-4


RANKS = (7, 1, 1, 1, 1, 1)
ALPHAS = (14, 2, 2, 2, 2, 2)


def install(model):
    # The original module uses independent parameter tensors and a single scaling.
    # With alpha/r = 2 for every branch the original forward needs no changes.
    layers = [m for m in model.modules() if isinstance(m, core.MultiExpertLoRALinear)]
    assert layers
    for layer in layers:
        assert layer.rank == 7 and layer.scaling == 2.0 and layer.num_experts == len(RANKS)
        for k, r in enumerate(RANKS):
            if k:
                layer.lora_A_experts[k] = torch.nn.Parameter(
                    layer.lora_A_experts[k][:r, :].detach().clone()
                )
                layer.lora_B_experts[k] = torch.nn.Parameter(
                    layer.lora_B_experts[k][:, :r].detach().clone()
                )
            assert layer.lora_A_experts[k].shape == (r, layer.in_features)
            assert layer.lora_B_experts[k].shape == (layer.out_features, r)
            assert layer.scaling == ALPHAS[k] / r
    counts = [
        sum(m.lora_A_experts[k].numel() + m.lora_B_experts[k].numel() for m in layers)
        for k in range(len(RANKS))
    ]
    assert counts == [r * counts[1] for r in RANKS]
    return counts


def initialize(model, seed):
    # Use zero B and the same seeded A for every residual expert.
    trunk = get_expert_sd(model, 0)
    template = {
        k: (t[:1, :] if "lora_A_experts" in k else t[:, :1]).clone() for k, t in trunk.items()
    }
    one = make_zero_expert_sd(template, target_eid=1, seed_val=seed + 555)
    residual = {}
    for k in range(1, len(RANKS)):
        values = core.remap_adapter_state(
            one,
            source_adapter_name=core.adapter_name_for_cluster(1),
            target_adapter_name=core.adapter_name_for_cluster(k),
        )
        expected = get_expert_sd(model, k)
        assert values.keys() == expected.keys() and all(
            v.shape == expected[n].shape for n, v in values.items()
        )
        load_expert_sd(model, k, values)
        residual[k] = values
    assert all(
        not torch.count_nonzero(x)
        for sd in [trunk, *residual.values()]
        for n, x in sd.items()
        if "lora_B_experts" in n
    )
    return {"trunk": trunk, "res": residual}


K = len(RANKS) - 1
N = K + 1


def clone_sd(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


def get_expert_sd(model: nn.Module, eid: int) -> dict[str, torch.Tensor]:
    return clone_sd(core.get_adapter_state(model, core.adapter_name_for_cluster(eid)))


def load_expert_sd(model: nn.Module, eid: int, sd: dict[str, torch.Tensor]) -> None:
    core.load_adapter_state(model, sd)


def make_zero_expert_sd(
    base_sd: dict[str, torch.Tensor], target_eid: int, seed_val: int
) -> dict[str, torch.Tensor]:
    remapped = core.remap_adapter_state(
        base_sd,
        source_adapter_name=core.adapter_name_for_cluster(0),
        target_adapter_name=core.adapter_name_for_cluster(target_eid),
    )
    gen = torch.Generator().manual_seed(int(seed_val))
    out: dict[str, torch.Tensor] = {}
    for k, v in remapped.items():
        if "lora_B_experts" in k:
            out[k] = torch.zeros_like(v)
        elif "lora_A_experts" in k:
            t = torch.empty_like(v, dtype=torch.float32)
            bound = 1.0 / math.sqrt(t.shape[1])
            t.uniform_(-bound, bound, generator=gen)
            out[k] = t.to(dtype=v.dtype)
        else:
            out[k] = v.clone()
    return out


def set_trainable_experts(
    model: nn.Module,
    eids: Sequence[int],
    *,
    b_only: bool = False,
) -> list[nn.Parameter]:
    allowed = {int(e) for e in eids}
    params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        keep = False
        for a in allowed:
            if core._matches_expert_param_name(name, "lora_B_experts", a):
                keep = True
                break
            if (not b_only) and core._matches_expert_param_name(name, "lora_A_experts", a):
                keep = True
                break
        p.requires_grad = keep
        if keep:
            params.append(p)
    return params


def fedavg_states(
    states: list[dict[str, torch.Tensor]], weights: list[float]
) -> dict[str, torch.Tensor]:
    total = float(sum(weights))
    w_norm = (
        [1.0 / len(states)] * len(states) if total <= 0 else [float(w) / total for w in weights]
    )
    out: dict[str, torch.Tensor] = {}
    for k in states[0]:
        acc = torch.zeros_like(states[0][k], dtype=torch.float32)
        for sd, w in zip(states, w_norm):
            acc.add_(sd[k].float(), alpha=w)
        out[k] = acc.to(dtype=states[0][k].dtype)
    return out


def to_examples(rows: list[dict[str, Any]]) -> list[core.Example]:
    return [
        core.Example(task=r["task"], prompt=r["prompt"], target=r["target"], meta=r.get("meta", {}))
        for r in rows
    ]


def build_eos_collate(tokenizer, max_length: int):
    core.ensure_tokenizer_padding(tokenizer)
    pad_id = int(tokenizer.pad_token_id)
    eos_id = tokenizer.eos_token_id

    def _pad(seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            n = len(s)
            if n > 0:
                ids[i, :n] = torch.tensor(s, dtype=torch.long)
                mask[i, :n] = 1
        return ids, mask

    def collate(examples: list[core.Example]) -> core.Batch:
        p_seqs, f_seqs = [], []
        for ex in examples:
            p_txt = core.render_prompt(ex.prompt, add_generation_prompt=True)
            f_txt = core.render_prompt(ex.prompt, assistant_text=ex.target)
            p_ids = list(
                core.encode_text_cached(
                    tokenizer, p_txt, max_length=max_length, add_special_tokens=True
                )
            )
            f_ids = list(
                core.encode_text_cached(
                    tokenizer, f_txt, max_length=max_length - 1, add_special_tokens=True
                )
            )
            if eos_id is not None and (not f_ids or f_ids[-1] != int(eos_id)):
                f_ids.append(int(eos_id))
            p_seqs.append(p_ids)
            f_seqs.append(f_ids)
        input_ids, attention_mask = _pad(f_seqs)
        query_input_ids, query_attention_mask = _pad(p_seqs)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        for i in range(labels.size(0)):
            seq_len = int(attention_mask[i].sum().item())
            p_len = min(int(query_attention_mask[i].sum().item()), seq_len)
            labels[i, :p_len] = -100
        return core.Batch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            query_input_ids=query_input_ids,
            query_attention_mask=query_attention_mask,
        )

    return collate


def route_arrays(routes, n):
    a = np.zeros((len(routes), n), np.float32)
    a[:, 0] = 1
    a[np.arange(len(routes)), np.array(routes, dtype=int)] = 1
    return a


def update(model, collate, clients, active, state, dev, seed, i, lr):
    prior = {0: state["trunk"], **state["res"]}
    assert set(prior) == set(range(N))
    updates = defaultdict(list)
    weights = defaultdict(list)
    for cid in active:
        exs = to_examples(clients[cid]["examples"])
        for k, sd in prior.items():
            load_expert_sd(model, k, sd)
        local_seed = seed + 7200 + i * 10000 + cid * 100
        y = state["assignments"][cid].numpy()
        assert len(y) == len(exs) and 1 <= int(y.min()) <= int(y.max()) <= K
        params = set_trainable_experts(model, list(range(N)), b_only=False)
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        rng = np.random.default_rng(local_seed)
        model.train()
        touched = set()
        for step in range(8):
            idx = rng.choice(len(exs), size=BATCH_SIZE, replace=False)
            batch = core.move_batch_to_device(collate([exs[int(j)] for j in idx]), dev)
            routes = y[idx]
            touched.update(map(int, routes))
            ids = sorted({0, *map(int, routes)})
            weights_batch = torch.as_tensor(route_arrays(routes, N), device=dev)
            optimizer.zero_grad(set_to_none=True)
            with core.layerwise_lora_routing_context(
                weights=weights_batch, default_expert=ids[-1], active_experts=ids
            ):
                pred = model(
                    input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False
                )
                loss = core.compute_ce_loss(pred.logits, batch.labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            optimizer.step()
            del pred, loss
        for k in sorted(touched):
            updates[k].append(get_expert_sd(model, k))
            weights[k].append(float((y == k).sum()))
        updates[0].append(get_expert_sd(model, 0))
        weights[0].append(float(len(exs)))
    nxt = {
        k: (fedavg_states(updates[k], weights[k]) if updates[k] else sd) for k, sd in prior.items()
    }
    return {"trunk": nxt.pop(0), "res": nxt, "assignments": state["assignments"]}
