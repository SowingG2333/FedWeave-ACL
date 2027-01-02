"""Greedy generation and macro averages on the standard FedClash test set."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from statistics import mean
from typing import Any

import numpy as np
import torch
from torch import nn

from . import adapters
from . import model as core
from .adapters import N, route_arrays
from .data import TASKS, TEST_LANGS, TRAIN_LANGS
from .discovery import prompt_features
from .metrics import score_example
from .router import predict

GEN_BUDGET = {
    "extractive_qa": 32,
    "json_ner": 96,
    "massive_action": 80,
    "symbolic_math": 160,
    "logic_nli": 16,
}


@torch.inference_mode()
def greedy_generate_left_padded(
    model: nn.Module,
    tokenizer,
    user_prompts: Sequence[str],
    *,
    max_new_tokens: int,
    max_length: int,
    device: torch.device,
) -> list[str]:
    model.eval()
    prompt_texts = [core.render_prompt(p, add_generation_prompt=True) for p in user_prompts]
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        enc = tokenizer(
            prompt_texts,
            padding=True,
            truncation=True,
            max_length=int(max_length),
            return_tensors="pt",
        )
    finally:
        tokenizer.padding_side = orig_side
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    output = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=int(max_new_tokens),
        do_sample=False,
        num_beams=1,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    in_len = input_ids.size(1)
    return [
        tokenizer.decode(output[i][in_len:], skip_special_tokens=True).strip()
        for i in range(output.size(0))
    ]


@torch.inference_mode()
def generate_and_score(
    model: torch.nn.Module,
    tokenizer,
    rows: list[dict[str, Any]],
    weight_mat: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    scores = np.zeros(len(rows), dtype=np.float64)
    by_task: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_task[r["task"]].append(i)
    for task, idxs in by_task.items():
        budget = GEN_BUDGET[task]
        for st in range(0, len(idxs), adapters.EVAL_BATCH_SIZE):
            sub_idx = idxs[st : st + adapters.EVAL_BATCH_SIZE]
            prompts = [rows[i]["prompt"] for i in sub_idx]
            w = torch.tensor(weight_mat[sub_idx], device=device, dtype=torch.float32)
            active = [
                int(e) for e in range(w.size(1)) if float(w[:, e].abs().max().item()) > 1e-6
            ] or [0]
            with core.layerwise_lora_routing_context(
                weights=w, default_expert=active[-1], active_experts=active
            ):
                preds = greedy_generate_left_padded(
                    model,
                    tokenizer,
                    prompts,
                    max_new_tokens=budget,
                    max_length=adapters.MAX_LENGTH,
                    device=device,
                )
            for i, pred in zip(sub_idx, preds):
                scores[i] = score_example(task, pred, rows[i]["target"], meta=rows[i].get("meta"))[
                    "main"
                ]
    return scores


def summarize(rows, scores):
    if len(rows) != len(scores) or Counter(x["task"] for x in rows) != Counter(
        {t: 96 for t in TASKS}
    ):
        raise ValueError("Expected 96 examples per task in this evaluation view")
    result = {
        t: 100 * mean(float(y) for x, y in zip(rows, scores) if x["task"] == t) for t in TASKS
    }
    if not all(math.isfinite(y) for y in result.values()):
        raise ValueError("Nonfinite score")
    return {"by_task": result, "macro": mean(result.values())}


@torch.inference_mode()
def evaluate(model, tokenizer, router, views, device):
    router.eval()
    results = {}
    for lang in TEST_LANGS:
        rows = views[lang]
        seqs = prompt_features(model, tokenizer, rows, device, middle=True)
        routes = predict(router, seqs, device)
        scores = generate_and_score(model, tokenizer, rows, route_arrays(routes, N), device)
        results[lang] = summarize(rows, scores)
    results["seen"] = mean(results[lang]["macro"] for lang in TRAIN_LANGS)
    return results
