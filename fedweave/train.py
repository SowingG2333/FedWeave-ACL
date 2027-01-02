"""Train FedWeave on one partition, then evaluate the final global model."""

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import adapters, model
from .data import PARTITIONS, clients_for, test_views
from .discovery import discover, prompt_features
from .evaluate import evaluate
from .router import make_router, pack, router_round

ROUNDS = 25


def participation(seed):
    # Use the same random stream across partitions and backbones.
    rng = np.random.default_rng(seed * 1000 + sum(map(ord, "skewed_xl_orth")))
    return [sorted(rng.choice(32, 16, replace=False).tolist()) for _ in range(ROUNDS)]


def cosine_lr(peak, i):
    """Use zero-based rounds, from the peak to 10% of the peak."""
    return peak * (0.1 + 0.9 * (1 + math.cos(math.pi * i / (ROUNDS - 1))) / 2)


def build(model_path, rank, seed):
    model.set_all_seeds(seed)
    backbone, tokenizer = model.build_backbone(model_path, rank, adapters.N)
    collate = adapters.build_eos_collate(tokenizer, adapters.MAX_LENGTH)
    return backbone, tokenizer, collate


def align(model_path, clients, seed):
    probe, tokenizer, collate = build(model_path, 2, seed)
    return discover(probe, tokenizer, collate, next(probe.parameters()).device, clients, seed)


def train(backbone, tokenizer, collate, router, clients, assignments, seed):
    device = next(backbone.parameters()).device
    state = adapters.initialize(backbone, seed)
    state["assignments"] = assignments
    # The router only sees frozen middle-layer prompt states. Cache these once.
    packed = [
        pack(prompt_features(backbone, tokenizer, c["examples"], device, middle=True), device)
        for c in clients
    ]
    labels = [y.to(device) for y in assignments]
    params = {k: t.detach().clone().unsqueeze(0) for k, t in router.named_parameters()}
    rng = np.random.default_rng(seed + 7200 + 7700)
    torch.manual_seed(seed + 7200)
    for i, active in enumerate(participation(seed)):
        state = adapters.update(
            backbone, collate, clients, active, state, device, seed, i, cosine_lr(4e-4, i)
        )
        params = router_round(params, packed, labels, active, cosine_lr(3e-3, i), device, rng)
        print(f"Round {i + 1}/{ROUNDS}", flush=True)
    return {
        "trunk": state["trunk"],
        "res": state["res"],
        "router": {k: t[0].detach().cpu() for k, t in params.items()},
    }


def restore(backbone, router, state):
    bank = {0: state["trunk"], **state["res"]}
    if set(bank) != set(range(adapters.N)):
        raise ValueError("Incomplete adapter bank")
    for eid, weights in bank.items():
        if weights.keys() != adapters.get_expert_sd(backbone, eid).keys():
            raise ValueError(f"Adapter {eid} does not match the backbone")
        adapters.load_expert_sd(backbone, eid, weights)
    router.load_state_dict(state["router"])
    backbone.eval().requires_grad_(False)
    router.eval().requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Local snapshot or Hugging Face base model ID"
    )
    parser.add_argument("--partition", choices=PARTITIONS, default="a01")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--output", type=Path, help="Directory for the final adapters and router")
    parser.add_argument(
        "--evaluate",
        type=Path,
        metavar="CHECKPOINT",
        help="Evaluate a saved FedWeave model instead of training",
    )
    args = parser.parse_args()
    if not args.evaluate and not args.output:
        parser.error("Provide --output for training or --evaluate for inference.")
    if args.output and args.evaluate:
        parser.error("Use --output and --evaluate separately.")
    if args.evaluate:
        state = torch.load(args.evaluate, map_location="cpu", weights_only=True)
    else:
        args.output.mkdir(exist_ok=True, parents=True)
        dest = args.output / "fedweave.pt"
        if dest.exists():
            parser.error(f"{dest} already exists. Choose a new output directory.")
        clients = clients_for(args.partition)
        print("Aligning local clusters with rank-two probes", flush=True)
        assignments = align(args.model, clients, args.seed)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    backbone, tokenizer, collate = build(args.model, adapters.RANKS[0], args.seed)
    adapters.install(backbone)
    device = next(backbone.parameters()).device
    router = make_router(backbone.config.hidden_size, args.seed, device)
    if not args.evaluate:
        state = train(backbone, tokenizer, collate, router, clients, assignments, args.seed)
        state.update(
            seed=args.seed, partition=args.partition, model_type=backbone.config.model_type
        )
        torch.save(state, dest)
    if state["model_type"] != backbone.config.model_type:
        raise ValueError("The checkpoint was trained with a different backbone.")
    restore(backbone, router, state)
    print(json.dumps(evaluate(backbone, tokenizer, router, test_views(), device), indent=2))


if __name__ == "__main__":
    main()
