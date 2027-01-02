"""Frozen causal LM, routed LoRA projections and response-only loss."""

from __future__ import annotations

import dataclasses
import random
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import MethodType
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import set_seed as hf_set_seed

_TOKEN_ID_CACHE: dict[tuple[str, int, bool, str], list[int]] = {}
_LAYERWISE_LORA_STATE: dict[str, Any] = {
    "weights": None,
    "disabled": False,
    "default_expert": 0,
    "active_experts": None,
}


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    hf_set_seed(seed)


def configure_torch_runtime() -> None:
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True


def is_flash_attn2_available() -> bool:
    try:
        import flash_attn  # noqa: F401

        return True
    except (ImportError, OSError):
        return False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_tokenizer_padding(tokenizer: AutoTokenizer) -> None:
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})


def render_prompt(
    user_prompt: str,
    assistant_text: str | None = None,
    *,
    add_generation_prompt: bool = False,
) -> str:
    prompt = str(user_prompt).rstrip()
    prefix = "Response:"
    base_text = prompt
    if prompt.endswith("Answer:"):
        if assistant_text is not None:
            return f"{base_text} {str(assistant_text).strip()}".strip()
        return base_text
    if assistant_text is not None:
        return f"{base_text}\n\n{prefix} {str(assistant_text).strip()}".strip()
    if add_generation_prompt:
        return f"{base_text}\n\n{prefix}"
    return base_text


def _tokenizer_cache_prefix(tokenizer: AutoTokenizer) -> str:
    return str(getattr(tokenizer, "name_or_path", "tokenizer"))


def encode_text_cached(
    tokenizer: AutoTokenizer,
    text: str,
    *,
    max_length: int | None = None,
    add_special_tokens: bool = True,
) -> list[int]:
    max_length_key = -1 if max_length is None else int(max_length)
    cache_key = (_tokenizer_cache_prefix(tokenizer), max_length_key, bool(add_special_tokens), text)
    cached = _TOKEN_ID_CACHE.get(cache_key)
    if cached is not None:
        return cached
    encoded = tokenizer(
        text,
        truncation=max_length is not None,
        max_length=None if max_length is None else int(max_length),
        add_special_tokens=add_special_tokens,
    )
    input_ids = [int(token_id) for token_id in encoded["input_ids"]]
    _TOKEN_ID_CACHE[cache_key] = input_ids
    return input_ids


@dataclass
class Example:
    task: str
    prompt: str
    target: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    query_input_ids: torch.Tensor
    query_attention_mask: torch.Tensor


def move_batch_to_device(batch: Batch, device: torch.device) -> Batch:
    return dataclasses.replace(
        batch,
        input_ids=batch.input_ids.to(device),
        attention_mask=batch.attention_mask.to(device),
        labels=batch.labels.to(device),
        query_input_ids=batch.query_input_ids.to(device),
        query_attention_mask=batch.query_attention_mask.to(device),
    )


def compute_ce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    if not bool((shift_labels != -100).any().item()):
        return shift_logits.sum() * 0.0
    vocab_size = shift_logits.size(-1)
    return F.cross_entropy(
        shift_logits.view(-1, vocab_size),
        shift_labels.view(-1),
        ignore_index=-100,
    )


def _expert_id_from_adapter_name(adapter_name: str) -> int:
    name = str(adapter_name).strip()
    if name in ("", "default"):
        return 0
    if name.startswith("expert_"):
        return int(name.split("_", 1)[1])
    raise ValueError(f"Unsupported adapter/expert name: {adapter_name}")


def _adapter_name_from_expert_id(expert_id: int) -> str:
    return "default" if int(expert_id) == 0 else f"expert_{int(expert_id)}"


def _matches_expert_param_name(name: str, collection_name: str, expert_id: int) -> bool:
    parts = str(name).split(".")
    return (
        len(parts) >= 2 and parts[-2] == str(collection_name) and parts[-1] == str(int(expert_id))
    )


def _remap_expert_key(name: str, source_expert_id: int, target_expert_id: int) -> str:
    parts = str(name).split(".")
    for idx in range(len(parts) - 1):
        if parts[idx] == "lora_A_experts" and parts[idx + 1] == str(int(source_expert_id)):
            parts[idx + 1] = str(int(target_expert_id))
            return ".".join(parts)
        if parts[idx] == "lora_B_experts" and parts[idx + 1] == str(int(source_expert_id)):
            parts[idx + 1] = str(int(target_expert_id))
            return ".".join(parts)
    return name


def remap_adapter_state(
    adapter_state: dict[str, torch.Tensor],
    *,
    source_adapter_name: str = "default",
    target_adapter_name: str,
) -> dict[str, torch.Tensor]:
    source_expert_id = _expert_id_from_adapter_name(source_adapter_name)
    target_expert_id = _expert_id_from_adapter_name(target_adapter_name)
    return {
        _remap_expert_key(name, source_expert_id, target_expert_id): value.detach().cpu().clone()
        for name, value in adapter_state.items()
    }


@contextmanager
def layerwise_lora_routing_context(
    *,
    weights: torch.Tensor | None = None,
    disable: bool | None = None,
    default_expert: int | None = None,
    active_experts: Sequence[int] | None = None,
):
    old_state = dict(_LAYERWISE_LORA_STATE)
    if weights is not None:
        _LAYERWISE_LORA_STATE["weights"] = weights
    if disable is not None:
        _LAYERWISE_LORA_STATE["disabled"] = bool(disable)
    if default_expert is not None:
        _LAYERWISE_LORA_STATE["default_expert"] = int(default_expert)
    if active_experts is not None:
        _LAYERWISE_LORA_STATE["active_experts"] = [int(v) for v in active_experts]
    try:
        yield
    finally:
        _LAYERWISE_LORA_STATE.clear()
        _LAYERWISE_LORA_STATE.update(old_state)


class MultiExpertLoRALinear(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool,
        rank: int,
        alpha: int,
        dropout: float,
        num_experts: int = 1,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.rank = int(rank)
        self.lora_alpha = int(alpha)
        self.scaling = float(alpha) / max(1, int(rank))
        self.num_experts = 0
        self.lora_dropout = nn.Dropout(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.lora_A_experts = nn.ParameterList()
        self.lora_B_experts = nn.ParameterList()
        self.weight.requires_grad = False
        if self.bias is not None:
            self.bias.requires_grad = False
        self.expand_num_experts(int(num_experts))

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        rank: int,
        alpha: int,
        dropout: float,
        num_experts: int = 1,
    ) -> MultiExpertLoRALinear:
        module = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            num_experts=num_experts,
        )
        module.weight.data.copy_(linear.weight.data)
        if linear.bias is not None and module.bias is not None:
            module.bias.data.copy_(linear.bias.data)
        module.to(device=linear.weight.device, dtype=linear.weight.dtype)
        return module

    def _init_new_expert(self, expert_id: int, clone_from: int | None = None) -> None:
        a = nn.Parameter(
            torch.empty(
                (self.rank, self.in_features), device=self.weight.device, dtype=self.weight.dtype
            )
        )
        b = nn.Parameter(
            torch.empty(
                (self.out_features, self.rank), device=self.weight.device, dtype=self.weight.dtype
            )
        )
        if clone_from is None:
            nn.init.kaiming_uniform_(a, a=np.sqrt(5.0))
            nn.init.zeros_(b)
        else:
            a.data.copy_(self.lora_A_experts[int(clone_from)].data)
            b.data.copy_(self.lora_B_experts[int(clone_from)].data)
        self.lora_A_experts.append(a)
        self.lora_B_experts.append(b)
        self.num_experts += 1

    def expand_num_experts(self, target_num_experts: int) -> None:
        target = max(1, int(target_num_experts))
        while self.num_experts < target:
            clone_from = 0 if self.num_experts > 0 else None
            self._init_new_expert(self.num_experts, clone_from=clone_from)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = F.linear(x, self.weight, self.bias)
        if self.rank <= 0 or bool(_LAYERWISE_LORA_STATE.get("disabled", False)):
            return result
        batch_size = int(x.size(0))
        weights = _LAYERWISE_LORA_STATE.get("weights")
        if weights is None:
            default_expert = int(_LAYERWISE_LORA_STATE.get("default_expert", 0))
            weights = torch.zeros(
                (batch_size, int(self.num_experts)), device=x.device, dtype=result.dtype
            )
            weights[:, max(0, min(default_expert, int(self.num_experts) - 1))] = 1.0
        else:
            if int(weights.size(0)) != batch_size:
                raise ValueError(
                    f"Layer-wise LoRA routing batch size mismatch: weights batch={int(weights.size(0))}, input batch={batch_size}."
                )
            weights = weights.to(device=x.device, dtype=result.dtype)
        active_experts = _LAYERWISE_LORA_STATE.get("active_experts")
        if active_experts is None:
            active_experts = [
                expert_id
                for expert_id in range(int(self.num_experts))
                if bool((weights[:, expert_id].abs() > 1e-6).any().item())
            ]
        if not active_experts:
            active_experts = [int(torch.argmax(weights[0]).item())]
        dropped = self.lora_dropout(x)
        for expert_id in active_experts:
            expert_id = int(expert_id)
            lora_hidden = F.linear(dropped, self.lora_A_experts[expert_id], bias=None)
            lora_out = (
                F.linear(lora_hidden, self.lora_B_experts[expert_id], bias=None) * self.scaling
            )
            coeff_shape = [batch_size] + [1] * (lora_out.ndim - 1)
            coeff = weights[:, expert_id].view(*coeff_shape)
            result = result + lora_out * coeff
        return result


def _replace_target_linear_with_layerwise_lora(
    model: Any,
    *,
    rank: int,
    alpha: int,
    dropout: float,
    target_modules: Sequence[str],
) -> None:
    key_list = [key for key, _ in model.named_modules()]
    matched = False
    for key in key_list:
        target_found = any(str(key).endswith(str(target_key)) for target_key in target_modules)
        if not target_found:
            continue
        module = model.get_submodule(key)
        if not isinstance(module, nn.Linear):
            continue
        parent_path, _, target_name = key.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(
            parent,
            target_name,
            MultiExpertLoRALinear.from_linear(
                module,
                rank=int(rank),
                alpha=int(alpha),
                dropout=float(dropout),
                num_experts=1,
            ),
        )
        matched = True
    if not matched:
        raise ValueError(f"Target modules {list(target_modules)} not found in the base model.")


def _attach_layerwise_lora_api(model: Any) -> None:
    def _set_adapter(self, adapter_name: str) -> None:
        _LAYERWISE_LORA_STATE["default_expert"] = _expert_id_from_adapter_name(adapter_name)

    @contextmanager
    def _disable_adapter(self):
        with layerwise_lora_routing_context(disable=True):
            yield

    model.set_adapter = MethodType(_set_adapter, model)
    model.disable_adapter = MethodType(_disable_adapter, model)


def get_adapter_state(model: nn.Module, adapter_name: str) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    expert_id = _expert_id_from_adapter_name(adapter_name)
    for name, param in model.named_parameters():
        if _matches_expert_param_name(
            name, "lora_A_experts", expert_id
        ) or _matches_expert_param_name(name, "lora_B_experts", expert_id):
            state[name] = param.detach().cpu().clone()
    if not state:
        raise RuntimeError(f"Adapter state is empty for '{adapter_name}'.")
    return state


@torch.no_grad()
def load_adapter_state(model: nn.Module, adapter_state: dict[str, torch.Tensor]) -> None:
    name_to_param = dict(model.named_parameters())
    for name, value in adapter_state.items():
        if name not in name_to_param:
            raise KeyError(f"Unexpected adapter parameter {name}")
        target = name_to_param[name]
        target.data.copy_(value.to(device=target.device, dtype=target.dtype))


def freeze_all_params(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False


def add_expert_adapters_if_needed(model: Any, k: int) -> None:
    for module in model.modules():
        if isinstance(module, MultiExpertLoRALinear):
            module.expand_num_experts(int(k))


def adapter_name_for_cluster(cluster_id: int) -> str:
    return _adapter_name_from_expert_id(int(cluster_id))


def build_backbone(model_path, rank, num_experts):
    configure_torch_runtime()
    device = get_device()
    attention = (
        "flash_attention_2" if device.type == "cuda" and is_flash_attn2_available() else "sdpa"
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation=attention
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    ensure_tokenizer_padding(tokenizer)
    model.resize_token_embeddings(len(tokenizer))
    _replace_target_linear_with_layerwise_lora(
        model, rank=rank, alpha=2 * rank, dropout=0.05, target_modules=["q_proj", "v_proj"]
    )
    _attach_layerwise_lora_api(model)
    freeze_all_params(model)
    add_expert_adapters_if_needed(model, num_experts)
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    return model, tokenizer
