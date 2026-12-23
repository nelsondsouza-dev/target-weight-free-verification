"""Pure-PyTorch LoRA + Post-Answer Proper-Scoring Calibration Trainer for Track 3 v3.

Zero `peft` dependency: injects LoRALinear(r=16, alpha=32) onto any causal LM.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Minimal LoRA adapter wrapping a frozen base nn.Linear."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scale = alpha / float(r)
        self.enabled: bool = True
        self.lora_a = nn.Parameter(
            torch.empty(r, base.in_features, device=base.weight.device, dtype=base.weight.dtype)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(base.out_features, r, device=base.weight.device, dtype=base.weight.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale
        return out + delta


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    """Toggle all LoRALinear adapters on/off (lets model double as frozen ref)."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.enabled = enabled


def unwrap_lora(model: nn.Module) -> None:
    """Replace every LoRALinear child with its original frozen base nn.Linear."""
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.base)


def inject_lora(
    model: nn.Module,
    target_names: Sequence[str] = ("q_proj", "v_proj", "k_proj", "o_proj"),
    r: int = 16,
    alpha: float = 32.0,
) -> List[nn.Parameter]:
    """Freeze base parameters and wrap matching nn.Linear modules with LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)

    matched = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in target_names:
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha))
                matched += 1

    if matched == 0:
        raise ValueError(f"No nn.Linear modules matched target_names={target_names}")
    return [p for p in model.parameters() if p.requires_grad]


class PostAnswerHead(nn.Module):
    """Linear calibration head applied to a frozen post-answer hidden state."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.proj = nn.Linear(hidden_dim, 1)

    def forward(self, h_end: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(h_end.float())).squeeze(-1)


def proper_calibration_loss(
    logit: torch.Tensor,
    target: torch.Tensor,
    brier_weight: float = 0.5,
) -> torch.Tensor:
    """Strictly proper composite BCE + Brier loss for binary or soft targets in [0, 1]."""
    logit_f = logit.float()
    target_f = target.float()
    bce = F.binary_cross_entropy_with_logits(logit_f, target_f)
    probs = torch.sigmoid(logit_f)
    brier = F.mse_loss(probs, target_f)
    return bce + float(brier_weight) * brier


def binary_token_logit(
    logits: torch.Tensor,
    pos_indices: Sequence[int],
    yes_id: int,
    no_id: int,
) -> torch.Tensor:
    """Extract YES - NO logit difference at per-row positions `pos_indices`."""
    idx = torch.as_tensor(pos_indices, dtype=torch.long, device=logits.device)
    rows = torch.arange(logits.size(0), device=logits.device)
    at_pos = logits[rows, idx].float()
    return at_pos[:, yes_id] - at_pos[:, no_id]


def completion_logprobs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    prompt_lens: Sequence[int],
    comp_lens: Sequence[int],
) -> torch.Tensor:
    """Return concatenated per-token logprobs over answer completion spans."""
    log_p = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    target = input_ids[:, 1:]
    gathered = log_p.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    flat = []
    for i, (pl, cl) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        start = max(0, pl - 1)
        end = start + cl
        flat.append(gathered[i, start:end])
    return torch.cat(flat) if flat else torch.empty(0, device=logits.device)


def kl_anchor_loss(
    cur_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    input_ids: torch.Tensor,
    prompt_lens: Sequence[int],
    comp_lens: Sequence[int],
) -> torch.Tensor:
    """Non-negative k3 KL penalty E[exp(r) - r - 1] over answer completion spans."""
    cur_tok_lp = completion_logprobs(cur_logits, input_ids, prompt_lens, comp_lens)
    ref_tok_lp = completion_logprobs(ref_logits, input_ids, prompt_lens, comp_lens)
    if cur_tok_lp.numel() == 0:
        return cur_logits.new_zeros((), dtype=torch.float32)
    log_ratio = (ref_tok_lp - cur_tok_lp).clamp(-10.0, 10.0)
    kl = torch.exp(log_ratio) - log_ratio - 1.0
    return kl.mean()


def _clip_and_step(params: Sequence[nn.Parameter], opt: torch.optim.Optimizer, max_grad_norm: float = 1.0) -> None:
    torch.nn.utils.clip_grad_norm_(list(params), max_grad_norm)
    opt.step()


def pre_brier_step(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    prompt_lens: Sequence[int],
    targets: torch.Tensor,
    yes_id: int,
    no_id: int,
    logits_fn: Callable[..., torch.Tensor],
    brier_weight: float = 0.5,
    attention_mask: torch.Tensor | None = None,
) -> Dict[str, float]:
    """Arm 1: Pre-answer YES/NO logit proper scoring (baseline vs post-answer)."""
    model.train()
    opt.zero_grad(set_to_none=True)
    logits = logits_fn(model, input_ids, attention_mask)
    pos_indices = [max(0, pl - 1) for pl in prompt_lens]
    cal_logit = binary_token_logit(logits, pos_indices, yes_id, no_id)
    loss = proper_calibration_loss(cal_logit, targets, brier_weight=brier_weight)
    assert torch.isfinite(loss), f"Non-finite pre_brier loss: {loss}"
    loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    _clip_and_step(trainable, opt)
    return {"loss": float(loss.item())}


def post_head_step(
    model: nn.Module,
    head: PostAnswerHead,
    opt: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    end_positions: Sequence[int],
    targets: torch.Tensor,
    hidden_fn: Callable[..., torch.Tensor],
    brier_weight: float = 0.5,
    attention_mask: torch.Tensor | None = None,
) -> Dict[str, float]:
    """Arm 2: Frozen LM + linear PostAnswerHead on post-answer hidden state."""
    model.eval()
    head.train()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        hidden = hidden_fn(model, input_ids, attention_mask)
    idx = torch.as_tensor(end_positions, dtype=torch.long, device=hidden.device)
    rows = torch.arange(hidden.size(0), device=hidden.device)
    h_end = hidden[rows, idx]
    cal_logit = head(h_end)
    loss = proper_calibration_loss(cal_logit, targets, brier_weight=brier_weight)
    assert torch.isfinite(loss), f"Non-finite post_head loss: {loss}"
    loss.backward()
    _clip_and_step(list(head.parameters()), opt)
    return {"loss": float(loss.item())}


def _post_lora_step_common(
    model: nn.Module,
    ref_model: nn.Module,
    opt: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    prompt_lens: Sequence[int],
    comp_lens: Sequence[int],
    end_positions: Sequence[int],
    targets: torch.Tensor,
    yes_id: int,
    no_id: int,
    logits_fn: Callable[..., torch.Tensor],
    kl_beta: float = 0.05,
    brier_weight: float = 0.5,
    attention_mask: torch.Tensor | None = None,
) -> Dict[str, float]:
    with torch.no_grad():
        if ref_model is model:
            was_training = model.training
            model.eval()
            set_lora_enabled(model, False)
            try:
                ref_logits = logits_fn(model, input_ids, attention_mask)
            finally:
                set_lora_enabled(model, True)
                if was_training:
                    model.train()
        else:
            ref_logits = logits_fn(ref_model, input_ids, attention_mask)
    model.train()
    opt.zero_grad(set_to_none=True)
    cur_logits = logits_fn(model, input_ids, attention_mask)
    cal_logit = binary_token_logit(cur_logits, end_positions, yes_id, no_id)
    cal_loss = proper_calibration_loss(cal_logit, targets, brier_weight=brier_weight)
    kl_loss = kl_anchor_loss(cur_logits, ref_logits, input_ids, prompt_lens, comp_lens)
    total = cal_loss + float(kl_beta) * kl_loss
    assert torch.isfinite(total), f"Non-finite post_brier loss: {total}"
    total.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    _clip_and_step(trainable, opt)
    return {
        "loss": float(total.item()),
        "cal_loss": float(cal_loss.item()),
        "kl_loss": float(kl_loss.item()),
    }


def post_brier_step(
    model: nn.Module,
    ref_model: nn.Module,
    opt: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    prompt_lens: Sequence[int],
    comp_lens: Sequence[int],
    end_positions: Sequence[int],
    binary_targets: torch.Tensor,
    yes_id: int,
    no_id: int,
    logits_fn: Callable[..., torch.Tensor],
    kl_beta: float = 0.05,
    brier_weight: float = 0.5,
    attention_mask: torch.Tensor | None = None,
) -> Dict[str, float]:
    """Arm 3: KL-anchored LoRA + native post-answer YES/NO logit on binary outcomes."""
    return _post_lora_step_common(
        model, ref_model, opt, input_ids, prompt_lens, comp_lens, end_positions,
        binary_targets, yes_id, no_id, logits_fn,
        kl_beta=kl_beta, brier_weight=brier_weight, attention_mask=attention_mask,
    )


def post_distill_step(
    model: nn.Module,
    ref_model: nn.Module,
    opt: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    prompt_lens: Sequence[int],
    comp_lens: Sequence[int],
    end_positions: Sequence[int],
    soft_nll_targets: torch.Tensor,
    yes_id: int,
    no_id: int,
    logits_fn: Callable[..., torch.Tensor],
    kl_beta: float = 0.05,
    brier_weight: float = 0.5,
    attention_mask: torch.Tensor | None = None,
) -> Dict[str, float]:
    """Arm 4: KL-anchored LoRA distilling calibrated base_sum_nll soft probabilities."""
    return _post_lora_step_common(
        model, ref_model, opt, input_ids, prompt_lens, comp_lens, end_positions,
        soft_nll_targets, yes_id, no_id, logits_fn,
        kl_beta=kl_beta, brier_weight=brier_weight, attention_mask=attention_mask,
    )
