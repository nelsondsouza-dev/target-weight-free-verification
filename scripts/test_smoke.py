"""Deterministic CPU smoke tests for Track 3 v3 (zero network downloads)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibration import (
    Item,
    apply_platt,
    assert_no_cold_domain_leak,
    auroc,
    brier_score,
    ece,
    fit_platt_calibrator,
    log_loss,
    matched_coverage_curve,
    outcome,
    split_connected_components,
)
from trainer import (
    PostAnswerHead,
    inject_lora,
    kl_anchor_loss,
    post_brier_step,
    post_distill_step,
    post_head_step,
    pre_brier_step,
    set_lora_enabled,
    unwrap_lora,
)
from run_colab import run_forced_pass


class TinyBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = (q @ k.transpose(-1, -2)) / (x.size(-1) ** 0.5)
        seq = x.size(1)
        mask = torch.ones(seq, seq, dtype=torch.bool, device=x.device).triu(1)
        probs = scores.masked_fill(mask, float("-inf")).softmax(dim=-1)
        return self.norm(x + self.o_proj(probs @ v))


class TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32, layers: int = 2) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([TinyBlock(d) for _ in range(layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for blk in self.blocks:
            x = blk(x)
        return x

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.hidden(input_ids))


def test_cold_guard() -> None:
    clean = [
        Item("1", "film", "Denis Villeneuve", "Arrival", "Who directed Arrival?", "Denis Villeneuve"),
        Item("2", "book", "Frank Herbert", "Dune", "Who wrote Dune?", "Frank Herbert"),
    ]
    assert_no_cold_domain_leak(clean)

    bad_cases = [
        [Item("c1", "geo", "France", "Paris", "What is the capital of France?", "Paris")],
        [Item("c2", "science", "Carbon", "Carbon", "Which chemical element has atomic number 6?", "Carbon")],
        ["Name the national capital of Japan"],
        ["Periodic table element number 26"],
    ]
    for case in bad_cases:
        try:
            assert_no_cold_domain_leak(case)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Cold-domain guard failed to block: {case}")
    print("PASS test_cold_guard")


def test_splitting_and_outcome() -> None:
    items = [
        Item("1", "film", "Alice Smith", "Movie A", "p1", "Alice Smith"),
        Item("2", "film", "Alice Smith", "Movie B", "p2", "Alice Smith"),
        Item("3", "film", "Bob Jones", "Movie B", "p3", "Bob Jones"),
        Item("4", "book", "Carol Lee", "Book C", "p4", "Carol Lee"),
        Item("5", "song", "Dan Kim", "Song D", "p5", "Dan Kim"),
        Item("6", "film", "Eve Park", "Movie E", "p6", "Eve Park"),
    ]
    tr, dv, sc = split_connected_components(items, train_frac=0.5, dev_frac=0.25, seed=7)
    assert len(tr) + len(dv) + len(sc) == len(items)
    # Items 1,2,3 form one connected component — must never split across partitions.
    splits = [set(x.item_id for x in part) for part in (tr, dv, sc)]
    comp = {"1", "2", "3"}
    assert sum(1 for s in splits if s & comp) == 1
    assert outcome(("Unknown.", 1), "Alice") == "abstain"
    assert outcome(("Alice", 1), "alice") == "correct"
    assert outcome(("Alice", 0), "Alice") == "invalid"
    # Alias matching & Answer: prefix stripping
    assert outcome(("Answer: Bob", 1), "Robert", aliases=("Bob", "Bobby")) == "correct"
    assert outcome(("Bobby", 1), "Robert", aliases=("Bob", "Bobby")) == "correct"
    assert outcome(("Answer: Charlie", 1), "Robert", aliases=("Bob",)) == "wrong"
    print("PASS test_splitting_and_outcome")


def test_calibration_metrics() -> None:
    # Exact tie-aware AUROC check.
    assert abs(auroc([0.1, 0.4, 0.4, 0.9], [0, 0, 1, 1]) - 0.875) < 1e-12
    assert abs(auroc([0.5, 0.5], [0, 1]) - 0.5) < 1e-12

    probs = [0.1, 0.2, 0.8, 0.9]
    labels = [0, 0, 1, 1]
    assert abs(brier_score(probs, labels) - 0.025) < 1e-12
    assert log_loss(probs, labels) < 0.20
    assert abs(ece(probs, labels, n_bins=5) - 0.15) < 1e-12

    curve = matched_coverage_curve(probs, labels, coverages=(0.25, 0.50, 1.0))
    assert curve[0]["attempts"] == 1 and curve[0]["precision"] == 1.0 and curve[0]["u2"] == 1.0
    assert curve[1]["attempts"] == 2 and curve[1]["precision"] == 1.0 and curve[1]["u2"] == 2.0
    assert curve[2]["attempts"] == 4 and curve[2]["u1"] == 0.0 and curve[2]["u2"] == -2.0

    rng = np.random.default_rng(123)
    raw = np.concatenate([rng.normal(-2.0, 0.5, 200), rng.normal(2.0, 0.5, 200)])
    y = np.concatenate([np.zeros(200), np.ones(200)])
    cal = fit_platt_calibrator(raw, y)
    p_hat = apply_platt(cal, raw)
    assert cal.coef > 1.0
    assert brier_score(p_hat, y) < 0.02
    assert ece(p_hat, y, n_bins=10) < 0.05
    print("PASS test_calibration_metrics")


def _make_batch() -> tuple[torch.Tensor, list[int], list[int], list[int], torch.Tensor, torch.Tensor]:
    # 8 separable synthetic rows: rows 0..3 positive (token 10 -> token 20), rows 4..7 negative (token 11 -> token 21)
    rows = []
    for i in range(8):
        if i < 4:
            rows.append([1, 10, 2, 20, 3])
        else:
            rows.append([1, 11, 2, 21, 3])
    input_ids = torch.tensor(rows, dtype=torch.long)
    prompt_lens = [3] * 8
    comp_lens = [2] * 8
    end_positions = [4] * 8
    y_bin = torch.tensor([1.0] * 4 + [0.0] * 4, dtype=torch.float32)
    y_soft = torch.tensor([0.85] * 4 + [0.15] * 4, dtype=torch.float32)
    return input_ids, prompt_lens, comp_lens, end_positions, y_bin, y_soft


def test_all_four_arms() -> None:
    torch.manual_seed(42)
    input_ids, prompt_lens, comp_lens, end_positions, y_bin, y_soft = _make_batch()
    attn_mask = torch.ones_like(input_ids)
    yes_id, no_id = 30, 31
    logits_fn = lambda m, ids, mask=None: m(ids)
    hidden_fn = lambda m, ids, mask=None: m.hidden(ids)

    # Arm 1: pre_brier_lora
    m1 = TinyCausalLM()
    params1 = inject_lora(m1, r=4, alpha=8.0)
    opt1 = torch.optim.AdamW(params1, lr=2e-2)
    losses1 = [
        pre_brier_step(m1, opt1, input_ids, prompt_lens, y_bin, yes_id, no_id, logits_fn, attention_mask=attn_mask)["loss"]
        for _ in range(10)
    ]
    assert all(np.isfinite(l) for l in losses1)
    assert losses1[-1] < losses1[0], f"pre_brier did not decrease: {losses1[0]} -> {losses1[-1]}"
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in params1)
    assert all(p.grad is None for p in m1.parameters() if not p.requires_grad)

    # Arm 2: post_brier_head_only (zero base-weight drift + bfloat16 hidden support!)
    m2 = TinyCausalLM()
    for p in m2.parameters():
        p.requires_grad_(False)
    base_snapshot = {k: v.detach().clone() for k, v in m2.state_dict().items()}
    head = PostAnswerHead(32)
    bf16_hidden_fn = lambda m, ids, mask=None: m.hidden(ids).to(torch.bfloat16)
    opt2 = torch.optim.AdamW(head.parameters(), lr=5e-2)
    losses2 = [
        post_head_step(m2, head, opt2, input_ids, end_positions, y_bin, bf16_hidden_fn, attention_mask=attn_mask)["loss"]
        for _ in range(10)
    ]
    assert all(np.isfinite(l) for l in losses2)
    assert losses2[-1] < losses2[0], f"post_head did not decrease: {losses2[0]} -> {losses2[-1]}"
    for k, v in m2.state_dict().items():
        assert torch.equal(v, base_snapshot[k]), f"Base weight drifted in head_only arm: {k}"

    # Arm 3: post_brier_lora (KL-anchored via in-place toggle ref_model=model!)
    m3 = TinyCausalLM()
    base_sd3 = {k: v.detach().clone() for k, v in m3.state_dict().items()}
    with torch.no_grad():
        base_logits3 = m3(input_ids).clone()
    params3 = inject_lora(m3, r=4, alpha=8.0)
    opt3 = torch.optim.AdamW(params3, lr=2e-2)
    out3 = [
        post_brier_step(
            m3, m3, opt3, input_ids, prompt_lens, comp_lens, end_positions,
            y_bin, yes_id, no_id, logits_fn, kl_beta=0.05, attention_mask=attn_mask,
        )
        for _ in range(10)
    ]
    assert all(np.isfinite(r["loss"]) and r["kl_loss"] >= 0.0 for r in out3)
    assert out3[-1]["cal_loss"] < out3[0]["cal_loss"], f"post_brier cal_loss did not decrease: {out3[0]} -> {out3[-1]}"
    assert out3[0]["kl_loss"] < 1e-6  # step 0 LoRA B=0 => KL == 0
    # Verify set_lora_enabled(False) matches original base logits to exact 0.0
    with torch.no_grad():
        set_lora_enabled(m3, False)
        off_logits = m3(input_ids)
        set_lora_enabled(m3, True)
    assert float((off_logits - base_logits3).abs().max().item()) == 0.0
    # Verify standalone kl_anchor_loss non-negativity
    with torch.no_grad():
        kl_val = kl_anchor_loss(m3(input_ids), base_logits3, input_ids, prompt_lens, comp_lens)
        assert torch.isfinite(kl_val) and float(kl_val.item()) >= 0.0
    # Verify unwrap_lora restores exact base state dict bit-for-bit
    unwrap_lora(m3)
    restored_sd3 = m3.state_dict()
    assert set(restored_sd3.keys()) == set(base_sd3.keys())
    for k, v in base_sd3.items():
        assert torch.equal(v, restored_sd3[k]), f"unwrap_lora mismatch on {k}"

    # Arm 4: post_brier_distill_nll (soft targets + in-place toggle)
    m4 = TinyCausalLM()
    params4 = inject_lora(m4, r=4, alpha=8.0)
    opt4 = torch.optim.AdamW(params4, lr=2e-2)
    out4 = [
        post_distill_step(
            m4, m4, opt4, input_ids, prompt_lens, comp_lens, end_positions,
            y_soft, yes_id, no_id, logits_fn, kl_beta=0.05, attention_mask=attn_mask,
        )
        for _ in range(10)
    ]
    assert all(np.isfinite(r["loss"]) and r["kl_loss"] >= 0.0 for r in out4)
    assert out4[-1]["cal_loss"] < out4[0]["cal_loss"], f"post_distill cal_loss did not decrease: {out4[0]} -> {out4[-1]}"
    print(
        f"PASS test_all_four_arms "
        f"(pre={losses1[0]:.3f}->{losses1[-1]:.3f}, "
        f"head={losses2[0]:.3f}->{losses2[-1]:.3f}, "
        f"post={out3[0]['cal_loss']:.3f}->{out3[-1]['cal_loss']:.3f}, "
        f"distill={out4[0]['cal_loss']:.3f}->{out4[-1]['cal_loss']:.3f})"
    )


class _DummyOut:
    def __init__(self, logits: torch.Tensor, past_key_values: torch.Tensor) -> None:
        self.logits = logits
        self.past_key_values = past_key_values


class _DummyMaskedLM(nn.Module):
    """Wraps TinyCausalLM to emulate HF KV-cached masked decoding for batch equality tests."""

    def __init__(self, base: TinyCausalLM) -> None:
        super().__init__()
        self.base = base

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> _DummyOut:
        full_ids = input_ids if past_key_values is None else torch.cat([past_key_values, input_ids], dim=1)
        bsz, seq = full_ids.shape
        x = self.base.embed(full_ids)
        for blk in self.base.blocks:
            q, k, v = blk.q_proj(x), blk.k_proj(x), blk.v_proj(x)
            scores = (q @ k.transpose(-1, -2)) / (x.size(-1) ** 0.5)
            causal = torch.ones(seq, seq, dtype=torch.bool, device=x.device).triu(1).unsqueeze(0)
            scores = scores.masked_fill(causal, float("-inf"))
            if attention_mask is not None:
                pad_mask = (attention_mask == 0).unsqueeze(1)
                scores = scores.masked_fill(pad_mask, float("-inf"))
            probs = scores.softmax(dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0)
            x = blk.norm(x + blk.o_proj(probs @ v))
        logits = self.base.lm_head(x[:, -input_ids.size(1) :, :])
        return _DummyOut(logits, full_ids)


class _DummyTokenizer:
    def __init__(self) -> None:
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.vocab = {i: f"t{i}" for i in range(64)}
        self.vocab[2] = ""
        self.vocab[3] = "\n"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks = [1 + (ord(ch) % 50 + 4) for ch in text[:12]]
        return ([1] + toks) if add_special_tokens else toks

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out = []
        for i in ids:
            if skip_special_tokens and i in (0, 2):
                continue
            out.append(self.vocab.get(int(i), f"t{i}"))
        return " ".join(out)


def test_batched_forced_pass_matches_serial() -> None:
    torch.manual_seed(7)
    lm = _DummyMaskedLM(TinyCausalLM(vocab=64, d=32, layers=2)).eval()
    tok = _DummyTokenizer()
    items = [
        Item("a", "d", "p", "t", "Short?", "x"),
        Item("b", "d", "p", "t", "Much longer prompt here?", "y"),
        Item("c", "d", "p", "t", "Medium Q?", "z"),
    ]
    serial = run_forced_pass(lm, tok, items, "cpu", max_new_tokens=6, batch_size=1)
    batched = run_forced_pass(lm, tok, items, "cpu", max_new_tokens=6, batch_size=3)
    for s, b in zip(serial, batched, strict=True):
        assert s["text"] == b["text"], f"text mismatch: {s['text']} vs {b['text']}"
        assert s["finished"] == b["finished"], f"finished mismatch: {s} vs {b}"
        assert abs(s["sum_nll"] - b["sum_nll"]) < 1e-4, f"sum_nll mismatch: {s['sum_nll']} vs {b['sum_nll']}"
        assert abs(s["first_margin"] - b["first_margin"]) < 1e-4, f"margin mismatch: {s['first_margin']} vs {b['first_margin']}"
    print("PASS test_batched_forced_pass_matches_serial")


if __name__ == "__main__":
    test_cold_guard()
    test_splitting_and_outcome()
    test_calibration_metrics()
    test_all_four_arms()
    test_batched_forced_pass_matches_serial()
    print("TRACK3_V3_SMOKE_PASS")
