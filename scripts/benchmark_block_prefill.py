#!/usr/bin/env python3
"""Reproducible O(L) Block Prefill & SpecPrefill+MoKV Safety Net benchmark.

Compares 4 prefill strategies across document lengths (e.g., 5K, 8K, 16K, 32K tokens)
on a single consumer GPU (e.g., 16 GB VRAM) using `yoroxi-mokv`:
  1. full_prefill            — standard quadratic O(L^2) full-document prefill
  2. specprefill_pruned_only — head+tail pruned context (middle blocks evicted)
  3. specprefill_plus_mokv   — head+tail pruned context + evicted middle blocks stored in .mokv
  4. mokv_block_only         — 0-context prompt + all blocks encoded in O(L) fixed-size chunks into .mokv

Usage:
    python scripts/benchmark_block_prefill.py \
      --model google/gemma-4-E2B-it \
      --lengths 5000,8000,16000,32000 \
      --output benchmarks/raw/benchmark_block_prefill_gemma4e2b.json
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import tempfile
import time
from pathlib import Path

import torch

from mokv.engine import TransformersMoKVEngine
from mokv.format import QuantFormat
from mokv.router import MoKVRouterConfig

NEEDLES = [
    ("Observatory Lyra-44", "14.72 milliseconds",
     "Telemetry audit record: Observatory Lyra-44 measured a phase drift of 14.72 milliseconds during solstice calibration."),
    ("Vessel Nautilus-77", "Basalt-X99",
     "Deep-sea expedition log: Vessel Nautilus-77 recovered core sample Basalt-X99 from trench sector 9."),
    ("Reactor Solis-88", "412 seconds",
     "Thermal containment report: Reactor Solis-88 sustained peak plasma lock for 412 seconds under nominal load."),
]

QUESTIONS = [
    ("What phase drift did Observatory Lyra-44 measure?", "14.72 milliseconds"),
    ("Which core sample did Vessel Nautilus-77 recover?", "Basalt-X99"),
    ("How long did Reactor Solis-88 sustain peak plasma lock?", "412 seconds"),
]


def build_blocks(tokenizer, target_tokens: int, block_tokens: int = 256) -> list[str]:
    """Construct non-repeating synthetic engineering-log blocks with 3 needles in middle blocks."""
    n_blocks = max(6, target_tokens // block_tokens)
    needle_positions = [n_blocks // 4, n_blocks // 2, (3 * n_blocks) // 4]
    blocks: list[str] = []
    for b in range(n_blocks):
        lines = [f"[Section {b:04d} / Domain-Log-{b * 17 % 97:02d}]"]
        while len(tokenizer.encode("\n".join(lines), add_special_tokens=False)) < block_tokens - 30:
            k = len(lines)
            lines.append(
                f"Entry {b}-{k}: subsystem node_{b}_{k} reported nominal pressure "
                f"{100 + ((b * 31 + k * 13) % 899)} kPa at cycle {b * 100 + k}."
            )
        if b in needle_positions:
            n_idx = needle_positions.index(b)
            lines.append(NEEDLES[n_idx][2])
        blocks.append("\n".join(lines))
    return blocks


def eval_length(eng: TransformersMoKVEngine, target_tokens: int, tmp_root: Path, no_think: bool = False) -> dict:
    blocks = build_blocks(eng.tokenizer, target_tokens)
    full_doc = "\n\n".join(blocks)
    actual_tokens = len(eng.tokenizer.encode(full_doc, add_special_tokens=False))
    head_tail_doc = "\n\n".join(blocks[:2] + ["... [middle blocks pruned] ..."] + blocks[-2:])
    middle_blocks = blocks[2:-2]
    nt = " /no_think" if no_think else ""

    out_rows = []

    # 1) full_prefill
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        ok_cnt, walls, ptoks = 0, [], []
        for q, gold in QUESTIONS:
            t0 = time.perf_counter()
            res = eng.generate(
                [{"role": "user", "content": f"Document:\n{full_doc}\n\nQuestion: {q}{nt}"}],
                max_tokens=32, temperature=0.0, mokv_mode="off",
            )
            walls.append(time.perf_counter() - t0)
            ptoks.append(res.prompt_tokens)
            ok_cnt += int(gold.lower() in res.text.lower())
        peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        out_rows.append({
            "condition": "1_full_prefill",
            "status": "OK",
            "acc": f"{ok_cnt}/{len(QUESTIONS)}",
            "mean_prompt_tokens": round(sum(ptoks) / len(ptoks), 1),
            "mean_query_wall_s": round(sum(walls) / len(walls), 3),
            "peak_vram_gb": peak_gb,
        })
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        gc.collect()
        out_rows.append({
            "condition": "1_full_prefill",
            "status": "OOM",
            "acc": "OOM",
            "mean_prompt_tokens": actual_tokens,
            "mean_query_wall_s": None,
            "peak_vram_gb": None,
        })

    # 2) specprefill_pruned_only
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ok_cnt, walls, ptoks = 0, [], []
    for q, gold in QUESTIONS:
        t0 = time.perf_counter()
        res = eng.generate(
            [{"role": "user", "content": f"Document:\n{head_tail_doc}\n\nQuestion: {q}{nt}"}],
            max_tokens=32, temperature=0.0, mokv_mode="off",
        )
        walls.append(time.perf_counter() - t0)
        ptoks.append(res.prompt_tokens)
        ok_cnt += int(gold.lower() in res.text.lower())
    out_rows.append({
        "condition": "2_specprefill_pruned_only",
        "status": "OK",
        "acc": f"{ok_cnt}/{len(QUESTIONS)}",
        "mean_prompt_tokens": round(sum(ptoks) / len(ptoks), 1),
        "mean_query_wall_s": round(sum(walls) / len(walls), 3),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    })

    # 3) specprefill_plus_mokv (evicted middle blocks -> .mokv)
    ns_mid = f"mid_{target_tokens}"
    t_enc0 = time.perf_counter()
    for i, blk in enumerate(middle_blocks):
        eng.remember(blk, source=f"mid_{target_tokens}_{i:04d}", namespace=ns_mid, chunk=False)
    enc_mid_s = round(time.perf_counter() - t_enc0, 2)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ok_cnt, walls, ptoks = 0, [], []
    for q, gold in QUESTIONS:
        t0 = time.perf_counter()
        res = eng.generate(
            [{"role": "user", "content": f"Document:\n{head_tail_doc}\n\nQuestion: {q}{nt}"}],
            max_tokens=32, temperature=0.0, mokv_mode="auto", namespace=ns_mid,
        )
        walls.append(time.perf_counter() - t0)
        ptoks.append(res.prompt_tokens)
        ok_cnt += int(gold.lower() in res.text.lower())
    out_rows.append({
        "condition": "3_specprefill_plus_mokv",
        "status": "OK",
        "acc": f"{ok_cnt}/{len(QUESTIONS)}",
        "mean_prompt_tokens": round(sum(ptoks) / len(ptoks), 1),
        "mean_query_wall_s": round(sum(walls) / len(walls), 3),
        "encode_s": enc_mid_s,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    })

    # 4) mokv_block_only (0-context prompt + all blocks encoded in O(L) chunks)
    ns_all = f"all_{target_tokens}"
    t_enc0 = time.perf_counter()
    for i, blk in enumerate(blocks):
        eng.remember(blk, source=f"all_{target_tokens}_{i:04d}", namespace=ns_all, chunk=False)
    enc_all_s = round(time.perf_counter() - t_enc0, 2)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ok_cnt, walls, ptoks = 0, [], []
    for q, gold in QUESTIONS:
        t0 = time.perf_counter()
        res = eng.generate(
            [{"role": "user", "content": f"{q}{nt}"}],
            max_tokens=32, temperature=0.0, mokv_mode="auto", namespace=ns_all,
        )
        walls.append(time.perf_counter() - t0)
        ptoks.append(res.prompt_tokens)
        ok_cnt += int(gold.lower() in res.text.lower())
    out_rows.append({
        "condition": "4_mokv_block_only",
        "status": "OK",
        "acc": f"{ok_cnt}/{len(QUESTIONS)}",
        "mean_prompt_tokens": round(sum(ptoks) / len(ptoks), 1),
        "mean_query_wall_s": round(sum(walls) / len(walls), 3),
        "encode_s": enc_all_s,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    })

    print(f"\n=== Length ~{target_tokens} (actual {actual_tokens} tok, {len(blocks)} blocks) ===")
    for r in out_rows:
        print(f"  {r['condition']:26s} | {r['status']:3s} | acc={r['acc']:4s} | ptok={str(r['mean_prompt_tokens']):7s} | wall={str(r['mean_query_wall_s']):6s}s | vram={r['peak_vram_gb']} GB")
    return {"target_tokens": target_tokens, "actual_tokens": actual_tokens, "num_blocks": len(blocks), "results": out_rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E2B-it")
    ap.add_argument("--lengths", default="5000,8000,16000,32000")
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    tmp = Path(tempfile.mkdtemp(prefix="mokv_prefill_"))
    try:
        eng = TransformersMoKVEngine(
            args.model,
            store_dir=tmp / "store",
            quant_format=QuantFormat.INT4_G32,
            supersede_jaccard=0.0,
            router_config=MoKVRouterConfig(top_k=1, content_token_filter=True),
        )
        summary = [eval_length(eng, L, tmp, no_think=args.no_think) for L in lengths]
        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(
                json.dumps({"benchmark": "mokv_block_prefill", "model": args.model, "runs": summary}, indent=2),
                encoding="utf-8",
            )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
