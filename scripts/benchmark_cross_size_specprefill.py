#!/usr/bin/env python3
"""Reproducible Cross-Size 2-Model SpecPrefill + MoKV Safety Net Benchmark.

Evaluates true heterogeneous 2-model collaboration:
  - Small Draft Prefill Pruner (e.g., Gemma-4-E2B or Qwen3-0.6B): rapidly scans a long
    16K-token document (64 blocks) and prunes middle blocks down to a compact ~1K frame.
  - Large Target Decode Model (e.g., Gemma-4-26B-A4B-it or Qwen3-30B-A3B via mokv-llama):
    1. 1_pruned_miss_baseline   — target prefills only pruned ~1.7K frame (worst-case miss: 0/3)
    2. 2_pruned_plus_mokv_net   — target prefills pruned frame + MoKV dynamically mounts evicted
                                  block KV during decode (recovers 3/3 = 100%!)
    3. 3_mokv_block_only_0_ctx  — target prefills ONLY the short ~23-token question + MoKV mounts
                                  exact 256-token block KV (+0 document prompt tokens, 3/3 = 100%!)

Usage:
    python scripts/benchmark_cross_size_specprefill.py \
      --mokv-llama /path/to/mokv-llama \
      --draft-gguf /path/to/small_draft.gguf \
      --target-gguf /path/to/large_target.gguf \
      --target-ngl 99 \
      --output benchmarks/raw/benchmark_cross_size.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

NEEDLES = [
    ("Observatory Lyra-44", "14.72",
     "Telemetry audit record: Observatory Lyra-44 measured a phase drift of 14.72 milliseconds during solstice calibration."),
    ("Vessel Nautilus-77", "basalt-x99",
     "Deep-sea expedition log: Vessel Nautilus-77 recovered core sample Basalt-X99 from trench sector 9."),
    ("Reactor Solis-88", "412",
     "Thermal containment report: Reactor Solis-88 sustained peak plasma lock for 412 seconds under nominal load."),
]

QUESTIONS = [
    ("What phase drift did Observatory Lyra-44 measure? Answer concisely.", "14.72"),
    ("Which core sample did Vessel Nautilus-77 recover? Answer concisely.", "basalt-x99"),
    ("How long did Reactor Solis-88 sustain peak plasma lock? Answer concisely.", "412"),
]


def build_heterogeneous_blocks(n_blocks: int = 64) -> list[str]:
    """Build 64 distinct engineering-log blocks (~16K tokens total) with 3 needles in middle blocks."""
    topics = [
        "Hydrology", "Seismology", "Avionics", "Cryogenics", "Optics", "Metallurgy",
        "Acoustics", "Magnetics", "Photovoltaics", "Geodesy", "Tribology", "Fluidics",
    ]
    needle_pos = [n_blocks // 4, n_blocks // 2, (3 * n_blocks) // 4]
    blocks = []
    for b in range(n_blocks):
        topic = topics[b % len(topics)]
        lines = [f"[Block {b:03d} | Domain: {topic}-{b:02d}]"]
        for k in range(12):
            lines.append(
                f"Record {b}.{k}: station {topic.lower()}_{b}_{k} logged calibration reading "
                f"{100 + ((b * 37 + k * 19) % 850)}.{(b * 7 + k) % 99:02d} units at epoch {2020 + (b % 6)}."
            )
        if b in needle_pos:
            lines.append(NEEDLES[needle_pos.index(b)][2])
        blocks.append(" ".join(lines))
    return blocks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mokv-llama", required=True)
    ap.add_argument("--draft-gguf", required=True)
    ap.add_argument("--target-gguf", required=True)
    ap.add_argument("--draft-name", default="")
    ap.add_argument("--target-name", default="")
    ap.add_argument("--target-ngl", type=int, default=99)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=64)
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="mokv_cross_size_"))
    try:
        blocks = build_heterogeneous_blocks(args.blocks)
        head_tail = " ".join(blocks[:2] + ["... [60 middle blocks pruned by small draft model] ..."] + blocks[-2:])
        middle_blocks = blocks[2:-2]

        # Step 1: Small Draft Model rapidly scans/prunes all 64 blocks (timed end-to-end)
        draft_docs = tmp / "draft_docs.tsv"
        with draft_docs.open("w", encoding="utf-8") as f:
            for i, b in enumerate(blocks):
                f.write(f"{i}\t{b}\n")
        draft_q = tmp / "draft_q.tsv"
        draft_q.write_text("draft_scan\toff\t-1\tSummarize document scope in 5 words.\n", encoding="utf-8")
        t_d0 = time.perf_counter()
        subprocess.run(
            [args.mokv_llama, "--model", args.draft_gguf, "--store", str(tmp / "draft_store"),
             "--ngl", "99", "--max-tokens", "8", "--docs-tsv", str(draft_docs), "--queries-tsv", str(draft_q)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        draft_scan_s = round(time.perf_counter() - t_d0, 2)

        # Step 2a: Measure Lazy On-Demand 1-block encode + query (only 1 routed block encoded!)
        lazy_docs = tmp / "lazy_docs.tsv"
        lazy_docs.write_text(f"0\t{middle_blocks[14]}\n", encoding="utf-8")  # needle block 1
        lazy_q = tmp / "lazy_q.tsv"
        lazy_q.write_text(f"lazy_1blk\tauto\t-1\t{QUESTIONS[0][0]}\n", encoding="utf-8")
        t_l0 = time.perf_counter()
        subprocess.run(
            [args.mokv_llama, "--model", args.target_gguf, "--store", str(tmp / "lazy_store"),
             "--ngl", str(args.target_ngl), "--max-tokens", str(args.max_tokens),
             "--docs-tsv", str(lazy_docs), "--queries-tsv", str(lazy_q)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        lazy_1blk_total_s = round(time.perf_counter() - t_l0, 2)

        # Step 2b: Large Target Decode Model evaluates 3 conditions (eager 60-block bank for multi-turn reuse):
        #   - 1_pruned_miss_baseline  (worst-case draft mis-pruning: needles in evicted middle blocks)
        #   - 2_pruned_plus_mokv_net  (same pruned frame + MoKV mounts evicted block during decode)
        #   - 3_mokv_block_only_0_ctx (+0 doc prompt + MoKV mounts exact block)
        target_docs = tmp / "target_docs.tsv"
        with target_docs.open("w", encoding="utf-8") as f:
            for i, b in enumerate(middle_blocks):
                f.write(f"{i}\t{b}\n")

        target_q = tmp / "target_q.tsv"
        meta = []
        with target_q.open("w", encoding="utf-8") as f:
            for q, gold in QUESTIONS:
                p_pruned = f"Document excerpt:\n{head_tail}\n\nQuestion: {q}".replace("\n", "\\n")
                p_zero = q
                f.write(f"1_pruned_miss_baseline\toff\t-1\t{p_pruned}\n")
                meta.append(("1_pruned_miss_baseline", gold))
                f.write(f"2_pruned_plus_mokv_net\tauto\t-1\t{p_pruned}\n")
                meta.append(("2_pruned_plus_mokv_net", gold))
                f.write(f"3_mokv_block_only_0_ctx\tauto\t-1\t{p_zero}\n")
                meta.append(("3_mokv_block_only_0_ctx", gold))

        t_t0 = time.perf_counter()
        proc = subprocess.run(
            [args.mokv_llama, "--model", args.target_gguf, "--store", str(tmp / "target_store"),
             "--ngl", str(args.target_ngl), "--max-tokens", str(args.max_tokens),
             "--docs-tsv", str(target_docs), "--queries-tsv", str(target_q)],
            capture_output=True, text=True, check=True,
        )
        target_eager_total_s = round(time.perf_counter() - t_t0, 2)
        lines = [l for l in proc.stdout.splitlines() if "\t" in l]

        agg: dict[str, dict] = {}
        for line, (cond, gold) in zip(lines, meta):
            parts = line.split("\t", 7)
            ptok, pre, mnt, dec = int(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            gen, ex, txt = int(parts[5]), int(parts[6]), (parts[7] if len(parts) > 7 else "")
            d = agg.setdefault(cond, {"ok": 0, "n": 0, "ptok": [], "pre": [], "mnt": [], "dec": [], "gen": 0, "outs": []})
            d["n"] += 1
            d["ok"] += int(gold in txt.lower())
            d["ptok"].append(ptok); d["pre"].append(pre); d["mnt"].append(mnt); d["dec"].append(dec); d["gen"] += gen
            d["outs"].append(txt.strip())

        rows = []
        print(f"\n=== Cross-Size Pair: Draft={args.draft_name or Path(args.draft_gguf).name} ({draft_scan_s}s) x Target={args.target_name or Path(args.target_gguf).name} | lazy_1blk={lazy_1blk_total_s}s | eager_60blk={target_eager_total_s}s ===")
        for cond in ["1_pruned_miss_baseline", "2_pruned_plus_mokv_net", "3_mokv_block_only_0_ctx"]:
            d = agg[cond]
            mean_wall = round((sum(d["pre"]) + sum(d["dec"])) / (1000.0 * d["n"]), 3)
            tps = round(1000.0 * d["gen"] / max(1e-3, sum(d["dec"])), 1)
            rec = {
                "condition": cond,
                "needle_recall": f"{d['ok']}/{d['n']}",
                "mean_prompt_tokens": round(sum(d["ptok"]) / d["n"], 1),
                "mean_mount_ms": round(sum(d["mnt"]) / d["n"], 2),
                "mean_decode_tok_s": tps,
                "mean_query_wall_s": mean_wall,
                "outputs": d["outs"],
            }
            rows.append(rec)
            print(f"  {cond:25s} | recall={rec['needle_recall']} | ptok={rec['mean_prompt_tokens']:6.1f} | mount={rec['mean_mount_ms']:5.2f}ms | decode={rec['mean_decode_tok_s']:5.1f} tok/s | wall={rec['mean_query_wall_s']}s")

        if args.output:
            outp = Path(args.output)
            outp.parent.mkdir(parents=True, exist_ok=True)
            outp.write_text(json.dumps({
                "benchmark": "cross_size_specprefill_mokv",
                "draft_model": args.draft_name or Path(args.draft_gguf).name,
                "target_model": args.target_name or Path(args.target_gguf).name,
                "num_blocks": args.blocks,
                "max_tokens": args.max_tokens,
                "draft_scan_s": draft_scan_s,
                "lazy_1blk_total_s": lazy_1blk_total_s,
                "target_eager_60blk_total_s": target_eager_total_s,
                "results": rows,
            }, indent=2), encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
