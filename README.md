# yoroxi-mokv-prefill

[日本語版 README (README.ja.md)](README.ja.md) | [Detailed Benchmarks (EN)](benchmarks/RESULTS.md) | [詳細ベンチマーク (JA)](benchmarks/RESULTS.ja.md) | [Technical Paper (EN)](paper/mokv_prefill_paper.md) | [Core MoKV Repo](https://github.com/yoroxi-lab/yoroxi-mokv)

**Read long documents on a 16 GB GPU without running out of memory — and without losing facts when fast pruning skips them.**

---

## What Problem Does This Solve?

When you feed a long document (8,000–32,000+ tokens) into a local LLM on a consumer GPU (such as a 16 GB RTX card), two common problems happen:

1. **Out-of-Memory (OOM) Crashes & Slow Reading**
   - Normal LLMs read the entire document in one giant pass, so GPU memory grows rapidly with length. Even a small **2B model (`gemma-4-E2B-it`) crashes with OOM at 8K tokens**, and a **0.6B model (`Qwen3-0.6B`) crashes at 32K tokens** on 16 GB VRAM.
   - **What MoKV Prefill does**: Instead of reading the whole document at once, it splits the document into small `256`-token chunks and saves each chunk's internal memory (`.mokv`) to disk once. GPU memory stays **completely flat** no matter how long the document is (`10.26 GB` on 2B; `1.27 GB` on 0.6B — zero OOMs from 5K to 32K).

2. **Fast "Pruning" Methods Lose Skipped Facts Forever (`0/3`)**
   - Speed-up methods like **SpecPrefill** use a fast small model to skim a long document and drop paragraphs that look unimportant, so a large model (e.g., 26B–30B) only has to read the shortened version.
   - The catch: **if the small model accidentally drops a key number or fact — or if you ask a follow-up question about a dropped section — the large model has no way to see it and fails (`0/3`).**
   - **What MoKV Prefill does**: Dropped paragraphs are not thrown away; they are kept as `.mokv` memory blocks on disk. While the large model is answering, MoKV automatically loads back only the exact dropped block needed for that question — **rescuing missed facts from `0/3` back to `3/3 (100%)`**.

```
Normal Full Read:          [========== 16K–32K Document ==========] ──► OOM crash on 16 GB GPU / Slow
Standard SpecPrefill:      [Start] ...skipped (GONE FOREVER)... [End] ──► Fast, but 0/3 if a key fact was skipped
MoKV Safety Net:           [Start] ...saved to .mokv disk...    [End] ──► Large 26B/30B model loads the exact
                                                                          skipped block when answering -> 3/3 (100%)
MoKV Block-Only (O(L)):    [256-tok .mokv blocks] + [Short Question]  ──► Flat GPU memory, +0 doc prompt tokens,
                                                                          up to 3.8× faster responses
```

---

## Headline Results (Single 16 GB RTX 5060 Ti)

*See [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) for full tables, encoding costs (Lazy vs. Eager), draft-model scan times, caveats, and raw JSON files.*

| Experiment | Model(s) | Standard Approach | **With MoKV Prefill** |
|---|---|---|---|
| **5K → 32K Long-Doc Reading** (Python `yoroxi-mokv`) | `google/gemma-4-E2B-it` (2B) | OOM at 8K / 16K / 32K | **`12/12 (100%)`**, flat **`10.26 GB`** VRAM, **`3.42×` faster** at 5K |
| **5K → 32K Long-Doc Reading** (Python `yoroxi-mokv`) | `Qwen/Qwen3-0.6B` (0.6B) | OOM at 32K (`10.61 GB` at 16K) | **`12/12 (100%)`**, flat **`1.27 GB`** VRAM (**`8.35×` less** at 16K), **`3.82×` faster** |
| **2-Model Pruning Rescue** (16K doc, C++ `mokv-llama`) | `Gemma-4-E4B` (4B) × **`Gemma-4-26B-A4B`** (26B MoE) | `0/3` when middle is pruned (`3.67 s`) | **`3/3 (100%)`** with Safety Net (`2.87 s`); **`3/3 (100%)`** & **`1.85 s`** (`14.7 tok/s`) at `-98.7%` prompt tokens |
| **2-Model Pruning Rescue** (16K doc, C++ `mokv-llama`) | `Qwen3-0.6B` (0.6B) × **`Qwen3-Swallow-30B-A3B`** (30B MoE) | `0/3` when middle is pruned (`7.13 s`) | **`3/3 (100%)`** with Safety Net; **`3/3 (100%)`** & **`2.75 s`** (`22.4 tok/s`, **`2.59×` faster**) at `-98.7%` prompt tokens |

---

## Quick Start

```bash
# 1) Long-document O(L) Block Prefill (5K / 8K / 16K / 32K)
python scripts/benchmark_block_prefill.py --model google/gemma-4-E2B-it --lengths 5000,8000,16000,32000
python scripts/benchmark_block_prefill.py --model Qwen/Qwen3-0.6B --no-think --lengths 5000,8000,16000,32000

# 2) Cross-size 2-model SpecPrefill + MoKV Safety Net (uses mokv-llama from yoroxi-mokv-llama-example)
python scripts/benchmark_cross_size_specprefill.py \
  --mokv-llama /path/to/mokv-llama \
  --draft-gguf /path/to/small_draft.gguf \
  --target-gguf /path/to/large_target.gguf \
  --target-ngl 22 --blocks 64 --max-tokens 64
```

---

## Further Reading

- **Full Benchmarks, Methodology, Cost Analysis & Caveats**: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) | [`benchmarks/RESULTS.ja.md`](benchmarks/RESULTS.ja.md)
- **Technical Paper**: [`paper/mokv_prefill_paper.md`](paper/mokv_prefill_paper.md) | [`paper/mokv_prefill_paper.ja.md`](paper/mokv_prefill_paper.ja.md)
- **Related Repositories**: [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv) (Core Python library) | [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example) (Zero-patch C++ `llama.cpp` integration)

## License

MIT License — see [`LICENSE`](LICENSE).
