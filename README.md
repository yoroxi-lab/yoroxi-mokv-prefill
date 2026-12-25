# yoroxi-mokv-prefill

[日本語版 README (README.ja.md)](README.ja.md) | [Detailed Benchmarks (EN)](benchmarks/RESULTS.md) | [詳細ベンチマーク (JA)](benchmarks/RESULTS.ja.md) | [Technical Paper (EN)](paper/mokv_prefill_paper.md) | [Core MoKV Repo](https://github.com/yoroxi-lab/yoroxi-mokv)

**Read long prompts and documents fast on limited VRAM — without losing accuracy.**

---

## Key Benefits

1. **Benefit 1 — Read Long Prompts on Small VRAM**
   - Even on a single 16 GB consumer GPU, standard LLMs hit out-of-memory (OOM) errors at 8K–32K tokens (`gemma-4-E2B-it` OOMs at 8K; `Qwen3-0.6B` OOMs at 32K).
   - With `yoroxi-mokv-prefill`, long documents are split into small `256`-token memory blocks (`.mokv`) so GPU memory stays **completely flat** (`10.26 GB` on 2B, `1.27 GB` on 0.6B — zero OOMs from 5K to 32K).
2. **Benefit 2 — Read Long Prompts Much Faster**
   - At query time, only your short question is processed while the needed memory block is loaded on the fly — up to **`3.8×` faster** on 5K–16K single-model benchmarks and **`2.0×–2.6×` faster** on 26B–30B MoE models (`-98.7%` prompt tokens).
3. **Difference from Earlier Methods (SpecPrefill, etc.)**
   - Earlier fast-prefill methods like **SpecPrefill** drop (prune) parts of a long document to save time. When an important fact is dropped, that information is gone and answer accuracy collapses (`0/3`).
   - **`yoroxi-mokv-prefill` keeps the dropped blocks in `.mokv` and loads back only the needed block while answering**, preserving answer accuracy (`0/3 → 3/3 = 100%` on our needle-recall benchmarks).

```
Standard Full Read:       [========== 16K–32K Document ==========] ──► High VRAM (OOM on 16 GB) & slow
Standard SpecPrefill:     [Start] ...dropped (LOST)... [End]       ──► Faster, but drops accuracy (0/3)
MoKV Safety Net:          [Start] ...saved in .mokv... [End]       ──► Loads dropped block when answering -> 3/3 (100%)
MoKV Block-Only (O(L)):   [256-tok .mokv blocks] + [Short Query]   ──► Flat VRAM, +0 doc tokens, up to 3.8× faster
```

---

## Headline Results (Single 16 GB RTX 5060 Ti)

*See [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) for full tables, Lazy vs. Eager encoding costs, draft scan times, scope/limitations, and raw JSON files.*

| Experiment | Model(s) | Standard Approach | **With `yoroxi-mokv-prefill`** |
|---|---|---|---|
| **5K → 32K Long-Doc Reading** (Python `yoroxi-mokv`) | `google/gemma-4-E2B-it` (2B) | OOM at 8K / 16K / 32K | **`12/12 (100%)`**, flat **`10.26 GB`** VRAM, **`3.42×` faster** at 5K |
| **5K → 32K Long-Doc Reading** (Python `yoroxi-mokv`) | `Qwen/Qwen3-0.6B` (0.6B) | OOM at 32K (`10.61 GB` at 16K) | **`12/12 (100%)`**, flat **`1.27 GB`** VRAM (**`8.35×` less** at 16K), **`3.82×` faster** |
| **2-Model Pruning Rescue** (16K doc, C++ `mokv-llama`) | `Gemma-4-E4B` (4B) × **`Gemma-4-26B-A4B`** (26B MoE) | `0/3` when middle is pruned (`3.67 s`) | **`3/3 (100%)`** with Safety Net (`2.87 s`); **`3/3 (100%)`** & **`1.85 s`** (`14.7 tok/s`, `-98.7%` prompt tok) |
| **2-Model Pruning Rescue** (16K doc, C++ `mokv-llama`) | `Qwen3-0.6B` (0.6B) × **`Qwen3-Swallow-30B-A3B`** (30B MoE) | `0/3` when middle is pruned (`7.13 s`) | **`3/3 (100%)`** with Safety Net; **`3/3 (100%)`** & **`2.75 s`** (`22.4 tok/s`, **`2.59×` faster**, `-98.7%` prompt tok) |

---

## Quick Start

### Option A: Pure Python (`yoroxi-mokv`, 5K–32K Single-Model)

```bash
python scripts/benchmark_block_prefill.py --model google/gemma-4-E2B-it --lengths 5000,8000,16000,32000
python scripts/benchmark_block_prefill.py --model Qwen/Qwen3-0.6B --no-think --lengths 5000,8000,16000,32000
```

### Option B: Fast Native C++ (`yoroxi-mokv-llama-example`, 26B–30B MoE & Large-Scale Runs)

For native GPU speed and 26B–30B GGUF models, build `mokv-llama` from [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example) and run:

```bash
python scripts/benchmark_cross_size_specprefill.py \
  --mokv-llama /path/to/mokv-llama \
  --draft-gguf /path/to/small_draft.gguf \
  --target-gguf /path/to/large_target.gguf \
  --target-ngl 22 --blocks 64 --max-tokens 64
```

---

## Further Reading

- **Detailed Benchmarks, Methodology, Cost Analysis & Caveats**: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) | [`benchmarks/RESULTS.ja.md`](benchmarks/RESULTS.ja.md)
- **Technical Paper**: [`paper/mokv_prefill_paper.md`](paper/mokv_prefill_paper.md) | [`paper/mokv_prefill_paper.ja.md`](paper/mokv_prefill_paper.ja.md)
- **Related Repositories**: [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv) (Core Python library) | [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example) (Zero-patch C++ `llama.cpp` integration)

## License

MIT License — see [`LICENSE`](LICENSE).
