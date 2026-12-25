# yoroxi-mokv-prefill

[日本語版 README (README.ja.md)](README.ja.md) | [Detailed Benchmarks (EN)](benchmarks/RESULTS.md) | [詳細ベンチマーク (JA)](benchmarks/RESULTS.ja.md) | [Technical Paper (EN)](paper/mokv_prefill_paper.md) | [Core MoKV Repo](https://github.com/yoroxi-lab/yoroxi-mokv)

**Read long prompts and documents fast on limited VRAM — without losing accuracy.**

---

## Key Benefits

1. **Benefit 1 — Flat VRAM on Small GPUs (vs. Naive Full-Sequence HuggingFace Prefill)**
   - In naive HuggingFace PyTorch prefill (`model(input_ids=...)` without `logits_to_keep=1` or chunked prefill), full-sequence `[1, L, vocab]` logits hit OOM on a 16 GB consumer GPU at 8K–32K tokens (`gemma-4-E2B-it` OOMs at 8K; `Qwen3-0.6B` OOMs at 32K). *(Note: optimized serving engines such as vLLM / SGLang / `llama.cpp` or `logits_to_keep=1` avoid this logits-buffer OOM; see [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) for the exact baseline scope.)*
   - With `yoroxi-mokv-prefill`, long documents are split into `256`-token `.mokv` blocks so GPU memory stays **completely flat** (`10.26 GB` on 2B, `1.27 GB` on 0.6B — zero OOMs from 5K to 32K) and reusable across repeated queries.
2. **Benefit 2 — Fast Repeated Queries Over Pre-Encoded Long Documents**
   - After one-time block encoding (amortized across multi-query sessions; e.g., `129.97 s` eager bank encode on 30B MoE, or lazy on-demand encoding), each query processes only your short question while loading the needed memory block on the fly — up to **`3.8×` faster** on 5K–16K single-model runs and **`2.0×–2.6×` faster** per query on 26B–30B MoE models (`-98.7%` prompt tokens).
3. **Difference from Pure Pruning Methods (Eviction Stress Test)**
   - Pure pruning approaches (such as **SpecPrefill** when a needle block is mistakenly pruned) permanently lose evicted facts.
   - To stress-test worst-case pruning failure, our scripts deterministically evict the middle block containing the target needle (`0/3` recall by construction) and test whether **MoKV Safety Net** (saving evicted blocks as `.mokv` and mounting on demand) rescues recall. It recovers **`3/3 (100%)`** on `Qwen3-0.6B`, `Gemma-4-26B-A4B`, and `Qwen3-Swallow-30B-A3B` (and **`6/12 (50%)`** on `gemma-4-E2B-it` hybrid safety-net vs **`12/12 (100%)`** with pure `MoKV Block-Only`).

```
Naive HF Full Read:       [========== 16K–32K Document ==========] ──► High VRAM (OOM on 16 GB) & slow
Evicted Middle (Stress):  [Start] ...pruned (LOST)... [End]        ──► Worst-case pruning loss (0/3 by construction)
MoKV Safety Net:          [Start] ...saved in .mokv... [End]       ──► Mounts evicted block on demand (3/3 on Qwen/26B/30B; 6/12 on E2B)
MoKV Block-Only (O(L)):   [256-tok .mokv blocks] + [Short Query]   ──► Flat VRAM, +0 doc tokens, 12/12 (100%) on all tested models
```

---

## Headline Results (Single 16 GB RTX 5060 Ti)

*All synthetic needle runs use `3` needles per length (`N=3`); see [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) for full tables, Lazy vs. Eager encoding costs (including `129.97 s` eager encode on 30B), `gemma-4-E2B-it` Safety-Net `6/12` details, caveats, and raw JSON files.*

| Experiment | Model(s) | Baseline | **With `yoroxi-mokv-prefill`** |
|---|---|---|---|
| **5K → 32K Long-Doc Reading** (Python `yoroxi-mokv`) | `google/gemma-4-E2B-it` (2B) | Naive HF OOM at 8K / 16K / 32K | **Block-Only: `12/12 (100%)`**, flat **`10.26 GB`** VRAM, **`3.42×` faster** at 5K *(Safety Net hybrid: `6/12 = 50%`)* |
| **5K → 32K Long-Doc Reading** (Python `yoroxi-mokv`) | `Qwen/Qwen3-0.6B` (0.6B) | Naive HF OOM at 32K (`10.61 GB` at 16K) | **Block-Only & Safety Net: `12/12 (100%)`**, flat **`1.27 GB`** VRAM, **`3.82×` faster** |
| **2-Model Eviction Rescue** (16K doc, C++ `mokv-llama`) | `Gemma-4-E4B` (4B) × **`Gemma-4-26B-A4B`** (26B MoE) | Middle-evicted baseline: `0/3` (`3.67 s`) | **Safety Net: `3/3 (100%)`** (`2.87 s`); **Block-Only: `3/3 (100%)`** & **`1.85 s`/query** (`-98.7%` prompt tok) |
| **2-Model Eviction Rescue** (16K doc, C++ `mokv-llama`) | `Qwen3-0.6B` (0.6B) × **`Qwen3-Swallow-30B-A3B`** (30B MoE) | Middle-evicted baseline: `0/3` (`7.13 s`) | **Safety Net: `3/3 (100%)`**; **Block-Only: `3/3 (100%)`** & **`2.75 s`/query** (`2.59×` faster/query; eager bank encode `129.97 s`) |

---

## Quick Start

### Option A: Pure Python (`yoroxi-mokv`, 5K–32K Single-Model)

```bash
pip install -r requirements.txt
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
