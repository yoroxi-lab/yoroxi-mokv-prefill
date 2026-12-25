# yoroxi-mokv-prefill

[日本語版 README (README.ja.md)](README.ja.md) | [Detailed Benchmarks (EN)](benchmarks/RESULTS.md) | [Technical Paper (EN)](paper/mokv_prefill_paper.md) | [Core MoKV Repo](https://github.com/yoroxi-lab/yoroxi-mokv)

> **Split long 8K–32K+ documents into reusable 256-token `.mokv` blocks — flat $O(1)$ VRAM, fast repeated queries, and an eviction safety net.**

---

## Why MoKV Prefill? (Benefits & Trade-Offs)

Instead of re-running a massive prefill over an entire long document on every query — or permanently losing evicted facts under pure pruning — `yoroxi-mokv-prefill` encodes documents once into `256`-token `.mokv` blocks and mounts only the relevant block(s) at decode time (`+0` document tokens in the query prompt).

```
Naive HF Full Read:       [========== 16K–32K Document ==========] ──► High VRAM (OOM on 16 GB) & slow
Evicted Middle (Stress):  [Start] ...pruned (LOST)... [End]        ──► Worst-case pruning loss (0/3 by construction)
MoKV Safety Net:          [Start] ...saved in .mokv... [End]       ──► Mounts evicted block on demand (3/3 on Qwen/26B/30B; 6/12 on E2B)
MoKV Block-Only (O(L)):   [256-tok .mokv blocks] + [Short Query]   ──► Flat VRAM, +0 doc tokens, 12/12 (100%) on all tested models
```

### Comparison Matrix (Wins & Trade-Offs)

| Dimension | Standard Full Prefill | Pure Pruning (e.g., SpecPrefill) | **MoKV Block Prefill & Safety Net** |
|---|:---:|:---:|:---:|
| **Peak VRAM on Long Docs** | Grows with $L$ (OOM on naive HF) | Reduced | **Flat $O(1)$ (`8.35×` less on 0.6B at 16K)** |
| **Repeated Queries on Same Doc** | Re-prefills or holds huge KV | Fast | **Fast (`-98.7%` prompt tok, up to `3.82×`)** |
| **Recovery After Wrong Pruning** | N/A | **Lost (`0/3` in stress test)** | **Rescued (`3/3` on Qwen/26B/30B; `6/12` E2B hybrid)** |
| **Single-Use / Throwaway Doc Cost** | **Best (no block bank build)** | **Fast (single pass)** | Higher if eager-encoding all blocks upfront |
| **Full-Doc Dense Summarization** | **Strong (full attention)** | Partial | **Not suited** (targeted recall via `top_k` blocks) |
| **Model Portability & Disk Size** | **No extra files** | **No extra files** | Model-bound `.mokv` files on disk |

### Trade-Offs & When NOT to Use
- **One-off / throwaway documents**: Upfront eager block encoding has non-trivial compute cost (amortized across repeated queries); for a single query, standard prefill or lazy on-demand encoding is better.
- **Optimized serving engines**: Our OOM comparison is against naive HuggingFace PyTorch prefill (`model(input_ids=...)` without `logits_to_keep=1` or chunked prefill); engines such as vLLM / SGLang / `llama.cpp` avoid that logits-buffer OOM.
- **Synthetic stress-test scope**: Current needle runs use `N = 3` synthetic needles per length with deterministic middle-block eviction (`0/3` by construction), and hybrid Safety Net achieved `6/12 (50%)` on `gemma-4-E2B-it` (vs. `12/12 = 100%` for pure `MoKV Block-Only`).
- **Full-document dense summarization**: Designed for targeted recall over long documents, not summarizing all 32K tokens simultaneously in one pass.

---

## Quick Start

### Option A: Pure Python (`yoroxi-mokv`, 5K–32K Single-Model)

```bash
pip install -r requirements.txt
python scripts/benchmark_block_prefill.py --model google/gemma-4-E2B-it --lengths 5000,8000,16000,32000
python scripts/benchmark_block_prefill.py --model Qwen/Qwen3-0.6B --no-think --lengths 5000,8000,16000,32000
```

### Option B: Fast Native C++ (`yoroxi-mokv-llama-example`, 26B–30B MoE)

Build `mokv-llama` from [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example) and run:

```bash
python scripts/benchmark_cross_size_specprefill.py \
  --mokv-llama /path/to/mokv-llama \
  --draft-gguf /path/to/small_draft.gguf \
  --target-gguf /path/to/large_target.gguf \
  --target-ngl 22 --blocks 64 --max-tokens 64
```

---

## Benchmark Summary (MoKV Prefill vs. Non-MoKV Baselines)

| Experiment | Model(s) | Baseline (Non-MoKV) | **`yoroxi-mokv-prefill` vs. Baseline** |
|---|---|---|---|
| **5K → 32K Long-Doc Reading** (Python) | `google/gemma-4-E2B-it` (2B) | Naive HF OOM at 8K / 16K / 32K | **Block-Only: `12/12 (100%)`**, flat VRAM (0 OOM), **`3.42×` faster** at 5K *(Safety Net: `6/12`)* |
| **5K → 32K Long-Doc Reading** (Python) | `Qwen/Qwen3-0.6B` (0.6B) | Naive HF OOM at 32K | **Block-Only & Safety Net: `12/12 (100%)`**, **`8.35×` less VRAM** at 16K, **`3.82×` faster** |
| **2-Model Eviction Rescue** (16K, C++) | `Gemma-4-E4B` × **`Gemma-4-26B-A4B`** (26B) | Middle-evicted: `0/3` | **Safety Net: `3/3`** (**`1.28×` faster**); **Block-Only: `3/3`** & **`1.98×` faster/q** (`-98.7%` prompt tok) |
| **2-Model Eviction Rescue** (16K, C++) | `Qwen3-0.6B` × **`Qwen3-Swallow-30B-A3B`** (30B) | Middle-evicted: `0/3` | **Safety Net: `3/3`**; **Block-Only: `3/3`** & **`2.59×` faster/q** (`-98.7%` prompt tok; excl. one-time eager encode) |

*\*Measured on a single idle RTX 5060 Ti 16 GB. For absolute timings (`s`/`ms`), VRAM (`GB`), eager vs. lazy encode costs, caveats, and raw JSON files, see [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).*

---

## Documentation & Related Repos

- **Detailed Benchmarks & Cost Analysis**: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) / [`benchmarks/RESULTS.ja.md`](benchmarks/RESULTS.ja.md)
- **Technical Paper**: [`paper/mokv_prefill_paper.md`](paper/mokv_prefill_paper.md) / [`paper/mokv_prefill_paper.ja.md`](paper/mokv_prefill_paper.ja.md)
- **Ecosystem**: [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv) (Core Python) · [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example) (Zero-patch C++ `llama.cpp`) · [`yoroxi-mokv-strata-example`](https://github.com/yoroxi-lab/yoroxi-mokv-strata-example) (2-bit Hybrid MoE PoC)

## License

MIT License — see [`LICENSE`](LICENSE).
