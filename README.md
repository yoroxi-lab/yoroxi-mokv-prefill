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

### Benefits
- **Flat VRAM from 5K to 32K**: Keeps peak GPU memory constant (`10.26 GB` on 2B, `1.27 GB` on 0.6B — zero OOMs) vs. naive full-sequence HuggingFace prefill.
- **Fast Repeated Queries**: Processes only your short question at query time (`-98.7%` prompt tokens), running up to **`3.8×` faster** on 5K–16K single-model runs and **`2.0×–2.6×` faster** per query on 26B–30B MoE models.
- **Eviction Safety Net**: When a middle block containing a target fact is evicted, saving it to `.mokv` recovers recall from `0/3 → 3/3 (100%)` on `Qwen3-0.6B`, `Gemma-4-26B-A4B`, and `Qwen3-Swallow-30B-A3B`.

### Trade-Offs & When NOT to Use
- **One-off / throwaway documents**: Upfront block encoding takes time (e.g., `129.97 s` eager bank encode on 30B MoE); for a single query, standard prefill or lazy on-demand encoding is better.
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

## Benchmark Summary (Single 16 GB RTX 5060 Ti)

*Full tables, Lazy vs. Eager encoding costs, caveats, and raw JSON files are in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).*

| Experiment | Model(s) | Baseline | **With `yoroxi-mokv-prefill`** |
|---|---|---|---|
| **5K → 32K Long-Doc Reading** (Python) | `google/gemma-4-E2B-it` (2B) | Naive HF OOM at 8K / 16K / 32K | **Block-Only: `12/12 (100%)`**, flat **`10.26 GB`** VRAM, **`3.42×` faster** at 5K *(Safety Net: `6/12`)* |
| **5K → 32K Long-Doc Reading** (Python) | `Qwen/Qwen3-0.6B` (0.6B) | Naive HF OOM at 32K (`10.61 GB` at 16K) | **Block-Only & Safety Net: `12/12 (100%)`**, flat **`1.27 GB`** VRAM, **`3.82×` faster** |
| **2-Model Eviction Rescue** (16K, C++) | `Gemma-4-E4B` × **`Gemma-4-26B-A4B`** (26B) | Middle-evicted: `0/3` (`3.67 s`) | **Safety Net: `3/3`** (`2.87 s`); **Block-Only: `3/3`** & **`1.85 s`/q** (`-98.7%` prompt tok) |
| **2-Model Eviction Rescue** (16K, C++) | `Qwen3-0.6B` × **`Qwen3-Swallow-30B-A3B`** (30B) | Middle-evicted: `0/3` (`7.13 s`) | **Safety Net: `3/3`**; **Block-Only: `3/3`** & **`2.75 s`/q** (`2.59×` faster/q; eager encode `129.97 s`) |

---

## Documentation & Related Repos

- **Detailed Benchmarks & Cost Analysis**: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) / [`benchmarks/RESULTS.ja.md`](benchmarks/RESULTS.ja.md)
- **Technical Paper**: [`paper/mokv_prefill_paper.md`](paper/mokv_prefill_paper.md) / [`paper/mokv_prefill_paper.ja.md`](paper/mokv_prefill_paper.ja.md)
- **Ecosystem**: [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv) (Core Python) · [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example) (Zero-patch C++ `llama.cpp`) · [`yoroxi-mokv-strata-example`](https://github.com/yoroxi-lab/yoroxi-mokv-strata-example) (2-bit Hybrid MoE PoC)

## License

MIT License — see [`LICENSE`](LICENSE).
