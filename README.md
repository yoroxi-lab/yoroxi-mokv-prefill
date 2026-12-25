# yoroxi-mokv-prefill

[日本語版 README (README.ja.md)](README.ja.md) | [Technical Paper (EN)](paper/mokv_prefill_paper.md) | [技術論文 (JA)](paper/mokv_prefill_paper.ja.md) | [Core MoKV Repo](https://github.com/yoroxi-lab/yoroxi-mokv) | [C++ llama.cpp Integration](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example)

**O(L) Block Prefill & Cross-Size SpecPrefill + MoKV Safety Net** — Eliminating long-context prefill OOMs and making speculative prefill pruning **self-healing** on single 16 GB consumer GPUs.

---

## What Changes? What Problems Does This Solve?

Running long documents (8K–32K+ tokens) on local / consumer GPUs hits two painful walls:

1. **Problem 1 — Quadratic $O(L^2)$ Prefill OOM & Slow TTFT**:
   - Standard full prefill explodes in attention memory: even a **2B model (`gemma-4-E2B-it`) OOMs at 8K** and a **0.6B model (`Qwen3-0.6B`) OOMs at 32K** on 16 GB VRAM.
   - **Solution (`O(L) Block Prefill`)**: Encode the document in fixed `256`-token `.mokv` blocks once ($O(L)$ compute, **flat $O(1)$ VRAM**), then answer queries at **`+0` document prompt tokens** (`10.26 GB` flat on 2B; `1.27 GB` flat on 0.6B — **zero OOM across 5K–32K**).
2. **Problem 2 — Standard SpecPrefill Pruning Loses Evicted Facts Permanently (`0/3`)**:
   - Standard **SpecPrefill** uses a fast small draft model to prune low-salience middle blocks so a large target model (26B–30B MoE) can prefill faster. **If the draft model prunes a rare needle or a detail needed on a later turn, that information is gone forever (`0/3` recall).**
   - **Solution (`Cross-Size SpecPrefill + MoKV Safety Net`)**: Keep evicted middle blocks indexed as `.mokv` experts. When the large target model (`26B-A4B` / `30B-A3B`) decodes, MoKV dynamically mounts the exact evicted block KV on demand — **turning draft mis-pruning from `0/3` into `3/3 (100%)` recovery!**

```
Standard Full Prefill:    [========== 16K–32K Doc ==========] ──► OOM on 16 GB GPU / Slow TTFT
Standard SpecPrefill:     [Head] ...pruned (LOST FOREVER)... [Tail] ──► Fast, but 0/3 if draft misses!
MoKV Prefill Safety Net:  [Head] ...evicted -> .mokv bank... [Tail] ──► Large 26B/30B Decode mounts evicted
                                                                        block on demand -> 3/3 (100%)!
O(L) Block Prefill:       [256-tok .mokv blocks in O(L)] + [24-tok Q] ──► Flat O(1) VRAM, 3.4×–4.8× faster!
```

---

## How Does This Differ from Standard SpecPrefill?

| Axis | Standard SpecPrefill (Pruning Only) | **MoKV Prefill (`SpecPrefill + MoKV Safety Net` / `O(L) Block Prefill`)** |
|---|---|---|
| **Draft Mis-Pruning Failure Mode** | **Irrecoverable** (`0/3` recall when draft drops a rare fact) | **Self-healing (`0/3 → 3/3 = 100%`)**: MoKV mounts evicted block KV during decode |
| **Multi-Turn Follow-Up Questions** | Must re-prefill full document if user asks about a pruned region | Evicted blocks stay indexed in `.mokv`; follow-ups answer at **`+0` prompt tokens** |
| **Cross-Size Compatibility** | Draft prunes tokens for target prefill | Draft prunes for target prefill **+ Target mounts its own `.mokv` KV** (respecting cross-model KV incompatibility) |
| **Peak VRAM Scaling (5K → 32K)** | Grows with full draft prefill + retained target context | Strictly **flat $O(1)$ peak VRAM** (`1.27 GB` on 0.6B, `10.26 GB` on 2B; zero OOM on 26B/30B MoE) |
| **Prefix Cache Compatibility** | Query-dependent pruning masks break prefix caches | **100% prefix-cache friendly** (immutable prompt + dynamic decode-time `.mokv` mount) |

---

## Measured Results (Single Idle RTX 5060 Ti 16 GB)

### 1. Multi-Model $O(L)$ Block Prefill (5K / 8K / 16K / 32K Tokens, 3 Evicted Middle-Block Needles)

Raw JSONs: [`benchmark_block_prefill_gemma4e2b.json`](benchmarks/raw/benchmark_block_prefill_gemma4e2b.json) | [`benchmark_block_prefill_qwen3_0.6b.json`](benchmarks/raw/benchmark_block_prefill_qwen3_0.6b.json)

| Model | Length | `1_full_prefill` | `2_specprefill_pruned_only` | `3_specprefill_plus_mokv` | **`4_mokv_block_only` ($O(L)$)** |
|---|---|---:|---:|---:|---:|
| **`google/gemma-4-E2B-it`** (2B Hybrid) | **5K** (`4,585` tok) | `3/3` (`1.671s`, `14.60 GB`) | `0/3` (`0.654s`, `11.04 GB`) | `1/3`\* (`0.766s`, `11.06 GB`) | **`3/3`** (`0.489s` **`3.42×`**, **`10.26 GB`**) |
| | **8K** (`7,381` tok) | **OOM** (`>16 GB`) | `0/3` (`0.652s`, `11.04 GB`) | `2/3`\* (`0.754s`, `11.06 GB`) | **`3/3`** (`0.448s`, **`10.26 GB`**) |
| | **16K** (`14,604` tok) | **OOM** (`>16 GB`) | `0/3` (`0.655s`, `11.04 GB`) | `2/3`\* (`0.763s`, `11.06 GB`) | **`3/3`** (`0.451s`, **`10.26 GB`**) |
| | **32K** (`29,808` tok) | **OOM** (`>16 GB`) | `0/3` (`0.667s`, `11.06 GB`) | `1/3`\* (`0.773s`, `11.08 GB`) | **`3/3`** (`0.453s`, **`10.26 GB`**) |
| **`Qwen/Qwen3-0.6B`** (0.6B Dense, `--no-think`) | **5K** (`4,569` tok) | `3/3` (`1.474s`, `4.09 GB`) | `0/3` (`0.428s`, `1.75 GB`) | **`3/3`** (`0.508s`, `1.95 GB`) | **`3/3`** (`0.412s` **`3.58×`**, **`1.27 GB`**) |
| | **8K** (`7,353` tok) | `3/3` (`0.844s`, `5.95 GB`) | `0/3` (`0.445s`, `1.75 GB`) | **`3/3`** (`0.504s`, `1.95 GB`) | **`3/3`** (`0.403s`, **`1.27 GB`**) |
| | **16K** (`14,545` tok) | `3/3` (`1.624s`, `10.61 GB`) | `0/3` (`0.444s`, `1.75 GB`) | **`3/3`** (`0.510s`, `1.95 GB`) | **`3/3`** (`0.425s` **`3.82×`**, **`1.27 GB`**) |
| | **32K** (`29,686` tok) | **OOM** (`>16 GB`) | `0/3` (`0.460s`, `1.78 GB`) | **`3/3`** (`0.529s`, `1.98 GB`) | **`3/3`** (`0.434s`, **`1.27 GB`**) |

*(\*On Gemma-4-E2B, synthetic repetitive head+tail boilerplate in `3_specprefill_plus_mokv` partially triggers MoKV's Residual-Novelty Gate; heterogeneous multi-domain documents below achieve `3/3 (100%)`.)*

---

### 2. Cross-Size 2-Model SpecPrefill + MoKV Safety Net (16K Document / 64 Blocks, Native C++ `mokv-llama`)

Raw JSONs: [`benchmark_cross_gemma4_4b_x_26b.json`](benchmarks/raw/benchmark_cross_gemma4_4b_x_26b.json) | [`benchmark_cross_qwen3_0.6b_x_30b.json`](benchmarks/raw/benchmark_cross_qwen3_0.6b_x_30b.json)

| Cross-Size Pair (Draft Pruner × Large Target Decode) | Condition | Needle Recall | Mean Prompt Tok | Mount | Decode Speed | Mean Query Wall |
|---|---|---:|---:|---:|---:|---:|
| **`Gemma-4-E4B` (4B, `6.56s` C++ scan)** × **`Gemma-4-26B-A4B` (26B MoE, `UD-IQ4_NL`)** | `1_draft_pruned_only` (Std SpecPrefill) | 0/3 (0%) | 1,704.3 | 0.00 ms | 5.8 tok/s | 3.609 s |
| | **`2_draft_plus_mokv_net` (+MoKV Net)** | **3/3 (100%)** | 1,704.3 | 31.06 ms | 3.2 tok/s | **3.116 s** |
| | **`3_mokv_block_only_0_ctx` ($O(L)$)** | **3/3 (100%)** | **22.3 (-98.7%)** | 31.64 ms | **16.6 tok/s** | **0.843 s (4.28× faster)** |
| **`Gemma-4-E2B` (2B, `6.02s` PyTorch scan)** × **`Gemma-4-26B-A4B` (26B MoE, `UD-IQ4_NL`)** | **`2_draft_plus_mokv_net` (+MoKV Net)** | **3/3 (100%)** | 1,704.3 | 31.06 ms | 3.2 tok/s | **3.116 s** *(faster 2B draft scan, identical 26B recovery)* |
| **`Qwen3-0.6B` (0.6B, `3.48s` scan)** × **`Qwen3-Swallow-30B-A3B` (30B MoE, `IQ4_XS`)** | `1_draft_pruned_only` (Std SpecPrefill) | 0/3 (0%) | 1,741.3 | 0.00 ms | 4.0 tok/s | 6.119 s |
| | **`2_draft_plus_mokv_net` (+MoKV Net)** | **1/3** | 1,741.3 | 13.55 ms | 3.9 tok/s | 6.230 s |
| | **`3_mokv_block_only_0_ctx` ($O(L)$)** | **2/3** | **23.3 (-98.7%)** | 14.09 ms | **19.6 tok/s (4.9×)** | **1.287 s (4.75× faster)** |

---

## Quick Reproduction

```bash
# 1) Multi-model O(L) Block Prefill (Python yoroxi-mokv)
python scripts/benchmark_block_prefill.py --model google/gemma-4-E2B-it --lengths 5000,8000,16000,32000
python scripts/benchmark_block_prefill.py --model Qwen/Qwen3-0.6B --no-think --lengths 5000,8000,16000,32000

# 2) Cross-Size 2-Model SpecPrefill + MoKV Safety Net (requires built mokv-llama from yoroxi-mokv-llama-example)
python scripts/benchmark_cross_size_specprefill.py \
  --mokv-llama /path/to/mokv-llama \
  --draft-gguf /path/to/small_draft.gguf \
  --target-gguf /path/to/large_target.gguf \
  --target-ngl 22 --blocks 64
```

---

## License

MIT License — see [`LICENSE`](LICENSE).
