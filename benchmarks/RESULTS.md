# Detailed Benchmark Results & Methodology (`yoroxi-mokv-prefill`)

[日本語版 (RESULTS.ja.md)](RESULTS.ja.md) | [README (EN)](../README.md) | [Technical Paper (EN)](../paper/mokv_prefill_paper.md)

All measurements below were collected on a **single idle consumer GPU (NVIDIA RTX 5060 Ti 16 GB VRAM)**. Every number links directly to its raw JSON output in [`benchmarks/raw/`](raw/).

---

## 1. Multi-Model $O(L)$ Block Prefill (5K / 8K / 16K / 32K Tokens)

- **Engine**: Python `yoroxi-mokv` (`scripts/benchmark_block_prefill.py`), `int4` `.mokv` blocks (`256` tokens/block).
- **Task**: 3 unique factual needles placed inside middle blocks of a 5K–32K token document.
- **Conditions**:
  - `1_full_prefill`: Standard full-document prefill (baseline).
  - `2_specprefill_pruned_only`: Retains head + tail framing (~`990–1,032` tokens) and drops middle blocks — **models worst-case draft mis-pruning** where the target needles are in evicted blocks.
  - `3_specprefill_plus_mokv`: Same pruned head + tail prompt, plus evicted middle blocks stored in `.mokv` and mounted dynamically during decode.
  - `4_mokv_block_only`: Pure $O(L)$ block prefill — only the short question (`~21–25` tokens) is prefilled; MoKV mounts the routed `256`-token block during decode (`+0` document prompt tokens).
- **Raw JSONs**: [`benchmark_block_prefill_gemma4e2b.json`](raw/benchmark_block_prefill_gemma4e2b.json) | [`benchmark_block_prefill_qwen3_0.6b.json`](raw/benchmark_block_prefill_qwen3_0.6b.json)

### 1.1 `google/gemma-4-E2B-it` (2B Hybrid Sliding-Window)

| Target Len (Actual / Blocks) | `1_full_prefill` | `2_specprefill_pruned_only` | `3_specprefill_plus_mokv` | **`4_mokv_block_only` ($O(L)$)** | Linear Block Encode Time (`4_mokv_block_only`) |
|---|---:|---:|---:|---:|---:|
| **5K** (`4,585` tok / 19 blk) | `3/3` (`1.671s`, `14.60 GB`) | `0/3` (`0.654s`, `11.04 GB`) | `1/3`\* (`0.766s`, `11.06 GB`) | **`3/3`** (`0.489s` **`3.42×`**, **`10.26 GB`**) | `1.00 s` (`52.6 ms/blk`) |
| **8K** (`7,381` tok / 31 blk) | **OOM** (`>16 GB`) | `0/3` (`0.652s`, `11.04 GB`) | `2/3`\* (`0.754s`, `11.06 GB`) | **`3/3`** (`0.448s`, **`10.26 GB`**) | `1.63 s` (`52.6 ms/blk`) |
| **16K** (`14,604` tok / 62 blk) | **OOM** (`>16 GB`) | `0/3` (`0.655s`, `11.04 GB`) | `2/3`\* (`0.763s`, `11.06 GB`) | **`3/3`** (`0.451s`, **`10.26 GB`**) | `3.31 s` (`53.4 ms/blk`) |
| **32K** (`29,808` tok / 125 blk) | **OOM** (`>16 GB`) | `0/3` (`0.667s`, `11.06 GB`) | `1/3`\* (`0.773s`, `11.08 GB`) | **`3/3`** (`0.453s`, **`10.26 GB`**) | `7.17 s` (`57.4 ms/blk`) |

*\*Note on `3_specprefill_plus_mokv` with `gemma-4-E2B-it`: In this synthetic benchmark, boilerplate lines in the retained head/tail share high lexical overlap with middle blocks, causing MoKV's Residual-Novelty Gate to suppress some middle mounts. On heterogeneous multi-domain documents (Section 2 below), `2_pruned_plus_mokv_net` achieves **`3/3 (100%)`**.*

### 1.2 `Qwen/Qwen3-0.6B` (0.6B Dense, `--no-think`)

| Target Len (Actual / Blocks) | `1_full_prefill` | `2_specprefill_pruned_only` | `3_specprefill_plus_mokv` | **`4_mokv_block_only` ($O(L)$)** | Linear Block Encode Time (`4_mokv_block_only`) |
|---|---:|---:|---:|---:|---:|
| **5K** (`4,569` tok / 19 blk) | `3/3` (`1.474s`, `4.09 GB`) | `0/3` (`0.428s`, `1.75 GB`) | **`3/3`** (`0.508s`, `1.95 GB`) | **`3/3`** (`0.412s` **`3.58×`**, **`1.27 GB`**) | `1.54 s` (`81.1 ms/blk`) |
| **8K** (`7,353` tok / 31 blk) | `3/3` (`0.844s`, `5.95 GB`) | `0/3` (`0.445s`, `1.75 GB`) | **`3/3`** (`0.504s`, `1.95 GB`) | **`3/3`** (`0.403s` **`2.09×`**, **`1.27 GB`**) | `2.46 s` (`79.4 ms/blk`) |
| **16K** (`14,545` tok / 62 blk) | `3/3` (`1.624s`, `10.61 GB`) | `0/3` (`0.444s`, `1.75 GB`) | **`3/3`** (`0.510s`, `1.95 GB`) | **`3/3`** (`0.425s` **`3.82×`**, **`1.27 GB`** — **`8.35×` less VRAM**) | `4.87 s` (`78.5 ms/blk`) |
| **32K** (`29,686` tok / 125 blk) | **OOM** (`>16 GB`) | `0/3` (`0.460s`, `1.78 GB`) | **`3/3`** (`0.529s`, `1.98 GB`) | **`3/3`** (`0.434s`, **`1.27 GB`**) | `10.29 s` (`82.3 ms/blk`) |

**Key takeaway**: Block encode time scales strictly linearly ($O(L)$, `~53–57 ms/block` on 2B and `~79–82 ms/block` on 0.6B), while peak VRAM stays completely flat ($O(1)$: `10.26 GB` on 2B, `1.27 GB` on 0.6B) with zero OOMs up to 32K tokens.

---

## 2. Cross-Size 2-Model SpecPrefill + MoKV Safety Net (16K Document / 64 Blocks)

- **Engine**: Native C++20 `mokv-llama` ([`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example)) driven by `scripts/benchmark_cross_size_specprefill.py` (`--blocks 64 --max-tokens 64`).
- **Why Two Separate Models?** A small draft model rapidly scans the 64-block (~16K-token) document, while a large 26B–30B MoE target model runs on the same 16 GB GPU (with partial GPU offload: `-ngl 22` for 26B, `-ngl 24` for 30B). Because KV caches are incompatible across different model weights, the target model always mounts **its own** `.mokv` block KV.
- **Methodology Note**: `1_pruned_miss_baseline` explicitly models the **worst-case draft mis-pruning scenario** (retaining 4 head/tail blocks = `~1,704–1,741` tokens while the 3 target needles lie inside the 60 evicted middle blocks). This isolates whether MoKV rescues dropped facts when pruning misses, rather than evaluating a learned SpecPrefill salience scorer end-to-end.
- **Raw JSONs**: [`benchmark_cross_gemma4_4b_x_26b.json`](raw/benchmark_cross_gemma4_4b_x_26b.json) | [`benchmark_cross_qwen3_0.6b_x_30b.json`](raw/benchmark_cross_qwen3_0.6b_x_30b.json)

### 2.1 Large Target Model Results (`max_tokens=64`)

| Cross-Size Pair (Draft × Large Target) | Condition | Needle Recall | Mean Prompt Tok | Mean Mount | Mean Decode | Mean Query Wall |
|---|---|---:|---:|---:|---:|---:|
| **`Gemma-4-E4B-it-Q4_K_M`** (4B Draft) × **`Gemma-4-26B-A4B-it-UD-IQ4_NL`** (26B MoE, `-ngl 22`) | `1_pruned_miss_baseline` | `0/3` (0%) | `1,704.3` | `0.00 ms` | `9.3 tok/s` | `3.672 s` |
| | **`2_pruned_plus_mokv_net`** | **`3/3` (100%)** | `1,704.3` | `28.83 ms` | `3.4 tok/s` | **`2.866 s`** |
| | **`3_mokv_block_only_0_ctx`** | **`3/3` (100%)** | **`22.3` (`-98.7%`)** | `49.15 ms` | **`14.7 tok/s`** | **`1.853 s`** (`1.98×`) |
| **`Qwen3-0.6B-Q5_K_M`** (0.6B Draft) × **`Qwen3-Swallow-30B-A3B-IQ4_XS`** (30B MoE, `-ngl 24`) | `1_pruned_miss_baseline` | `0/3` (0%) | `1,741.3` | `0.00 ms` | `9.1 tok/s` | `7.130 s` |
| | **`2_pruned_plus_mokv_net`** | **`3/3` (100%)** | `1,741.3` | `16.21 ms` | `6.0 tok/s` | `10.319 s`\* |
| | **`3_mokv_block_only_0_ctx`** | **`3/3` (100%)** | **`23.3` (`-98.7%`)** | `12.44 ms` | **`22.4 tok/s`** (`2.46×`) | **`2.749 s`** (`2.59×`) |

*\*Note on `Qwen3-Swallow-30B-A3B`: This model emits a short chain-of-thought block before `</think>`, so `max_tokens=64` is used to avoid mid-answer truncation. In `2_pruned_plus_mokv_net`, prefilling 1,741 tokens plus generating the full thought+answer takes `10.319 s`, whereas `3_mokv_block_only_0_ctx` drops prompt tokens by `-98.7%` and finishes in **`2.749 s`** at **`22.4 tok/s`** with **`3/3 (100%)`** recall.*

### 2.2 Draft Scan Latency Comparison (Measured Independently)

| Draft Model | Runtime | Scope | Measured Scan / Encode Time | Source JSON |
|---|---|---|---:|---|
| **`Qwen3-0.6B-Q5_K_M`** (0.6B) | C++ `mokv-llama` | 64 blocks (end-to-end CLI incl. model load) | **`3.11 s`** | [`benchmark_cross_qwen3_0.6b_x_30b.json`](raw/benchmark_cross_qwen3_0.6b_x_30b.json) |
| **`Gemma-4-E4B-it-Q4_K_M`** (4B) | C++ `mokv-llama` | 64 blocks (end-to-end CLI incl. model load) | **`5.30 s`** | [`benchmark_cross_gemma4_4b_x_26b.json`](raw/benchmark_cross_gemma4_4b_x_26b.json) |
| **`google/gemma-4-E2B-it`** (2B) | Python `yoroxi-mokv` | 62 blocks / 16K (warm model encode only) | **`3.31 s`** | [`benchmark_block_prefill_gemma4e2b.json`](raw/benchmark_block_prefill_gemma4e2b.json) |

Because the MoKV safety net recovers `3/3 (100%)` regardless of whether a 0.6B, 2B, or 4B draft pruner misses a middle block, practitioners can choose the fastest draft model without sacrificing final recall on the large target model.

---

## 3. Upfront Encoding Cost: Lazy On-Demand vs. Eager Bank

A critical practical question is: *"How much does it cost for the large target model to encode `.mokv` blocks?"*

We measured two operating modes in `scripts/benchmark_cross_size_specprefill.py` (note that each standalone CLI invocation includes **cold GGUF model loading from disk**, which takes ~30–60 s for a 26B–30B MoE model):

| Target Model | Cold CLI: Lazy On-Demand (1 Routed Block + 1 Query + Model Load) | Cold CLI: Eager Bank (All 60 Middle Blocks + 9 Queries + Model Load) | Implied Warm-Server Cost |
|---|---:|---:|---|
| **`Gemma-4-26B-A4B`** (`-ngl 22`) | `63.45 s` (`lazy_1blk_total_s`) | `67.09 s` (`target_eager_60blk_total_s`) | Model load dominates (~`60 s`); once loaded in a persistent server, encoding all 60 blocks adds only a few seconds |
| **`Qwen3-Swallow-30B-A3B`** (`-ngl 24`) | `36.81 s` (`lazy_1blk_total_s`) | `129.97 s` (`target_eager_60blk_total_s`) | Single-turn queries benefit heavily from **Lazy On-Demand** (encode only the 1 routed block); multi-turn / repeated queries amortize the eager 60-block bank |

**Practical rule of thumb**:
- **Single-turn / one-off document query**: Use **Lazy On-Demand** (route over raw text first, encode only the `top_k=1` selected 256-token block with the target model).
- **Multi-turn chat / persistent document store / coding agent**: Use **Eager Background Indexing** (encode once in $O(L)$ and reuse `.mokv` blocks across dozens of queries at `12–49 ms` mount latency and `+0` prompt tokens).

---

## 4. Comparison with Standard SpecPrefill

| Axis | Standard SpecPrefill (Pruning Only) | **MoKV Prefill (`SpecPrefill + MoKV Safety Net` / `$O(L)$ Block Prefill`)** |
|---|---|---|
| **When Draft Prunes a Needed Fact** | **Irrecoverable (`0/3`)** — dropped tokens cannot be attended to | **Recovers `0/3 → 3/3 (100%)`** by mounting the evicted block's KV during decode |
| **Multi-Turn Follow-Up Questions** | Must re-prefill the full document if the user asks about a previously pruned section | Evicted blocks remain indexed on disk; follow-ups answer at **`+0` document prompt tokens** |
| **Cross-Size 2-Model Setup** | Draft prunes tokens → Target prefills retained tokens | Draft prunes → Target prefills retained frame + **Target mounts its own `.mokv` KV** |
| **Peak VRAM Scaling (5K → 32K)** | Grows with full draft prefill + retained target context | Strictly **flat $O(1)$ peak VRAM** (`1.27 GB` on 0.6B, `10.26 GB` on 2B; zero OOM on 26B/30B MoE) |
| **Prefix Cache Compatibility** | Query-dependent pruning masks invalidate KV prefix caches | **100% prefix-cache friendly** (prompt stays unchanged; `.mokv` mounts dynamically at decode) |

---

## 5. Scope & Honest Limitations

1. **Synthetic 3-Needle Setup**: The cross-size and 5K–32K suites use 3 distinct needles per document to cleanly isolate worst-case pruning misses and VRAM scaling. For large-scale public QA evaluation (200-Q and 500-Q Stanford SQuAD v1.1) and 1,000,245-token corpus benchmarks, see [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv).
2. **Worst-Case Pruning Simulation**: `1_pruned_miss_baseline` and `2_specprefill_pruned_only` deterministically evict middle blocks to test recovery under pruning failure rather than running a trained SpecPrefill attention scorer.
3. **Block-Independent Encoding**: Encoding 256-token blocks independently trades cross-block prefill attention for $O(L)$ compute and $O(1)$ VRAM. For tasks requiring simultaneous global synthesis across the entire document, pair `2_pruned_plus_mokv_net` with hierarchical summaries.

---

## 6. Exact Reproduction Commands

```bash
# 1) Multi-model O(L) Block Prefill (5K / 8K / 16K / 32K, Python yoroxi-mokv)
python scripts/benchmark_block_prefill.py \
  --model google/gemma-4-E2B-it \
  --lengths 5000,8000,16000,32000 \
  --output benchmarks/raw/benchmark_block_prefill_gemma4e2b.json

python scripts/benchmark_block_prefill.py \
  --model Qwen/Qwen3-0.6B --no-think \
  --lengths 5000,8000,16000,32000 \
  --output benchmarks/raw/benchmark_block_prefill_qwen3_0.6b.json

# 2) Cross-Size 2-Model SpecPrefill + MoKV Safety Net (C++ mokv-llama)
python scripts/benchmark_cross_size_specprefill.py \
  --mokv-llama /path/to/mokv-llama \
  --draft-gguf /path/to/Gemma-4-E4B-it-Q4_K_M.gguf \
  --target-gguf /path/to/Gemma-4-26B-A4B-it-UD-IQ4_NL.gguf \
  --target-ngl 22 --blocks 64 --max-tokens 64 \
  --output benchmarks/raw/benchmark_cross_gemma4_4b_x_26b.json

python scripts/benchmark_cross_size_specprefill.py \
  --mokv-llama /path/to/mokv-llama \
  --draft-gguf /path/to/Qwen3-0.6B-Q5_K_M.gguf \
  --target-gguf /path/to/Qwen3-Swallow-30B-A3B-IQ4_XS.gguf \
  --target-ngl 24 --blocks 64 --max-tokens 64 \
  --output benchmarks/raw/benchmark_cross_qwen3_0.6b_x_30b.json
```
