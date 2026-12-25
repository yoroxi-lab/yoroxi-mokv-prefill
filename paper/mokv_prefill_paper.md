# O(L) Block Prefill & Cross-Size SpecPrefill + MoKV Safety Net: Breaking the Quadratic Prefill Wall on Single Consumer GPUs

**Author**: yoroxi-lab & Isao Shibuya  
**Date**: December 2026  
**Companion Core Paper**: MoKV ([DOI 10.5281/zenodo.25616974](https://doi.org/10.5281/zenodo.25616974))  
**Detailed Benchmark Report**: [`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md)

---

## Abstract

Standard Transformer prefill scales quadratically ($O(L^2)$) in attention compute and activation memory, causing out-of-memory (OOM) failures even at 8K–32K tokens on 16 GB consumer GPUs. Pruning-based prefill accelerators (e.g., SpecPrefill / head+tail retention) reduce prefill cost to $O(1)$ but permanently lose facts located in evicted middle blocks (`0/3` recall). We evaluate two complementary MoKV-based mechanisms across **four models spanning 0.6B Dense, 2B Hybrid, 26B MoE, and 30B MoE** on a single idle 16 GB RTX 5060 Ti:

1. **$O(L)$ Block Prefill (`mokv_block_only`)**: Encoding long documents into fixed `256`-token `.mokv` KV-cache experts yields strictly linear $O(L)$ encode time and **flat $O(1)$ peak VRAM** (`10.26 GB` on `gemma-4-E2B-it`; `1.27 GB` on `Qwen3-0.6B`, `8.35×` less than 16K full prefill), achieving **`12/12 (100%)`** middle-block needle recall across 5K–32K tokens on both models with up to **`3.82×` faster query wall time** and zero OOMs.
2. **Cross-Size 2-Model SpecPrefill + MoKV Safety Net**: Pairing a small draft pruner (`Gemma-4-E4B` 4B or `Qwen3-0.6B` 0.6B) with a large MoE target (`Gemma-4-26B-A4B` 26B or `Qwen3-Swallow-30B-A3B` 30B via native C++ `mokv-llama`) rescues worst-case draft mis-pruning from **`0/3 → 3/3 (100%)`** on both model families, while pure $O(L)$ block mode cuts prompt tokens by **`-98.7%`** and speeds up target wall time by **`1.98×–2.59×`** (`14.7–22.4 tok/s`).

---

## 1. Architecture

1. **$O(L)$ Block-Only Prefill (`mokv_block_only`)**:
   - Split a long document of length $L$ into $M = \lceil L / B \rceil$ fixed blocks of size $B = 256$ tokens (strictly below hybrid sliding-window limits such as Gemma-4's `512`).
   - Encode each block independently into a quantized `.mokv` expert on disk. Total encode compute is $O(M \cdot B^2) = O(L \cdot B) = O(L)$ with **constant peak VRAM** regardless of $L$.
   - At query time, only the short question (`~21–25` tokens) is prefilled; MoKV dynamically mounts the relevant `.mokv` block(s) during decode with exact orthogonal RoPE alignment.
2. **Cross-Size SpecPrefill + MoKV Safety Net (`pruned_plus_mokv_net`)**:
   - A small draft model rapidly scans the full document and retains global framing (head + tail blocks) in the prompt, while evicted middle blocks remain indexed for MoKV.
   - Because KV caches are incompatible across different model weights, the large target model mounts **its own** `.mokv` KV blocks (either lazily on demand for single-turn queries, or from an eagerly indexed bank for multi-turn reuse). Whenever decode needs a fact dropped by the draft pruner, MoKV mounts it dynamically and recovers `0/3 → 3/3 (100%)`.

---

## 2. Empirical Results (Single Idle 16 GB RTX 5060 Ti)

Full tables, per-length linear encode timings, Lazy vs. Eager cost analysis, and raw JSON links are documented in [`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md).

### 2.1 Multi-Model $O(L)$ Block Prefill (5K / 8K / 16K / 32K, Python `yoroxi-mokv`)
Raw JSONs: [`benchmark_block_prefill_gemma4e2b.json`](../benchmarks/raw/benchmark_block_prefill_gemma4e2b.json) | [`benchmark_block_prefill_qwen3_0.6b.json`](../benchmarks/raw/benchmark_block_prefill_qwen3_0.6b.json)

- **`google/gemma-4-E2B-it` (2B Hybrid)**: `1_full_prefill` OOMs at 8K/16K/32K (`1.671 s`, `14.60 GB` at 5K); `2_specprefill_pruned_only` scores `0/12 (0%)`. In contrast, **`4_mokv_block_only`** achieves **`12/12 (100%)`** across 5K–32K at flat **`10.26 GB` VRAM**, strictly linear encode time (`1.00 s → 1.63 s → 3.31 s → 7.17 s`), and **`0.45–0.49 s`/query** (`3.42×` faster at 5K).
- **`Qwen/Qwen3-0.6B` (0.6B Dense, `--no-think`)**: `1_full_prefill` scales `4.09 GB → 5.95 GB → 10.61 GB → OOM` at 32K; `2_specprefill_pruned_only` scores `0/12 (0%)`. **Both `3_specprefill_plus_mokv` (`1.95–1.98 GB`, `0.50–0.53 s`) and `4_mokv_block_only` (`1.27 GB` flat = `8.35×` less VRAM at 16K, `0.40–0.43 s` = `3.82×` faster, linear encode `1.54 s → 10.29 s`) achieve `12/12 (100%)`**.

### 2.2 Cross-Size 2-Model SpecPrefill + MoKV Safety Net (16K Doc / 64 Blocks, C++ `mokv-llama`, `max_tokens=64`)
Raw JSONs: [`benchmark_cross_gemma4_4b_x_26b.json`](../benchmarks/raw/benchmark_cross_gemma4_4b_x_26b.json) | [`benchmark_cross_qwen3_0.6b_x_30b.json`](../benchmarks/raw/benchmark_cross_qwen3_0.6b_x_30b.json)

- **`Gemma-4-E4B` (4B Draft, `5.30 s` CLI scan) × `Gemma-4-26B-A4B` (26B MoE Target, `UD-IQ4_NL`, `-ngl 22`)**:
  - `1_pruned_miss_baseline`: `0/3 (0%)`, `1,704.3` ptok, `9.3 tok/s`, `3.672 s`.
  - **`2_pruned_plus_mokv_net`**: **`3/3 (100%)`**, `1,704.3` ptok, `28.83 ms` mount, **`2.866 s`**.
  - **`3_mokv_block_only_0_ctx`**: **`3/3 (100%)`**, **`22.3` ptok (`-98.7%`)**, `49.15 ms` mount, **`14.7 tok/s`**, **`1.853 s`** (`1.98×` faster).
- **`Qwen3-0.6B` (0.6B Draft, `3.11 s` CLI scan) × `Qwen3-Swallow-30B-A3B` (30B MoE Target, `IQ4_XS`, `-ngl 24`)**:
  - `1_pruned_miss_baseline`: `0/3 (0%)`, `1,741.3` ptok, `9.1 tok/s`, `7.130 s`.
  - **`2_pruned_plus_mokv_net`**: **`3/3 (100%)`**, `1,741.3` ptok, `16.21 ms` mount, `6.0 tok/s`, `10.319 s` (includes chain-of-thought before `</think>`).
  - **`3_mokv_block_only_0_ctx`**: **`3/3 (100%)`**, **`23.3` ptok (`-98.7%`)**, `12.44 ms` mount, **`22.4 tok/s`** (`2.46×`), **`2.749 s`** (`2.59×` faster).

---

## 3. Limitations & Scope

1. **Worst-Case Pruning Simulation**: `1_pruned_miss_baseline` and `2_specprefill_pruned_only` deterministically evict middle blocks to isolate recovery under draft mis-pruning rather than benchmarking a learned SpecPrefill salience scorer.
2. **Synthetic 3-Needle Benchmarks**: These suites focus on VRAM scaling and pruning rescue; public multi-article QA benchmarks (Stanford SQuAD v1.1) and 1M-token corpus recall are reported in the core [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv) repository.
3. **Cross-Block Attention Trade-Off**: Block-independent encoding trades cross-block prefill attention for $O(L)$ scaling and $O(1)$ peak VRAM. Tasks requiring simultaneous global synthesis across all blocks benefit from pairing with `2_pruned_plus_mokv_net` or hierarchical summaries.
