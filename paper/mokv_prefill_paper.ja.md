# O(L) ブロック Prefill ＆ SpecPrefill + MoKV セーフティネット：単一コンシューマ GPU での二次 Prefill 壁の突破

**著者**: yoroxi-lab & Isao Shibuya  
**日付**: 2026 年 12 月  
**本体論文**: MoKV ([DOI 10.5281/zenodo.25616974](https://doi.org/10.5281/zenodo.25616974))

---

## 概要（Abstract）

標準的な Transformer の Prefill はアテンション計算量・活性化メモリともに文書長に対して二次（$O(L^2)$）で増大し、16 GB コンシューマ GPU では 8K〜32K トークンで容易に OOM（メモリ不足）に至る。一方、先頭＋末尾のみを残して中間を間引く剪定型 Prefill（SpecPrefill 等）は計算量を $O(1)$ に落とせるものの、退避した中間ブロック内の事実を完全に失う（想起 `0/3`）。本稿では、長文を固定長（`256` トークン）の量子化 `.mokv` エキスパートへ分割記憶化することで Prefill 計算を厳密な線形 **$O(L)$**・ピーク VRAM を **完全一定 $O(1)$（`10.26 GB`）** へ落とし、単一 16 GB GPU（`google/gemma-4-E2B-it`）上で 5K〜32K 全域の中間ニードル想起 **`12/12 (100%)`**・5K 時点で全文 Prefill 比 **`3.42 倍`高速（`1.671 s → 0.489 s`）**、8K〜32K では全文 Prefill が OOM する環境で安定動作することを実証した。

---

## 1. アーキテクチャ

1. **$O(L)$ ブロック単位 Prefill（`mokv_block_only`）**:
   - 長さ $L$ の文書を固定長 $B = 256$ トークン（ハイブリッド Sliding-Window 上限 `512` 未満）の $M = \lceil L / B \rceil$ ブロックへ分割し、各ブロックを独立に `int4` `.mokv` へエンコード。総計算量は $O(M \cdot B^2) = O(L \cdot B) = O(L)$、ピーク VRAM は $L$ に依らず定数。
   - 質問時は短いクエリ（約 `24` トークン）のみ Prefill し、Decode 中に MoKV が必要ブロックだけを直交 RoPE シフト付きで動的マウントする。
2. **SpecPrefill + MoKV セーフティネット（`specprefill_plus_mokv`）**:
   - 文書全体の枠組み（先頭＋末尾ブロック、約 `857` トークン）はプロンプトに保持しつつ、間引いた中間ブロックをすべて `.mokv` へ退避。
   - Decode 中に中間ブロックの詳細が必要になった瞬間だけ MoKV が動的補完し、`0/3 → 3/3 (100%)` を VRAM 約 `11.0 GB` 一定で達成する。

---

## 2. 実測結果（単一アイドル 16 GB RTX 5060 Ti）

### 2.1 マルチモデル $O(L)$ Block Prefill（5K / 8K / 16K / 32K）
生 JSON：[`benchmark_block_prefill_gemma4e2b.json`](../benchmarks/raw/benchmark_block_prefill_gemma4e2b.json) | [`benchmark_block_prefill_qwen3_0.6b.json`](../benchmarks/raw/benchmark_block_prefill_qwen3_0.6b.json)

- **`google/gemma-4-E2B-it`（2B Hybrid）**: `1_full_prefill` は 8K/16K/32K で OOM（5K で `1.671 s`・`14.60 GB`）。一方 **`4_mokv_block_only`** は 5K〜32K 全域で **`12/12 (100%)`**・VRAM 完全一定 **`10.26 GB`**・**`0.45–0.49 s`/問**（5K 全文比 `3.42×` 高速）。
- **`Qwen/Qwen3-0.6B`（0.6B Dense, `--no-think`）**: `1_full_prefill` は `4.09 GB → 5.95 GB → 10.61 GB → 32K OOM`、`2_specprefill_pruned_only` は `0/12 (0%)`。対して **`3_specprefill_plus_mokv`（`1.95–1.98 GB`, `0.50–0.53 s`）および `4_mokv_block_only`（VRAM 完全一定 `1.27 GB`＝16K 全文比 `8.35×` 省メモリ、`0.40–0.43 s`＝`3.82×` 高速）の双方が全域 `12/12 (100%)`** を達成！

### 2.2 異サイズ 2 モデル SpecPrefill + MoKV セーフティネット（16K 文書 / 64 ブロック、C++ `mokv-llama`）
生 JSON：[`benchmark_cross_gemma4_4b_x_26b.json`](../benchmarks/raw/benchmark_cross_gemma4_4b_x_26b.json) | [`benchmark_cross_qwen3_0.6b_x_30b.json`](../benchmarks/raw/benchmark_cross_qwen3_0.6b_x_30b.json)

- **`Gemma-4-E4B`（4B Draft, C++ `6.56 s`）/ `Gemma-4-E2B`（2B Draft, PyTorch `6.02 s`）× `Gemma-4-26B-A4B`（26B MoE Target, `UD-IQ4_NL`）**: `1_draft_pruned_only` は `0/3 (0%)`（`3.609 s`）。対して **`2_draft_plus_mokv_net` は 2B / 4B どちらのドラフト剪定でも `3/3 (100%)` に完全回復**（`3.116 s`、MoKV セーフティネットがドラフトの剪定品質への依存を吸収）、さらに **`3_mokv_block_only_0_ctx` は `22.3` tok（`-98.7%`）・`16.6 tok/s`・`0.843 s`/問（`4.28×` 高速）で `3/3 (100%)`**！
- **`Qwen3-0.6B`（0.6B Draft, `3.48 s`）× `Qwen3-Swallow-30B-A3B`（30B MoE Target, `IQ4_XS`）**: `1_draft_pruned_only` は `0/3 (0%)`（`6.119 s`, `4.0 tok/s`）、`2_draft_plus_mokv_net` は `1/3`、**`3_mokv_block_only_0_ctx` は `23.3` tok（`-98.7%`）・`19.6 tok/s`（Decode `4.9×` 高速）・`1.287 s`/問（`4.75×` 高速）で `2/3`**！

---

## 3. 適用範囲と限界

ブロック独立エンコードはブロック間 Prefill アテンションと引き換えに $O(L)$ 計算量・$O(1)$ VRAM を得る手法です。長文 QA・コード検索・ニードル想起・SpecPrefill 救済で極めて有効である一方、文書全体の抽象的な大域要約など全ブロックの同時統合が必須なタスクでは、`specprefill_plus_mokv` や階層要約との併用が有効です。
