# O(L) ブロック Prefill ＆ 異サイズ SpecPrefill + MoKV セーフティネット：単一コンシューマ GPU での二次 Prefill 壁の突破

**著者**: yoroxi-lab & Isao Shibuya  
**日付**: 2026 年 12 月  
**本体論文**: MoKV ([DOI 10.5281/zenodo.25616974](https://doi.org/10.5281/zenodo.25616974))  
**詳細ベンチマーク報告**: [`benchmarks/RESULTS.ja.md`](../benchmarks/RESULTS.ja.md)

---

## 概要（Abstract）

標準的な Transformer の Prefill はアテンション計算量・活性化メモリともに文書長に対して二次（$O(L^2)$）で増大し、16 GB コンシューマ GPU では 8K〜32K トークンで容易に OOM（メモリ不足）に至る。一方、先頭＋末尾のみを残して中間を間引く剪定型 Prefill（SpecPrefill 等）は計算量を $O(1)$ に落とせるものの、退避した中間ブロック内の事実を永久に失う（想起 `0/3`）。本稿では、単一アイドル 16 GB RTX 5060 Ti 上で **0.6B Dense・2B Hybrid・26B MoE・30B MoE の 4 モデル** にわたり、2 つの MoKV ベース手法を実証した：

1. **$O(L)$ ブロック単位 Prefill（`mokv_block_only`）**: 長文を固定長（`256` トークン）の `.mokv` エキスパートへ分割記憶化することで、エンコード時間を厳密な線形 **$O(L)$**、ピーク VRAM を **完全一定 $O(1)$**（`gemma-4-E2B-it` で `10.26 GB`、`Qwen3-0.6B` で `1.27 GB`＝16K 全文比 `8.35×` 省メモリ）へ落とし、両モデルとも 5K〜32K 全域で **`12/12 (100%)`**・最大 **`3.82×` 高速**・OOM ゼロを達成した。
2. **異サイズ 2 モデル SpecPrefill + MoKV セーフティネット**: 小型ドラフトモデル（`Gemma-4-E4B` 4B / `Qwen3-0.6B` 0.6B）と大型 MoE ターゲットモデル（`Gemma-4-26B-A4B` 26B / `Qwen3-Swallow-30B-A3B` 30B、C++ `mokv-llama`）を組み合わせ、ドラフト剪定ミス最悪ケースを両系統で **`0/3 → 3/3 (100%)`** へ完全救済した。さらに純粋な $O(L)$ ブロック方式では文書プロンプトを **`-98.7%`** 削減し、応答時間を **`1.98×〜2.59×`** 高速化（`14.7〜22.4 tok/s`）した。

---

## 1. アーキテクチャ

1. **$O(L)$ ブロック単位 Prefill（`mokv_block_only`）**:
   - 長さ $L$ の文書を固定長 $B = 256$ トークン（ハイブリッド Sliding-Window 上限 `512` 未満）の $M = \lceil L / B \rceil$ ブロックへ分割し、各ブロックを独立に量子化 `.mokv` へエンコードする。総計算量は $O(M \cdot B^2) = O(L \cdot B) = O(L)$、ピーク VRAM は $L$ に依らず定数となる。
   - 質問時は短いクエリ（約 `21〜25` トークン）のみ Prefill し、Decode 中に MoKV が必要ブロックだけを直交 RoPE シフト付きで動的マウントする。
2. **異サイズ 2 モデル SpecPrefill + MoKV セーフティネット（`pruned_plus_mokv_net`）**:
   - 小型ドラフトモデルが文書全体を高速スキャンして先頭＋末尾の枠組みを残し、間引いた中間ブロックは MoKV 用にインデックス保持する。
   - 異種モデル間で KV キャッシュは非互換であるため、大型ターゲットモデルは**自身の `.mokv` KV** をマウントする（単発質問では必要 1 ブロックのみ遅延変換する Lazy モード、反復利用では事前変換する Eager モードを選択可能）。Decode 中にドラフトが落とした事実が必要になった瞬間だけ MoKV が動的補完し、`0/3 → 3/3 (100%)` を回復する。

---

## 2. 実測結果（単一アイドル 16 GB RTX 5060 Ti）

詳細な計測表・文書長別の線形変換時間・Lazy vs Eager コスト分析・生 JSON リンクは [`benchmarks/RESULTS.ja.md`](../benchmarks/RESULTS.ja.md) を参照。

### 2.1 マルチモデル $O(L)$ Block Prefill（5K / 8K / 16K / 32K、Python `yoroxi-mokv`）
生 JSON：[`benchmark_block_prefill_gemma4e2b.json`](../benchmarks/raw/benchmark_block_prefill_gemma4e2b.json) | [`benchmark_block_prefill_qwen3_0.6b.json`](../benchmarks/raw/benchmark_block_prefill_qwen3_0.6b.json)

- **`google/gemma-4-E2B-it`（2B Hybrid）**: `1_full_prefill` は 8K/16K/32K で OOM（5K で `1.671 s`・`14.60 GB`）、`2_specprefill_pruned_only` は `0/12 (0%)`。一方 **`4_mokv_block_only`** は 5K〜32K 全域で **`12/12 (100%)`**・VRAM 完全一定 **`10.26 GB`**・線形変換時間（`1.00 s → 1.63 s → 3.31 s → 7.17 s`）・**`0.45–0.49 s`/問**（5K 全文比 `3.42×` 高速）。
- **`Qwen/Qwen3-0.6B`（0.6B Dense, `--no-think`）**: `1_full_prefill` は `4.09 GB → 5.95 GB → 10.61 GB → 32K OOM`、`2_specprefill_pruned_only` は `0/12 (0%)`。対して **`3_specprefill_plus_mokv`（`1.95–1.98 GB`, `0.50–0.53 s`）および `4_mokv_block_only`（VRAM 完全一定 `1.27 GB`＝16K 全文比 `8.35×` 省メモリ、`0.40–0.43 s`＝`3.82×` 高速、線形変換 `1.54 s → 10.29 s`）の双方が全域 `12/12 (100%)`** を達成。

### 2.2 異サイズ 2 モデル SpecPrefill + MoKV セーフティネット（16K 文書 / 64 ブロック、C++ `mokv-llama`, `max_tokens=64`）
生 JSON：[`benchmark_cross_gemma4_4b_x_26b.json`](../benchmarks/raw/benchmark_cross_gemma4_4b_x_26b.json) | [`benchmark_cross_qwen3_0.6b_x_30b.json`](../benchmarks/raw/benchmark_cross_qwen3_0.6b_x_30b.json)

- **`Gemma-4-E4B`（4B Draft, CLI スキャン `5.30 s`）× `Gemma-4-26B-A4B`（26B MoE Target, `UD-IQ4_NL`, `-ngl 22`）**:
  - `1_pruned_miss_baseline`: `0/3 (0%)`、`1,704.3` ptok、`9.3 tok/s`、`3.672 s`。
  - **`2_pruned_plus_mokv_net`**: **`3/3 (100%)`**、`1,704.3` ptok、マウント `28.83 ms`、**`2.866 s`**。
  - **`3_mokv_block_only_0_ctx`**: **`3/3 (100%)`**、**`22.3` ptok（`-98.7%`）**、マウント `49.15 ms`、**`14.7 tok/s`**、**`1.853 s`**（`1.98×` 高速）。
- **`Qwen3-0.6B`（0.6B Draft, CLI スキャン `3.11 s`）× `Qwen3-Swallow-30B-A3B`（30B MoE Target, `IQ4_XS`, `-ngl 24`）**:
  - `1_pruned_miss_baseline`: `0/3 (0%)`、`1,741.3` ptok、`9.1 tok/s`、`7.130 s`。
  - **`2_pruned_plus_mokv_net`**: **`3/3 (100%)`**、`1,741.3` ptok、マウント `16.21 ms`、`6.0 tok/s`、`10.319 s`（`</think>` 前の思考生成を含む）。
  - **`3_mokv_block_only_0_ctx`**: **`3/3 (100%)`**、**`23.3` ptok（`-98.7%`）**、マウント `12.44 ms`、**`22.4 tok/s`**（`2.46×`）、**`2.749 s`**（`2.59×` 高速）。

---

## 3. 適用範囲と限界

1. **最悪ケース剪定のシミュレーション**: `1_pruned_miss_baseline` / `2_specprefill_pruned_only` は学習済み SpecPrefill スコアラーの評価ではなく、重要ブロックが落とされた最悪ケースにおける MoKV 救済能力を切り出して検証している。
2. **合成 3 ニードル評価**: 本稿は VRAM スケーリングと剪定救済に焦点を当てており、公開データセット（Stanford SQuAD v1.1）や 100 万トークン想起の実証は本体リポジトリ [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv) で報告している。
3. **ブロック間アテンションとのトレードオフ**: ブロック独立エンコードはブロック間 Prefill アテンションと引き換えに $O(L)$ 計算量・$O(1)$ VRAM を得る手法である。全文を同時統合する抽象要約等では `2_pruned_plus_mokv_net` や階層要約との併用が有効である。
