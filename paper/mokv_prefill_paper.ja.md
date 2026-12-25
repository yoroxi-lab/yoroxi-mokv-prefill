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

## 2. 実測結果（`google/gemma-4-E2B-it`, 単一 16 GB RTX 5060 Ti）

生 JSON：[`benchmarks/raw/benchmark_block_prefill_gemma4e2b.json`](../benchmarks/raw/benchmark_block_prefill_gemma4e2b.json)

- **5K トークン（`4,585` tok / 19 ブロック）**: `1_full_prefill` `3/3 (100%)`, `1.671 s`, `14.60 GB` VRAM に対し、**`4_mokv_block_only`** は **`3/3 (100%)`**・`21.3` tok（`-99.5%`）・**`0.489 s`（`3.42×` 高速）**・**`10.26 GB` VRAM**。
- **8K / 16K / 32K スケーリング（`7,381` / `14,604` / `29,808` tok）**:
  - `1_full_prefill`: 8K / 16K / 32K すべてで **OOM**。
  - `2_specprefill_pruned_only`: 全長で `0/3`（VRAM `11.04–11.06 GB`）。
  - `3_specprefill_plus_mokv`: `1/3`〜`2/3`（VRAM `11.06–11.08 GB`, `0.75–0.77 s`/問）— 合成ログの共通語彙により Residual-Novelty Gate（`novelty_tau=0.35`）が一部ブロックを抑制。
  - **`4_mokv_block_only`**: **全長 `3/3 (100%)`（計 `12/12`）** を **完全一定 `10.26 GB` VRAM**・**一定 `0.448–0.453 s`/問** で達成。

---

## 3. 適用範囲と限界

ブロック独立エンコードはブロック間 Prefill アテンションと引き換えに $O(L)$ 計算量・$O(1)$ VRAM を得る手法です。長文 QA・コード検索・ニードル想起・SpecPrefill 救済で極めて有効である一方、文書全体の抽象的な大域要約など全ブロックの同時統合が必須なタスクでは、`specprefill_plus_mokv` や階層要約との併用が有効です。
