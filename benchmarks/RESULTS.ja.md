# 詳細ベンチマーク結果・評価手法（`yoroxi-mokv-prefill`）

[English (RESULTS.md)](RESULTS.md) | [README (JA)](../README.ja.md) | [技術論文 (JA)](../paper/mokv_prefill_paper.ja.md)

以下のすべての計測は、**単一アイドル状態のコンシューマ GPU（NVIDIA RTX 5060 Ti 16 GB VRAM）**上で実施しました。各数値は [`benchmarks/raw/`](raw/) 内の生 JSON 出力に直接対応しています。

---

## 1. マルチモデル $O(L)$ Block Prefill（5K / 8K / 16K / 32K トークン）

- **エンジン**: Python `yoroxi-mokv`（`scripts/benchmark_block_prefill.py`）、`int4` `.mokv` ブロック（`256` トークン/ブロック）。
- **タスク**: 5K〜32K トークン文書の中間ブロックに配置した 3 つの固有事実（ニードル）の想起。
- **比較条件**:
  - `1_full_prefill`: 通常の全文 Prefill（ベースライン）。
  - `2_specprefill_pruned_only`: 先頭＋末尾の枠組み（約 `990〜1,032` トークン）のみ残し、中間ブロックを破棄。**ドラフトモデルが重要箇所を誤って間引いてしまった最悪ケース（剪定ミス）を再現**します。
  - `3_specprefill_plus_mokv`: 同じ短縮プロンプトを使いつつ、退避した中間ブロックを `.mokv` に保存し、回答生成（Decode）時に必要ブロックだけを動的マウント。
  - `4_mokv_block_only`: 純粋な $O(L)$ ブロック Prefill。短い質問（約 `21〜25` トークン）のみを Prefill し、文書トークン **`+0`** で必要ブロックを動的マウント。
- **生 JSON**: [`benchmark_block_prefill_gemma4e2b.json`](raw/benchmark_block_prefill_gemma4e2b.json) | [`benchmark_block_prefill_qwen3_0.6b.json`](raw/benchmark_block_prefill_qwen3_0.6b.json)

### 1.1 `google/gemma-4-E2B-it`（2B Hybrid Sliding-Window）

| 目標長（実測 / ブロック数） | `1_full_prefill` | `2_specprefill_pruned_only` | `3_specprefill_plus_mokv` | **`4_mokv_block_only` ($O(L)$)** | 線形ブロック変換時間 (`4_mokv_block_only`) |
|---|---:|---:|---:|---:|---:|
| **5K** (`4,585` tok / 19 blk) | `3/3` (`1.671s`, `14.60 GB`) | `0/3` (`0.654s`, `11.04 GB`) | `1/3`\* (`0.766s`, `11.06 GB`) | **`3/3`** (`0.489s` **`3.42×`**, **`10.26 GB`**) | `1.00 s` (`52.6 ms/blk`) |
| **8K** (`7,381` tok / 31 blk) | **OOM** (`>16 GB`) | `0/3` (`0.652s`, `11.04 GB`) | `2/3`\* (`0.754s`, `11.06 GB`) | **`3/3`** (`0.448s`, **`10.26 GB`**) | `1.63 s` (`52.6 ms/blk`) |
| **16K** (`14,604` tok / 62 blk) | **OOM** (`>16 GB`) | `0/3` (`0.655s`, `11.04 GB`) | `2/3`\* (`0.763s`, `11.06 GB`) | **`3/3`** (`0.451s`, **`10.26 GB`**) | `3.31 s` (`53.4 ms/blk`) |
| **32K** (`29,808` tok / 125 blk) | **OOM** (`>16 GB`) | `0/3` (`0.667s`, `11.06 GB`) | `1/3`\* (`0.773s`, `11.08 GB`) | **`3/3`** (`0.453s`, **`10.26 GB`**) | `7.17 s` (`57.4 ms/blk`) |

*\*`gemma-4-E2B-it` の `3_specprefill_plus_mokv` に関する注記：この合成ベンチマークでは、残した先頭・末尾の定型ログと中間ブロックの語彙重複が高いため、MoKV の Residual-Novelty Gate が一部ブロックのマウントを抑制しました。異種ドメイン文書（下記セクション 2）では `2_pruned_plus_mokv_net` も **`3/3 (100%)`** を達成しています。*

### 1.2 `Qwen/Qwen3-0.6B`（0.6B Dense, `--no-think`）

| 目標長（実測 / ブロック数） | `1_full_prefill` | `2_specprefill_pruned_only` | `3_specprefill_plus_mokv` | **`4_mokv_block_only` ($O(L)$)** | 線形ブロック変換時間 (`4_mokv_block_only`) |
|---|---:|---:|---:|---:|---:|
| **5K** (`4,569` tok / 19 blk) | `3/3` (`1.474s`, `4.09 GB`) | `0/3` (`0.428s`, `1.75 GB`) | **`3/3`** (`0.508s`, `1.95 GB`) | **`3/3`** (`0.412s` **`3.58×`**, **`1.27 GB`**) | `1.54 s` (`81.1 ms/blk`) |
| **8K** (`7,353` tok / 31 blk) | `3/3` (`0.844s`, `5.95 GB`) | `0/3` (`0.445s`, `1.75 GB`) | **`3/3`** (`0.504s`, `1.95 GB`) | **`3/3`** (`0.403s` **`2.09×`**, **`1.27 GB`**) | `2.46 s` (`79.4 ms/blk`) |
| **16K** (`14,545` tok / 62 blk) | `3/3` (`1.624s`, `10.61 GB`) | `0/3` (`0.444s`, `1.75 GB`) | **`3/3`** (`0.510s`, `1.95 GB`) | **`3/3`** (`0.425s` **`3.82×`**, **`1.27 GB`** — **VRAM `8.35×` 削減**) | `4.87 s` (`78.5 ms/blk`) |
| **32K** (`29,686` tok / 125 blk) | **OOM** (`>16 GB`) | `0/3` (`0.460s`, `1.78 GB`) | **`3/3`** (`0.529s`, `1.98 GB`) | **`3/3`** (`0.434s`, **`1.27 GB`**) | `10.29 s` (`82.3 ms/blk`) |

**ポイント**: ブロック変換時間は文書長に対して厳密な線形（$O(L)$：2B で約 `53〜57 ms/blk`、0.6B で約 `79〜82 ms/blk`）に収まり、ピーク VRAM は 32K まで完全一定（$O(1)$：2B で `10.26 GB`、0.6B で `1.27 GB`）で OOM ゼロです。

---

## 2. 異サイズ 2 モデル SpecPrefill + MoKV セーフティネット（16K 文書 / 64 ブロック）

- **エンジン**: ネイティブ C++20 `mokv-llama`（[`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example)）を `scripts/benchmark_cross_size_specprefill.py`（`--blocks 64 --max-tokens 64`）から実行。
- **異サイズ 2 モデル構成の仕組み**: 小型ドラフトモデルが 64 ブロック（約 16K トークン）を高速スキャンし、大型 26B〜30B MoE ターゲットモデルが同じ 16 GB GPU 上で部分オフロード（26B: `-ngl 22`、30B: `-ngl 24`）にて回答生成します。異なるモデル間では KV キャッシュに互換性がないため、ターゲットモデルは必ず**自身の `.mokv` ブロック KV** をマウントします。
- **評価設計の注記**: `1_pruned_miss_baseline` は、学習済み SpecPrefill スコアラーの精度評価ではなく、**「ドラフト剪定が重要ブロックを誤って落としてしまった最悪ケース」**（先頭＋末尾の 4 ブロック＝約 `1,704〜1,741` トークンを残し、3 ニードルが退避された中間 60 ブロック側にある状態）を明示的に再現し、MoKV セーフティネットによる救済能力を切り出して検証しています。
- **生 JSON**: [`benchmark_cross_gemma4_4b_x_26b.json`](raw/benchmark_cross_gemma4_4b_x_26b.json) | [`benchmark_cross_qwen3_0.6b_x_30b.json`](raw/benchmark_cross_qwen3_0.6b_x_30b.json)

### 2.1 大型ターゲットモデル計測結果（`max_tokens=64`）

| 異サイズ組み合わせ（小型 Draft × 大型 Target） | 条件 | ニードル想起 | 平均 Prompt tok | 平均マウント | 平均 Decode | 平均応答時間 |
|---|---|---:|---:|---:|---:|---:|
| **`Gemma-4-E4B-it-Q4_K_M`**（4B Draft）× **`Gemma-4-26B-A4B-it-UD-IQ4_NL`**（26B MoE, `-ngl 22`） | `1_pruned_miss_baseline` | `0/3` (0%) | `1,704.3` | `0.00 ms` | `9.3 tok/s` | `3.672 s` |
| | **`2_pruned_plus_mokv_net`** | **`3/3` (100%)** | `1,704.3` | `28.83 ms` | `3.4 tok/s` | **`2.866 s`** |
| | **`3_mokv_block_only_0_ctx`** | **`3/3` (100%)** | **`22.3` (`-98.7%`)** | `49.15 ms` | **`14.7 tok/s`** | **`1.853 s`**（`1.98×`） |
| **`Qwen3-0.6B-Q5_K_M`**（0.6B Draft）× **`Qwen3-Swallow-30B-A3B-IQ4_XS`**（30B MoE, `-ngl 24`） | `1_pruned_miss_baseline` | `0/3` (0%) | `1,741.3` | `0.00 ms` | `9.1 tok/s` | `7.130 s` |
| | **`2_pruned_plus_mokv_net`** | **`3/3` (100%)** | `1,741.3` | `16.21 ms` | `6.0 tok/s` | `10.319 s`\* |
| | **`3_mokv_block_only_0_ctx`** | **`3/3` (100%)** | **`23.3` (`-98.7%`)** | `12.44 ms` | **`22.4 tok/s`**（`2.46×`） | **`2.749 s`**（`2.59×`） |

*\*`Qwen3-Swallow-30B-A3B` に関する注記：このモデルは `</think>` の前に短い思考トレースを出力するため、回答の途中切れを防ぐ目的で `max_tokens=64` を使用しています。`2_pruned_plus_mokv_net` では 1,741 トークンの Prefill＋思考生成により `10.319 s` かかりますが、`3_mokv_block_only_0_ctx` では文書プロンプトを `-98.7%` 削減することで **`2.749 s`・`22.4 tok/s`・`3/3 (100%)`** を達成しています。*

### 2.2 ドラフトスキャン時間の比較（独立計測）

| ドラフトモデル | 実行環境 | 計測対象 | 実測スキャン／変換時間 | 参照 JSON |
|---|---|---|---:|---|
| **`Qwen3-0.6B-Q5_K_M`**（0.6B） | C++ `mokv-llama` | 64 ブロック（モデルロード込み CLI 全体） | **`3.11 s`** | [`benchmark_cross_qwen3_0.6b_x_30b.json`](raw/benchmark_cross_qwen3_0.6b_x_30b.json) |
| **`Gemma-4-E4B-it-Q4_K_M`**（4B） | C++ `mokv-llama` | 64 ブロック（モデルロード込み CLI 全体） | **`5.30 s`** | [`benchmark_cross_gemma4_4b_x_26b.json`](raw/benchmark_cross_gemma4_4b_x_26b.json) |
| **`google/gemma-4-E2B-it`**（2B） | Python `yoroxi-mokv` | 62 ブロック / 16K（常駐モデルでの変換のみ） | **`3.31 s`** | [`benchmark_block_prefill_gemma4e2b.json`](raw/benchmark_block_prefill_gemma4e2b.json) |

MoKV セーフティネットがドラフトの取りこぼしを `3/3 (100%)` で拾い上げられるため、0.6B / 2B / 4B のうち最も速い小型ドラフトを選んでも大型モデルの最終正答率を落としません。

---

## 3. 事前変換コスト：遅延オンデマンド（Lazy）vs 一括事前変換（Eager）

実運用で重要になるのが「大型モデル側で `.mokv` ブロックを作るコストはどれくらいか？」という点です。

`scripts/benchmark_cross_size_specprefill.py` では 2 つのモードを実測しています（単発 CLI 起動のため、**ディスクからの GGUF モデル初回読み込み時間：約 30〜60 秒**が両方に含まれます）：

| 大型ターゲットモデル | コールド CLI：Lazy（選択 1 ブロックのみ変換＋1 問＋モデル読込） | コールド CLI：Eager（全 60 ブロック変換＋9 問＋モデル読込） | 常駐サーバー時の見通し |
|---|---:|---:|---|
| **`Gemma-4-26B-A4B`**（`-ngl 22`） | `63.45 s` (`lazy_1blk_total_s`) | `67.09 s` (`target_eager_60blk_total_s`) | モデル読込（約 `60 s`）が支配的。常駐サーバー上では全 60 ブロック変換の純増は数秒程度 |
| **`Qwen3-Swallow-30B-A3B`**（`-ngl 24`） | `36.81 s` (`lazy_1blk_total_s`) | `129.97 s` (`target_eager_60blk_total_s`) | 1 回きりの質問なら **Lazy（必要 1 ブロックだけ変換）** が圧倒的に軽量。マルチターン・反復質問では Eager が償却される |

**使い分けの目安**:
- **1 回限りの単発質問**: **Lazy オンデマンド**（先にテキスト側で関連ブロックを特定し、選ばれた 1 ブロック（256 tok）だけを大型モデルで `.mokv` 化）。
- **マルチターン会話・常設ドキュメント・コーディングエージェント**: **Eager バックグラウンド記憶化**（一度 $O(L)$ で `.mokv` 化すれば、以降は `12〜49 ms` のマウント＋文書プロンプト `+0` で何度でも再利用可能）。

---

## 4. 既存の SpecPrefill との比較

| 比較軸 | 既存の SpecPrefill（剪定のみ） | **MoKV Prefill（SpecPrefill + MoKV セーフティネット / $O(L)$ Block Prefill）** |
|---|---|---|
| **ドラフトが重要箇所を落とした場合** | **回復不能（`0/3`）** — 削ったトークンは二度と参照できない | **自動救済（`0/3 → 3/3 = 100%`）** — 回答時に退避ブロックの KV を動的ロード |
| **マルチターンでの追質問** | 削った箇所について聞かれたら全文を再 Prefill する必要がある | 退避ブロックがディスクに残るため、文書プロンプト **`+0`** で即答可能 |
| **異サイズ 2 モデル構成** | 小型が剪定 → 大型が短縮 Prefill | 小型が剪定 → 大型が短縮 Prefill ＋ **大型自身の `.mokv` KV で補完** |
| **5K〜32K での VRAM 増加** | 小型の全文スキャン＋大型の残存コンテキスト分で増加 | **ピーク VRAM 完全一定 $O(1)$**（0.6B `1.27 GB`、2B `10.26 GB`、26B/30B MoE でも OOM ゼロ） |
| **Prefix Cache 互換性** | 質問ごとに剪定マスクが変わり Prefix Cache が壊れる | **Prefix Cache 100% 維持**（プロンプト不変＋回答時の動的マウント） |

---

## 5. 適用範囲と限界（正直な注意点）

1. **合成 3 ニードル評価**: 本リポジトリの 5K〜32K および異サイズ評価は、剪定ミス時の救済と VRAM スケーリングを明確に分離するための 3 ニードル課題です。公開データセット（Stanford SQuAD v1.1 の 200 問・500 問）や 100 万トークン想起の実証は本体リポジトリ [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv) を参照してください。
2. **最悪ケース剪定のシミュレーション**: `1_pruned_miss_baseline` / `2_specprefill_pruned_only` は、学習済みスコアラーの精度比較ではなく、重要ブロックが落とされた最悪ケースからの救済能力を検証しています。
3. **ブロック独立エンコードの性質**: 256 トークン単位の独立エンコードは、ブロック間の事前アテンションと引き換えに $O(L)$ 計算量・$O(1)$ VRAM を得ます。文書全体を一望する抽象要約などには、`2_pruned_plus_mokv_net` や階層要約との併用が有効です。

---

## 6. 再現コマンド

```bash
# 1) マルチモデル O(L) Block Prefill（5K / 8K / 16K / 32K、Python yoroxi-mokv）
python scripts/benchmark_block_prefill.py \
  --model google/gemma-4-E2B-it \
  --lengths 5000,8000,16000,32000 \
  --output benchmarks/raw/benchmark_block_prefill_gemma4e2b.json

python scripts/benchmark_block_prefill.py \
  --model Qwen/Qwen3-0.6B --no-think \
  --lengths 5000,8000,16000,32000 \
  --output benchmarks/raw/benchmark_block_prefill_qwen3_0.6b.json

# 2) 異サイズ 2 モデル SpecPrefill + MoKV セーフティネット（C++ mokv-llama）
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
