# yoroxi-mokv-prefill

[English README (README.md)](README.md) | [詳細ベンチマーク (JA)](benchmarks/RESULTS.ja.md) | [Detailed Benchmarks (EN)](benchmarks/RESULTS.md) | [技術論文 (JA)](paper/mokv_prefill_paper.ja.md) | [MoKV 本体リポジトリ](https://github.com/yoroxi-lab/yoroxi-mokv)

**16 GB のコンシューマ GPU でも長文でメモリ不足（OOM）にならず、しかも高速化のために省いた箇所の情報を取りこぼさないための仕組みです。**

---

## 何が嬉しいのか？どんな問題を解決するのか？

ローカル PC（16 GB GPU など）で長い文書（8,000〜32,000 トークン以上）を LLM に読ませようとすると、大きく 2 つの壁にぶつかります：

1. **壁①：文書が長くなると GPU メモリ不足（OOM）で落ちる・読み込みが極端に遅い**
   - 通常の LLM は文書全体をまとめて一度に読み込むため、文字数が増えるほど GPU メモリ使用量が急激に膨らみます。16 GB GPU では **2B クラスの小型モデル（`gemma-4-E2B-it`）でも 8K トークンでメモリ不足（OOM）**になり、**0.6B モデル（`Qwen3-0.6B`）でも 32K で落ちます**。
   - **MoKV Prefill の解決策**：文書を丸ごと読み込む代わりに、小さな `256` トークン単位のブロックに分けて記憶ファイル（`.mokv`）として保存します。質問時は必要なブロックだけを呼び出すため、文書がどれだけ長くなっても **GPU メモリ使用量が完全一定** になります（2B で `10.26 GB` 一定、0.6B で `1.27 GB` 一定、5K〜32K 全域で OOM ゼロ）。

2. **壁②：高速化のために「不要そうな箇所を省く手法（SpecPrefill）」は、重要な事実をうっかり省くと二度と答えられない（`0/3`）**
   - **SpecPrefill** のような高速化手法では、先に軽くて速い小型モデルが文書を流し読みし、「重要ではなさそうな中間部分」を省いてから、賢い大型モデル（26B〜30B など）に短縮版だけを読ませます。
   - しかし、**小型モデルが重要な数値や事実をうっかり省いてしまったり、あとから別の質問で省いた箇所を聞かれたりすると、大型モデルからは二度と参照できず完全に答えられなくなります（`0/3`）**。
   - **MoKV Prefill の解決策**：省いた中間部分を捨てずに `.mokv` としてディスクに残しておきます。大型モデルが回答するとき、必要なブロックだけを自動で呼び出して補完するため、**省きミスがあっても `0/3 → 3/3 (100%)` で正しく答えられるようになります**。

```
通常の全文読み込み:       [========== 16K〜32K 文書 ==========] ──► 16 GB GPU でメモリ不足（OOM）／激重
従来の SpecPrefill:       [先頭] ...省いた部分（永久に消失）... [末尾] ──► 速いが重要箇所を省くと 0/3 で失敗
MoKV セーフティネット:    [先頭] ...退避して .mokv に保存...    [末尾] ──► 大型 26B/30B が回答時に必要ブロックだけ
                                                                           呼び出して補完 -> 3/3 (100%) 正解！
MoKV ブロック方式 (O(L)): [256 tok .mokv 記憶群] + [短い質問だけ]      ──► GPU メモリ完全一定、文書プロンプト +0、
                                                                           最大 3.8× 高速応答
```

---

## 主な実測結果（単一 16 GB RTX 5060 Ti）

*詳細な計測表・事前変換コスト（Lazy vs Eager）・ドラフトモデル別のスキャン時間・評価上の注意点・生 JSON は [`benchmarks/RESULTS.ja.md`](benchmarks/RESULTS.ja.md) にまとめています。*

| 実験内容 | 使用モデル | 従来手法 | **MoKV Prefill 使用時** |
|---|---|---|---|
| **5K → 32K 長文読み込み**（Python `yoroxi-mokv`） | `google/gemma-4-E2B-it`（2B） | 8K / 16K / 32K で **OOM** | **`12/12 (100%)`**、VRAM **`10.26 GB` 完全一定**、5K 時点で **`3.42×` 高速** |
| **5K → 32K 長文読み込み**（Python `yoroxi-mokv`） | `Qwen/Qwen3-0.6B`（0.6B） | 32K で **OOM**（16K で `10.61 GB`） | **`12/12 (100%)`**、VRAM **`1.27 GB` 完全一定**（16K 比 **`8.35×` 省メモリ**）、**`3.82×` 高速** |
| **小型＋大型 2 モデル救済**（16K 文書, C++ `mokv-llama`） | `Gemma-4-E4B`（4B）× **`Gemma-4-26B-A4B`**（26B MoE） | 中間を省くと **`0/3`**（`3.67 s`） | セーフティネットで **`3/3 (100%)`**（`2.87 s`）；ブロック方式なら **`3/3 (100%)`**・**`1.85 s`**（`14.7 tok/s`, プロンプト `-98.7%`） |
| **小型＋大型 2 モデル救済**（16K 文書, C++ `mokv-llama`） | `Qwen3-0.6B`（0.6B）× **`Qwen3-Swallow-30B-A3B`**（30B MoE） | 中間を省くと **`0/3`**（`7.13 s`） | セーフティネットで **`3/3 (100%)`**；ブロック方式なら **`3/3 (100%)`**・**`2.75 s`**（`22.4 tok/s`, **`2.59×` 高速**, プロンプト `-98.7%`） |

---

## クイックスタート

```bash
# 1) 長文 O(L) Block Prefill（5K / 8K / 16K / 32K）
python scripts/benchmark_block_prefill.py --model google/gemma-4-E2B-it --lengths 5000,8000,16000,32000
python scripts/benchmark_block_prefill.py --model Qwen/Qwen3-0.6B --no-think --lengths 5000,8000,16000,32000

# 2) 小型＋大型 2 モデル SpecPrefill + MoKV セーフティネット（yoroxi-mokv-llama-example の mokv-llama を使用）
python scripts/benchmark_cross_size_specprefill.py \
  --mokv-llama /path/to/mokv-llama \
  --draft-gguf /path/to/small_draft.gguf \
  --target-gguf /path/to/large_target.gguf \
  --target-ngl 22 --blocks 64 --max-tokens 64
```

---

## 詳細ドキュメント・関連リポジトリ

- **詳細ベンチマーク・評価手法・コスト分析・注意点**: [`benchmarks/RESULTS.ja.md`](benchmarks/RESULTS.ja.md) | [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)
- **技術論文**: [`paper/mokv_prefill_paper.ja.md`](paper/mokv_prefill_paper.ja.md) | [`paper/mokv_prefill_paper.md`](paper/mokv_prefill_paper.md)
- **関連リポジトリ**: [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv)（MoKV 本体 Python ライブラリ） | [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example)（パッチ不要の C++ `llama.cpp` 統合実装）

## ライセンス

MIT License（[`LICENSE`](LICENSE) を参照）。
