# KototokGPT 学習結果 (2B トークン)

GPT-2 (124M) の構成を、kototok トークナイザー (kototok_global_264k) と日本語データ
(FineWeb2-Edu Japanese) で 2B トークン学習した結果。

- 重み: `midorin-Linux/kototokgpt-checkpoints` (非公開) の `model.safetensors` と `config.json`
- 学習ログ: [train_log.txt](train_log.txt) (`step train/val/jcqa 値`)
- 最終評価: [eval_final.json](eval_final.json)

## 学習設定

| 項目 | 値 |
|---|---|
| モデル | 12 層, 12 ヘッド, 768 次元, 文脈長 1024 |
| パラメータ数 | 291.6M (うち埋め込み 205.8M、埋め込みと出力層は重み共有) |
| 語彙 | 267,818 (計算効率のため 267,904 に切り上げ) |
| データ | hotchpotch/fineweb-2-edu-japanese sample_10BT の先頭 2B トークン |
| バッチ | 524,288 トークン/step (勾配累積) |
| ステップ数 | 3,815 (2.0B トークン, 1 epoch 未満) |
| 学習率 | 最大 6e-4, warmup 300 step, cosine で 6e-5 まで |
| ハードウェア | Colab A100 40GB (B=8, 約 8.85 秒/step, 約 59K tok/s) |

step 3750 以降の 65 step は、HF Hub の容量不足で Colab 上の最終結果を保存できなかったため、
step 3750 のチェックポイントからローカルの RTX 5060 Ti (B=2, 勾配累積で同じバッチサイズ) で学習した。

## 学習曲線

学習中の val loss は検証データの先頭 20 バッチ分だけで測っているので、最終評価 (検証データ全体) より高めに出る。
また B によって測る範囲が変わる (B=8 で約 16 万トークン)。step 3814 の値はローカル (B=2, 約 4 万トークン) で測ったもの。

| step | val loss (先頭のみ) | JCommonsenseQA acc_norm |
|---|---|---|
| 0 | 12.660 | 0.205 |
| 500 | 5.443 | 0.315 |
| 1000 | 4.436 | 0.410 |
| 1500 | 4.158 | 0.413 |
| 2000 | 4.008 | 0.448 |
| 2500 | 3.914 | 0.451 |
| 3000 | 3.850 | 0.461 |
| 3500 | 3.812 | 0.467 |
| 3814 | 3.889 (B=2) | 0.465 |

## 最終評価 (step 3814)

| 指標 | 値 |
|---|---|
| val loss (検証データ全体 6.17M トークン) | **3.606** nats/token |
| 1 文字あたり | 1.677 nats/char = 2.419 bits/char (2.151 文字/トークン) |
| JCommonsenseQA acc_norm | **0.464** (519/1119) |
| JCommonsenseQA acc_sum | **0.506** (566/1119) |

最後の train loss (約 3.59) と検証データ全体の val loss (3.61) はほぼ同じで、過学習は見られない。

## 他モデルとの比較 (JCommonsenseQA, 同じ評価方法)

学習中の評価と同じ補完スタイル
(`<BOS>質問：{q}\n答え：{choice}` の選択肢部分の損失で選ぶ、validation 1,119 問, ランダムは 0.20) で測った。
選択肢の番号を答えさせる llm-jp-eval などとは形式が違うので、公開されているスコアとは比べられない。

| モデル | パラメータ数 | acc_norm (平均損失) | acc_sum (合計損失) |
|---|---|---|---|
| sbintuitions/sarashina2.2-0.5b | 793M | 0.735 | 0.721 |
| sbintuitions/sarashina2.2-1b | 1,408M | 0.730 | 0.731 |
| rinna/japanese-gpt2-medium | 336M | 0.594 | 0.610 |
| rinna/japanese-gpt-1b | 1,303M | 0.536 | 0.608 |
| rinna/japanese-gpt2-small | 110M | 0.535 | 0.561 |
| llm-jp/llm-jp-3-1.8b | 1,868M | 0.531 | 0.712 |
| llm-jp/llm-jp-3-980m | 990M | 0.515 | 0.677 |
| **KototokGPT (このモデル)** | 292M (埋め込みを除くと 85M) | **0.464** | **0.506** |
| llm-jp/llm-jp-3-440m | 447M | 0.446 | 0.614 |
| rinna/japanese-gpt2-xsmall | 37M | 0.437 | 0.453 |
| Qwen/Qwen2.5-0.5B | 494M | 0.430 | 0.469 |
| llm-jp/llm-jp-3-150m | 152M | 0.383 | 0.516 |

学習トークン数が 2B と他のモデルより桁違いに少ないことを考えると妥当な位置。
llm-jp-3 は平均損失と合計損失で大きく差が出るなど、採点方法によって順位が変わる点に注意。

## 生成例 (top-k 50)

文法的にはおおむね自然だが、事実関係は不正確で、同じ表現の繰り返しも多い。

> 日本の首都は、日本の主要都市である成田からわずか一路線で上るのみ。成田空港から成田駅まで徒歩10分のところに位置する「成田空港」の発着駅と、…

> 人工知能とは、人間が認識できないデータで、人工知能（AI）と人間がやり取りを行う仕組みのことを指します。人工知能は簡単にいうと、…

> 富士山は日本の代表的な景勝地。日本の山で最も美しい富士山が見られるのはご存知の通り。…

## 再現

```sh
uv run python -m kototokgpt.prepare_data --max_train_tokens 2000000000   # データ作成
uv run python -m kototokgpt.train --max_steps 3815 --warmup_steps 300    # 学習
```
