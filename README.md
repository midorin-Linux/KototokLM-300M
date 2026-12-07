# KototokLM-300M

[build-nanogpt](https://github.com/karpathy/build-nanogpt) の GPT-2 (124M) を、
[kototok](https://github.com/sahenjp/kototok) トークナイザー (kototok_global_264k) と
日本語データ [FineWeb2-Edu Japanese](https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese)
でスクラッチ学習するためのコード。
パラメータ数に関して本体は124M構成、語彙埋め込みを含めると約292Mとなります。

重み: [midorin-Linux/KototokLM-300M-Base](https://huggingface.co/midorin-Linux/KototokLM-300M-Base)

| ファイル | 内容 |
|---|---|
| `src/kototokgpt/tokenizer.py` | kototok のラッパー (tokenizer.json を自動ダウンロード) |
| `src/kototokgpt/prepare_data.py` | データセットをトークン化して `.npy` シャードにする |
| `src/kototokgpt/model.py` | GPT-2 モデル定義 |
| `src/kototokgpt/jcommonsenseqa.py` | 学習中の評価に使う JCommonsenseQA |
| `src/kototokgpt/train.py` | 学習ループ |

## 使い方

```sh
uv sync
uv run python -m kototokgpt.prepare_data --max_train_tokens 2000000000   # データ作成 (省略すると約 10B トークン)
uv run python -m kototokgpt.train --max_steps 3815 --warmup_steps 300    # 2B トークン学習
uv run python -m kototokgpt.train --max_steps 3815 --warmup_steps 300 --resume   # 中断したら再開
uv run torchrun --standalone --nproc_per_node=8 -m kototokgpt.train --max_steps 3815 --warmup_steps 300   # 複数 GPU (DDP)
```

- `--batch_size` は 16GB の GPU で 4 が目安。小さくしても勾配累積で 1 step あたりのトークン数 (`--total_batch_size`) は変わらない
- ログは `log/log.txt`、再開用チェックポイントは `log/ckpt_latest.pt`、重みのスナップショットは `log/model_XXXXX.pt`
- 学習結果は [results/](results/README.md)

## 免責事項
コード自体はkarpathy/build-nanogptを使用、参考にし手打ちで作成されたものですが、コメントなどはAIを使用しております。
また実際にトレーニングに使われた完全なリポジトリではないです。ロカールでの学習・評価・生成・保存ができる最小限のコードとなっております。
