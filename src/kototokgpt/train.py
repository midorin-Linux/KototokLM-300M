"""
KototokGPT: build-nanogpt (karpathy) の GPT-2 (124M) を、kototok トークナイザーと
日本語データセット (FineWeb2-Edu Japanese) で学習するように改造したもの。

- tokenizer: kototok_global_264k (https://github.com/sahenjp/kototok)、語彙 267,818
- 学習データ: hotchpotch/fineweb-2-edu-japanese (kototokgpt.prepare_data で作成)
- 評価: 検証損失 + JCommonsenseQA (HellaSwag の代わり)

usage:
  uv run python -m kototokgpt.prepare_data            # まずデータを作る
  uv run python -m kototokgpt.train                   # 学習
  uv run python -m kototokgpt.train --resume          # log_dir/ckpt_latest.pt から再開
  uv run torchrun --standalone --nproc_per_node=8 -m kototokgpt.train   # DDP (例: 8 GPU)
"""
import os
# 語彙が大きく logits (B, T, vocab) の確保・解放が 8GiB 単位で起きるので、そのままだと
# GPU メモリが断片化して OOM になりやすい。torch を import する前に設定する
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import argparse
import math
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed import destroy_process_group, init_process_group
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from kototokgpt.jcommonsenseqa import iterate_examples, render_example
from kototokgpt.model import GPT, GPTConfig
from kototokgpt.tokenizer import get_tokenizer


def load_tokens(filename):
    # kototok の語彙は uint16 に収まらないので、シャードは uint32 で保存されている
    return torch.from_numpy(np.load(filename).astype(np.int64))


class DataLoaderLite:
    def __init__(self, B, T, process_rank, num_processes, split, data_root):
        self.B = B
        self.T = T
        self.process_rank = process_rank
        self.num_processes = num_processes
        assert split in {'train', 'val'}
        shards = sorted(s for s in os.listdir(data_root) if f"_{split}_" in s and s.endswith(".npy"))
        self.shards = [os.path.join(data_root, s) for s in shards]
        assert len(self.shards) > 0, f"no shards found for split {split}"
        if process_rank == 0:
            print(f"found {len(self.shards)} shards for split {split}")
        self.reset()

    def reset(self):
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = self.B * self.T * self.process_rank

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position+B*T+1]
        x = (buf[:-1]).view(B, T) # inputs
        y = (buf[1:]).view(B, T) # targets
        self.current_position += B * T * self.num_processes
        # if loading the next batch would be out of bounds, advance to next shard
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_tokens(self.shards[self.current_shard])
            self.current_position = B * T * self.process_rank
        return x, y

    # --- 学習の再開用 ---
    # 各 rank の位置は B*T*process_rank ずつずれているので、rank 0 から見た位置で保存する
    def state_dict(self):
        return {
            'current_shard': self.current_shard,
            'current_position': self.current_position - self.B * self.T * self.process_rank,
        }

    def load_state_dict(self, state):
        self.current_shard = state['current_shard'] % len(self.shards)
        self.tokens = load_tokens(self.shards[self.current_shard])
        base_position = state['current_position']
        # B, T や GPU 数を変えて再開した場合に、次のバッチがシャードの終端をはみ出すなら次のシャードへ進む
        if base_position + (self.B * self.T * self.num_processes + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_tokens(self.shards[self.current_shard])
            base_position = 0
        self.current_position = base_position + self.B * self.T * self.process_rank


def get_most_likely_row(tokens, mask, logits):
    """JCommonsenseQA 用: 選択肢部分の平均損失が最小の行 (選択肢) の index を返す"""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_tokens = tokens[..., 1:].contiguous()
    shift_losses = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_tokens.view(-1), reduction='none')
    shift_losses = shift_losses.view(tokens.size(0), -1)
    shift_mask = mask[..., 1:].contiguous() # we must shift mask, so we start at the last prompt token
    avg_loss = (shift_losses * shift_mask).sum(dim=1) / shift_mask.sum(dim=1)
    return avg_loss.argmin().item()


parser = argparse.ArgumentParser(description="train a GPT-2 (124M) style model with the kototok tokenizer on Japanese data")
parser.add_argument("--data_dir", default="fineweb2_edu_ja", help="kototokgpt.prepare_data が作ったシャードのディレクトリ")
parser.add_argument("--log_dir", default="log", help="ログとチェックポイントの出力先")
parser.add_argument("--total_batch_size", type=int, default=524288, help="1 step あたりのトークン数 (2**19, ~0.5M)")
# kototok は語彙が GPT-2 の約 5.3 倍あり、logits (B, T, vocab) が大きいので micro batch を小さくしている。
# 16GB の GPU で B=4 が収まる。VRAM が大きければ増やすと速くなる (勾配累積の回数が減るだけで学習結果は同等)
parser.add_argument("--batch_size", type=int, default=4, help="micro batch size (B)")
parser.add_argument("--seq_len", type=int, default=1024, help="sequence length (T)")
parser.add_argument("--max_lr", type=float, default=6e-4)
parser.add_argument("--warmup_steps", type=int, default=715)
parser.add_argument("--max_steps", type=int, default=19073, help="19,073 steps は 0.5M batch で 10B トークン (約 1 epoch)")
parser.add_argument("--eval_interval", type=int, default=250, help="検証損失・JCommonsenseQA・生成を行う間隔")
parser.add_argument("--val_loss_steps", type=int, default=20)
parser.add_argument("--checkpoint_interval", type=int, default=250,
                    help="再開用チェックポイント (log_dir/ckpt_latest.pt、optimizer の状態込み) を上書き保存する間隔")
parser.add_argument("--snapshot_interval", type=int, default=5000,
                    help="モデルの重みだけのスナップショット (log_dir/model_XXXXX.pt) を残す間隔")
parser.add_argument("--resume", action="store_true", help="log_dir/ckpt_latest.pt から学習を再開する (無ければ最初から始める)")
parser.add_argument("--prompt", default="日本の首都は", help="途中経過の生成に使うプロンプト")
args = parser.parse_args()

# set up DDP (distributed data parallel).
# torchrun command sets the env variables RANK, LOCAL_RANK, and WORLD_SIZE
ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
if ddp:
    # use of DDP atm demands CUDA, we set the device appropriately according to rank
    assert torch.cuda.is_available(), "for now i think we need CUDA for DDP"
    init_process_group(backend='nccl')
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
else:
    # vanilla, non-DDP run
    ddp_rank = 0
    ddp_local_rank = 0
    ddp_world_size = 1
    master_process = True
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    print(f"using device: {device}")
device_type = "cuda" if device.startswith("cuda") else "cpu"

torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.cuda.manual_seed(1337)

enc = get_tokenizer()
# 語彙数 (267,818) を 128 の倍数に切り上げて GPU に優しい形にする (build-nanogpt で 50257 -> 50304 にしたのと同じ)
vocab_size = ((enc.n_vocab + 127) // 128) * 128

B, T = args.batch_size, args.seq_len
assert args.total_batch_size % (B * T * ddp_world_size) == 0, "make sure total_batch_size is divisible by B * T * ddp_world_size"
grad_accum_steps = args.total_batch_size // (B * T * ddp_world_size)
if master_process:
    print(f"total desired batch size: {args.total_batch_size}")
    print(f"=> calculated gradient accumulation steps: {grad_accum_steps}")

train_loader = DataLoaderLite(B=B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split="train", data_root=args.data_dir)
val_loader = DataLoaderLite(B=B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split="val", data_root=args.data_dir)

torch.set_float32_matmul_precision('high')

model = GPT(GPTConfig(block_size=T, vocab_size=vocab_size))
model.to(device)
if master_process:
    print(f"vocab size: {enc.n_vocab} (padded to {vocab_size}), eot id: {enc.eot}")
    print(f"number of parameters: {sum(p.numel() for p in model.parameters()):,}")
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])
raw_model = model.module if ddp else model # always contains the "raw" unwrapped model

max_lr = args.max_lr
min_lr = max_lr * 0.1
warmup_steps = args.warmup_steps
max_steps = args.max_steps
def get_lr(it):
    # 1) linear warmup for warmup_iters steps
    if it < warmup_steps:
        return max_lr * (it+1) / warmup_steps
    # 2) if it > lr_decay_iters, return min learning rate
    if it > max_steps:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff starts at 1 and goes to 0
    return min_lr + coeff * (max_lr - min_lr)

optimizer = raw_model.configure_optimizers(weight_decay=0.1, learning_rate=max_lr, device_type=device_type, verbose=master_process)

log_dir = args.log_dir
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "log.txt")
ckpt_path = os.path.join(log_dir, "ckpt_latest.pt")
tokenizer_info = {'name': 'kototok_global_264k', 'eot': enc.eot, 'n_vocab': enc.n_vocab}

# チェックポイントと照合する設定 (違っていたら警告する)
RESUME_CHECK_KEYS = ["total_batch_size", "seq_len", "max_lr", "warmup_steps", "max_steps", "data_dir"]

def save_checkpoint(next_step):
    """学習を再開するのに必要なものを保存する。書き込み中に落ちても壊れないよう一時ファイル経由で置き換える"""
    checkpoint = {
        'model': raw_model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'config': asdict(raw_model.config),
        'tokenizer': tokenizer_info,
        'step': next_step, # 次に実行する step
        'train_loader': train_loader.state_dict(),
        'args': vars(args),
    }
    tmp_path = ckpt_path + ".tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, ckpt_path)

start_step = 0
if args.resume and os.path.exists(ckpt_path):
    # GPU のメモリを一時的に圧迫しないよう CPU に読み込んでからモデル・optimizer にコピーする
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert checkpoint['config'] == asdict(raw_model.config), \
        f"model config mismatch: checkpoint {checkpoint['config']} vs current {asdict(raw_model.config)}"
    raw_model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    train_loader.load_state_dict(checkpoint['train_loader'])
    start_step = checkpoint['step']
    if master_process:
        for k in RESUME_CHECK_KEYS:
            old, new = checkpoint['args'].get(k), getattr(args, k)
            if old != new:
                print(f"warning: --{k} changed since the checkpoint ({old} -> {new})")
        print(f"resumed from {ckpt_path} at step {start_step}")
    del checkpoint
elif os.path.exists(ckpt_path):
    # 学習を誤って上書きしないように止める
    raise SystemExit(f"{ckpt_path} already exists. pass --resume to continue training, or use another --log_dir")
elif args.resume and master_process:
    print(f"no checkpoint found at {ckpt_path}, starting from scratch")

if master_process:
    if start_step > 0 and os.path.exists(log_file):
        # チェックポイント以降のログはやり直すので消し、それ以前のログは残す
        with open(log_file) as f:
            lines = [line for line in f if int(line.split()[0]) < start_step]
        with open(log_file, "w") as f:
            f.writelines(lines)
    else:
        open(log_file, "w").close()

for step in range(start_step, max_steps):
    t0 = time.time()
    last_step = (step == max_steps - 1)
    eval_now = step % args.eval_interval == 0 or last_step

    if eval_now:
        model.eval()
        with torch.no_grad():
            # 検証損失
            val_loader.reset()
            val_loss = torch.zeros((), device=device)
            for _ in range(args.val_loss_steps):
                x, y = val_loader.next_batch()
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    _, loss = model(x, y)
                val_loss += loss.detach() / args.val_loss_steps
            if ddp:
                dist.all_reduce(val_loss, op=dist.ReduceOp.AVG)
            val_loss = val_loss.item()
            if master_process:
                print(f"validation loss: {val_loss:.4f}")
                with open(log_file, "a") as f:
                    f.write(f"{step} val {val_loss:.4f}\n")
                if step > 0 and (step % args.snapshot_interval == 0 or last_step):
                    # モデルの重みだけのスナップショット (推論用、上書きせずに残す)
                    torch.save({
                        'model': raw_model.state_dict(),
                        'config': asdict(raw_model.config), # dict にしておくと torch.load(weights_only=True) で読める
                        'tokenizer': tokenizer_info,
                        'step': step,
                        'val_loss': val_loss,
                    }, os.path.join(log_dir, f"model_{step:05d}.pt"))

            # JCommonsenseQA (HellaSwag の代わり、5 択なのでランダムだと 0.20)
            # 問題を rank ごとに分担する (i % ddp_world_size == ddp_rank の問題だけ解く)
            num_correct, num_total = 0, 0
            for i, example in enumerate(iterate_examples("validation")):
                if i % ddp_world_size != ddp_rank:
                    continue
                _, tokens, mask, label = render_example(example)
                tokens, mask = tokens.to(device), mask.to(device)
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    logits, _ = model(tokens)
                num_correct += int(get_most_likely_row(tokens, mask, logits) == label)
                num_total += 1
            if ddp:
                stats = torch.tensor([num_correct, num_total], dtype=torch.long, device=device)
                dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                num_correct, num_total = stats.tolist()
            acc_norm = num_correct / num_total
            if master_process:
                print(f"JCommonsenseQA accuracy: {num_correct}/{num_total}={acc_norm:.4f}")
                with open(log_file, "a") as f:
                    f.write(f"{step} jcqa {acc_norm:.4f}\n")

            # 生成 (step 0 はノイズなので飛ばす)
            if step > 0:
                num_return_sequences, max_length = 4, 48
                # 学習データの各文書は EOT から始まるので、プロンプトの前にも EOT を置く
                xgen = torch.tensor([enc.eot] + enc.encode(args.prompt), dtype=torch.long, device=device)
                xgen = xgen.unsqueeze(0).repeat(num_return_sequences, 1)
                sample_rng = torch.Generator(device=device).manual_seed(42 + ddp_rank)
                while xgen.size(1) < max_length:
                    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                        logits, _ = model(xgen)
                    probs = F.softmax(logits[:, -1, :], dim=-1)
                    # top-k sampling of 50 (huggingface pipeline default)
                    topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
                    ix = torch.multinomial(topk_probs, 1, generator=sample_rng)
                    xgen = torch.cat((xgen, torch.gather(topk_indices, -1, ix)), dim=1)
                for i in range(num_return_sequences):
                    print(f"rank {ddp_rank} sample {i}: {enc.decode(xgen[i, 1:].tolist())}") # 先頭の EOT は表示しない

    # do one step of the optimization
    model.train()
    optimizer.zero_grad()
    loss_accum = 0.0
    for micro_step in range(grad_accum_steps):
        x, y = train_loader.next_batch()
        x, y = x.to(device), y.to(device)
        if ddp:
            # 勾配の all-reduce は勾配累積の最後の micro step だけで行う
            model.require_backward_grad_sync = (micro_step == grad_accum_steps - 1)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            _, loss = model(x, y)
        # 勾配累積なので、平均になるよう損失を割っておく
        loss = loss / grad_accum_steps
        loss_accum += loss.detach()
        loss.backward()
    if ddp:
        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    optimizer.step()
    if device_type == "cuda":
        torch.cuda.synchronize() # wait for the GPU to finish work
    dt = time.time() - t0
    tokens_per_sec = B * T * grad_accum_steps * ddp_world_size / dt
    if master_process:
        print(f"step {step:5d} | loss: {loss_accum.item():.6f} | lr {lr:.4e} | norm: {norm:.4f} | dt: {dt*1000:.2f}ms | tok/sec: {tokens_per_sec:.2f}")
        with open(log_file, "a") as f:
            f.write(f"{step} train {loss_accum.item():.6f}\n")
        # 再開用チェックポイントを保存する (この step の更新が終わった後なので、再開は step + 1 から)
        if (step + 1) % args.checkpoint_interval == 0 or last_step:
            t_save = time.time()
            save_checkpoint(step + 1)
            print(f"saved checkpoint to {ckpt_path} (step {step + 1}, {time.time() - t_save:.1f}s)")

if ddp:
    destroy_process_group()
