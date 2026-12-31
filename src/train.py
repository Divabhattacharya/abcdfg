"""Full fine-tuning of google/gemma-3-1b-it for Roman <-> Indic transliteration (one model, both
directions, words and sentences, all languages in the data file).

Design (each choice is explained in the README):
  * Full fine-tuning, weights kept in float32, forward/backward in bfloat16 autocast.
    (Gemma-3 activations overflow float16, so float16 is never used.)
  * Loss = cross-entropy on the answer tokens only (the reply and its <end_of_turn>), averaged
    over all answer tokens of an optimizer step. The prompt is context, not a target.
  * The 262k-word output layer is applied only at answer positions and in chunks, so the full
    [batch, length, 262144] logits tensor is never built.
  * Batches are filled up to a token budget from examples of similar length (little padding).
  * Every --save_minutes a resume checkpoint is written, so a preempted job continues where it
    stopped when Slurm requeues it. A bf16 Hugging Face model is saved after every epoch.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Segmenter, read_jsonl  # noqa: E402


# ----------------------------------------------------------------------------- data
class Examples:
    """All training sequences in one flat int32 array (memory-friendly for ~1.3M examples)."""

    def __init__(self, rows, seg, max_len):
        seqs, plen, sent, synth, self.skipped = [], [], [], [], 0
        for r in rows:
            p = seg.prompt_ids(r["lang"], r["dir"], r["src"])
            a = seg.answer_ids(r["tgt"])
            if len(p) + len(a) > max_len:
                self.skipped += 1
                continue
            seqs.append(p + a)
            plen.append(len(p))
            sent.append(r["level"] == "sentence")
            synth.append(bool(r.get("synthetic", False)))
        self.lengths = np.array([len(s) for s in seqs], dtype=np.int32)
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)]).astype(np.int64)
        self.tokens = np.fromiter((t for s in seqs for t in s), dtype=np.int32, count=int(self.offsets[-1]))
        self.prompt_len = np.array(plen, dtype=np.int32)
        self.is_sentence = np.array(sent, dtype=bool)
        self.is_synthetic = np.array(synth, dtype=bool)

    def __len__(self):
        return len(self.lengths)

    def get(self, i):
        return self.tokens[self.offsets[i]:self.offsets[i + 1]], int(self.prompt_len[i])


def epoch_batches(ex, weights, epoch, seed, micro_tokens, accum):
    """Shuffle, sort inside large chunks by length, pack micro-batches up to micro_tokens
    (batch size x longest sequence), shuffle the micro-batches, group `accum` of them per step.
    weights[i] = how many times example i is seen per epoch (sentences are upweighted)."""
    rng = np.random.default_rng(seed * 1000 + epoch)
    idx = np.repeat(np.arange(len(ex)), weights)
    rng.shuffle(idx)
    micro = []
    for c in range(0, len(idx), 50_000):
        chunk = idx[c:c + 50_000]
        chunk = chunk[np.argsort(ex.lengths[chunk], kind="stable")]
        cur, cur_max = [], 0
        for i in chunk:
            L = int(ex.lengths[i])
            if cur and max(cur_max, L) * (len(cur) + 1) > micro_tokens:
                micro.append(cur)
                cur, cur_max = [], 0
            cur.append(int(i))
            cur_max = max(cur_max, L)
        if cur:
            micro.append(cur)
    order = rng.permutation(len(micro))
    micro = [micro[k] for k in order]
    return [micro[k:k + accum] for k in range(0, len(micro), accum)]


def collate(ex, ids, device):
    """Right-padded input ids, attention mask, and a mask of answer-token positions."""
    seqs = [ex.get(i) for i in ids]
    T = max(len(s) for s, _ in seqs)
    x = torch.zeros(len(seqs), T, dtype=torch.long)
    att = torch.zeros(len(seqs), T, dtype=torch.long)
    ans = torch.zeros(len(seqs), T, dtype=torch.bool)
    for b, (s, p) in enumerate(seqs):
        x[b, :len(s)] = torch.from_numpy(s.astype(np.int64))
        att[b, :len(s)] = 1
        ans[b, p:len(s)] = True        # answer tokens (incl. the final <end_of_turn>)
    return x.to(device), att.to(device), ans.to(device)


# ----------------------------------------------------------------------------- loss
def _ce_sum(h, w, y):
    return F.cross_entropy((h @ w.t()).float(), y, reduction="sum")


def answer_loss_sum(model, x, att, ans, chunk=1024):
    """Sum of next-token cross-entropy over the answer tokens.
    Position t predicts token t+1, so hidden states at t are kept where token t+1 is an answer token."""
    h = model.model(input_ids=x, attention_mask=att).last_hidden_state      # [B, T, H], final norm applied
    tgt_mask = ans[:, 1:]
    hs = h[:, :-1][tgt_mask]                                               # [N, H]
    y = x[:, 1:][tgt_mask]                                                 # [N]
    w = model.lm_head.weight                                               # tied with the input embedding
    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, hs.shape[0], chunk):                                 # recompute logits in backward
        total = total + checkpoint(_ce_sum, hs[i:i + chunk], w, y[i:i + chunk], use_reentrant=False)
    return total, int(y.numel())


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="google/gemma-3-1b-it")
    ap.add_argument("--tokenizer_json", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", choices=["N", "C"], default="N")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--min_lr_frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--sentence_weight", type=int, default=2)
    ap.add_argument("--step_tokens", type=int, default=65536, help="padded tokens per optimizer step")
    ap.add_argument("--micro_tokens", type=int, default=0, help="0 = choose from GPU memory")
    ap.add_argument("--max_len", type=int, default=640)
    ap.add_argument("--grad_ckpt", action="store_true", help="recompute layer activations in backward (less memory)")
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_minutes", type=float, default=25)
    ap.add_argument("--max_steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--limit_train", type=int, default=0, help="use only the first N rows (smoke tests)")
    ap.add_argument("--check_loss", action="store_true", help="compare our loss with the Hugging Face loss")
    ap.add_argument("--resume_dir", default="", help="where the resume checkpoint lives (default: out)")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    os.makedirs(args.out, exist_ok=True)
    resume_dir = args.resume_dir or args.out
    os.makedirs(resume_dir, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    micro_tokens = args.micro_tokens or (12288 if gpu_gb > 70 else 4096)
    accum = max(1, args.step_tokens // micro_tokens)
    log = open(os.path.join(args.out, "train_log.jsonl"), "a")

    def logj(**kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        log.write(json.dumps(kw) + "\n"); log.flush()
        print(json.dumps(kw), flush=True)

    seg = Segmenter(args.tokenizer_json, args.arm)
    rows = read_jsonl(args.train)
    if args.limit_train:
        random.Random(1).shuffle(rows)
        rows = rows[:args.limit_train]
    t0 = time.time()
    ex = Examples(rows, seg, args.max_len)
    del rows
    # real sentences are upweighted; round-2 synthetic sentences (back-transliterated) are seen once per epoch
    weights = np.where(ex.is_sentence & ~ex.is_synthetic, args.sentence_weight, 1).astype(np.int64)
    val_rows = read_jsonl(args.val)
    random.Random(2).shuffle(val_rows)
    val_rows = [dict(r, tgt=r["refs"][0]) for r in val_rows[:3000]]
    val_ex = Examples(val_rows, seg, args.max_len)
    logj(event="data", n_train=len(ex), skipped=ex.skipped, train_tokens=int(ex.offsets[-1]),
         mean_len=float(ex.lengths.mean()), n_val=len(val_ex), arm=args.arm, gpu_gb=round(gpu_gb, 1),
         micro_tokens=micro_tokens, accum=accum, secs=round(time.time() - t0, 1))

    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32,
                                                 attn_implementation="sdpa").to(dev)
    model.config.use_cache = False
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert model.config.get_text_config().final_logit_softcapping is None  # logits = lm_head(h), no scaling
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
                            weight_decay=args.weight_decay, fused=True)

    steps_per_epoch = len(epoch_batches(ex, weights, 0, args.seed, micro_tokens, accum))
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    def lr_at(step):  # linear warm-up, cosine decay to min_lr_frac * lr
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        p = min(1.0, (step - args.warmup) / max(1, total_steps - args.warmup))
        return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * p)))

    # ---- resume
    ck_path = os.path.join(resume_dir, "resume.pt")
    epoch, step_in_epoch, gstep = 0, 0, 0
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        epoch, step_in_epoch, gstep = ck["epoch"], ck["step_in_epoch"], ck["gstep"]
        torch.set_rng_state(ck["rng_cpu"]); torch.cuda.set_rng_state(ck["rng_cuda"])
        del ck
        logj(event="resumed", epoch=epoch, step_in_epoch=step_in_epoch, gstep=gstep)
    logj(event="plan", steps_per_epoch=steps_per_epoch, total_steps=total_steps)

    if args.check_loss:
        model.eval()
        x, att, ans = collate(ex, list(range(min(8, len(ex)))), dev)
        labels = torch.where(ans, x, torch.full_like(x, -100))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            hf = model(input_ids=x, attention_mask=att, labels=labels).loss.item()
            s, n = answer_loss_sum(model, x, att, ans)
        logj(event="loss_check", hf_loss=hf, our_loss=s.item() / n, n_answer_tokens=n,
             abs_diff=abs(hf - s.item() / n))
        model.train()

    def save_resume():
        tmp = ck_path + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                    "step_in_epoch": step_in_epoch, "gstep": gstep, "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state(), "args": vars(args)}, tmp)
        os.replace(tmp, ck_path)

    def val_loss():
        model.eval()
        tot, ntok = 0.0, 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            order = np.argsort(val_ex.lengths)
            for k in range(0, len(order), 64):
                x, att, ans = collate(val_ex, [int(i) for i in order[k:k + 64]], dev)
                s, n = answer_loss_sum(model, x, att, ans)
                tot += s.item(); ntok += n
        model.train()
        return tot / max(ntok, 1)

    def save_hf(name):
        d = os.path.join(args.out, name)
        sd = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}
        model.save_pretrained(d, state_dict=sd, safe_serialization=True)
        AutoTokenizer.from_pretrained(args.base).save_pretrained(d)
        GenerationConfig(bos_token_id=2, eos_token_id=[1, 106], pad_token_id=0, do_sample=False,
                         max_new_tokens=256).save_pretrained(d)
        with open(os.path.join(d, "train_args.json"), "w") as f:
            json.dump(dict(vars(args), finished_epochs=epoch, gstep=gstep), f, indent=1)

    model.train()
    last_save = time.time()
    done = False
    while epoch < args.epochs and not done:
        batches = epoch_batches(ex, weights, epoch, args.seed, micro_tokens, accum)
        tw, tt, tl, tn = time.time(), 0, 0.0, 0
        while step_in_epoch < len(batches):
            step_batches = batches[step_in_epoch]
            n_ans = sum(int(ex.lengths[i] - ex.prompt_len[i]) for mb in step_batches for i in mb)
            for g in opt.param_groups:
                g["lr"] = lr_at(gstep)
            loss_sum = 0.0
            for mb in step_batches:
                x, att, ans = collate(ex, mb, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    s, _ = answer_loss_sum(model, x, att, ans)
                (s / n_ans).backward()
                loss_sum += s.item()
                tt += x.numel()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step_in_epoch += 1; gstep += 1
            tl += loss_sum; tn += n_ans
            if gstep % 20 == 0 or gstep == 1:
                el = time.time() - tw
                logj(event="train", epoch=epoch, step=gstep, loss=tl / max(tn, 1), lr=lr_at(gstep - 1),
                     grad_norm=round(gnorm, 4), padded_tok_per_s=round(tt / max(el, 1e-6)),
                     mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
                tw, tt, tl, tn = time.time(), 0, 0.0, 0
            if time.time() - last_save > args.save_minutes * 60:
                save_resume(); last_save = time.time()
                logj(event="resume_saved", gstep=gstep)
            if args.max_steps and gstep >= args.max_steps:
                done = True
                break
        if done:
            break
        epoch += 1; step_in_epoch = 0
        vl = val_loss()
        logj(event="epoch_end", epoch=epoch, val_loss=vl, gstep=gstep)
        save_hf(f"epoch{epoch}")
        save_resume(); last_save = time.time()

    if args.max_steps:
        logj(event="val", val_loss=val_loss())
        save_hf("smoke")
    logj(event="done", gstep=gstep)
    with open(os.path.join(args.out, "DONE"), "w") as f:
        f.write(str(gstep))
    if not args.max_steps and os.path.exists(ck_path):
        os.remove(ck_path)  # every epoch is saved as a model; the 12 GB resume file is no longer needed


if __name__ == "__main__":
    main()
