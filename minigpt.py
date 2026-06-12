"""
minigpt.py  —  A language model built from scratch.
================================================================
This is the same architecture family as the big ones (GPT, Llama, Claude):
a decoder-only Transformer trained to predict the next token. Nothing here
is borrowed from any proprietary model — it's the raw mechanism, ~300 lines,
and you can read every one of them.

Pipeline:  text -> tokens -> embeddings -> N transformer blocks -> next-token
probabilities. Train by making those predictions match the real next token.

Run:
    python minigpt.py            # trains on data.txt, then samples
    python minigpt.py --sample   # load checkpoint and just generate

Swap data.txt for ANY plain-text file (a corpus of your own writing, the
King James Bible, Tennessee statutes, whatever) and it learns that style.
================================================================
"""

import os, math, time, argparse
import torch
import torch.nn as nn
from torch.nn import functional as F

# ----------------------------------------------------------------------
# 0. CONFIG  —  the only knobs you normally touch.
# ----------------------------------------------------------------------
class Config:
    # data
    data_path   = "data.txt"
    # model size  (these four numbers ARE the model's "scale")
    n_layer     = 4       # number of transformer blocks stacked
    n_head      = 4       # attention heads per block
    n_embd      = 128     # width of the model (embedding dimension)
    block_size  = 128     # context length: how many tokens it can look back on
    dropout     = 0.1
    # training
    batch_size  = 32
    max_iters   = 3000
    eval_every  = 250
    lr          = 3e-4
    # housekeeping
    seed        = 1337
    ckpt_path   = "minigpt.pt"

cfg = Config()

# Pick the fastest device available. On your iMac:
#   - Apple Silicon (M1/M2/M3)  -> "mps"  (the Metal GPU)
#   - Intel iMac                -> "cpu"
device = ("mps"  if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available()
          else "cpu")

# ----------------------------------------------------------------------
# 1. TOKENIZER  —  turning text into integers.
# ----------------------------------------------------------------------
# We use a *character-level* tokenizer: each unique character is one token.
# It's the simplest honest choice — no external vocab, you see everything.
# (The big models use "BPE" sub-word tokens for efficiency; that's the first
#  upgrade. The rest of the model is identical regardless of tokenizer.)
class CharTokenizer:
    def __init__(self, text):
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.stoi = {c: i for i, c in enumerate(chars)}   # char -> id
        self.itos = {i: c for i, c in enumerate(chars)}   # id   -> char
    def encode(self, s):  return [self.stoi[c] for c in s]
    def decode(self, ids): return "".join(self.itos[i] for i in ids)

# ----------------------------------------------------------------------
# 2. SELF-ATTENTION  —  the heart of the Transformer.
# ----------------------------------------------------------------------
# Each token looks at every PREVIOUS token and decides how much to "attend"
# to each one. "Causal" = it can't peek at the future (that would be cheating
# at next-token prediction). This single mechanism is what lets a model route
# information across a sentence.
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        # one linear layer produces query, key, value for all heads at once
        self.qkv  = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        # lower-triangular mask: position i may only see positions <= i
        self.register_buffer("mask",
            torch.tril(torch.ones(cfg.block_size, cfg.block_size))
                 .view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x):
        B, T, C = x.shape                       # batch, time(=tokens), channels
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        # reshape into separate heads: (B, n_head, T, head_size)
        hs = C // self.n_head
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)
        # attention scores = how much each token cares about each other token
        att = (q @ k.transpose(-2, -1)) / math.sqrt(hs)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)            # turn scores into weights
        y = att @ v                             # weighted sum of values
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # recombine heads
        return self.drop(self.proj(y))

# ----------------------------------------------------------------------
# 3. TRANSFORMER BLOCK  —  attention + a small MLP, with residual links.
# ----------------------------------------------------------------------
# "Pre-norm" design: LayerNorm before each sub-layer, and a residual (x + ...)
# around each. Residuals are why you can stack these blocks deep without the
# signal dying. The MLP is where most "thinking" capacity lives.
class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1  = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2  = nn.LayerNorm(cfg.n_embd)
        self.mlp  = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )
    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # attention sub-layer (+residual)
        x = x + self.mlp(self.ln2(x))    # feed-forward sub-layer (+residual)
        return x

# ----------------------------------------------------------------------
# 4. THE MODEL  —  embeddings + blocks + output head.
# ----------------------------------------------------------------------
class MiniGPT(nn.Module):
    def __init__(self, cfg, vocab_size):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(vocab_size, cfg.n_embd)      # what each token means
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)  # WHERE it sits
        self.drop    = nn.Dropout(cfg.dropout)
        self.blocks  = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f    = nn.LayerNorm(cfg.n_embd)
        self.head    = nn.Linear(cfg.n_embd, vocab_size)         # -> score per token
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))   # tokens + positions
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)                                  # (B, T, vocab)
        loss = None
        if targets is not None:
            # cross-entropy: penalize the model when the true next token is unlikely
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40):
        """Autoregressive sampling: predict a token, append it, repeat."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]      # keep within context window
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature       # only the last position matters
            if top_k:                                      # keep only the k likeliest tokens
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # sample (not argmax) -> variety
            idx = torch.cat([idx, idx_next], dim=1)
        return idx

# ----------------------------------------------------------------------
# 5. DATA  —  load text, split train/val, make random batches.
# ----------------------------------------------------------------------
def get_batch(data, cfg):
    ix = torch.randint(len(data) - cfg.block_size, (cfg.batch_size,))
    x = torch.stack([data[i:i+cfg.block_size]       for i in ix])
    y = torch.stack([data[i+1:i+cfg.block_size+1]   for i in ix])  # y = x shifted by 1
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss(model, train, val, cfg, iters=50):
    model.eval()
    out = {}
    for name, d in [("train", train), ("val", val)]:
        losses = torch.zeros(iters)
        for k in range(iters):
            _, loss = model(*get_batch(d, cfg))
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out

# ----------------------------------------------------------------------
# 6. TRAIN / SAMPLE
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true", help="skip training, just generate")
    ap.add_argument("--prompt", default="\n", help="seed text for sampling")
    ap.add_argument("--tokens", type=int, default=500)
    args = ap.parse_args()

    torch.manual_seed(cfg.seed)
    print(f"device: {device}")

    with open(cfg.data_path, "r", encoding="utf-8") as f:
        text = f.read()
    tok = CharTokenizer(text)
    print(f"corpus: {len(text):,} chars | vocab: {tok.vocab_size}")

    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    model = MiniGPT(cfg, tok.vocab_size).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"parameters: {nparams:,}")

    if args.sample:
        model.load_state_dict(torch.load(cfg.ckpt_path, map_location=device))
        start = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)
        out = model.generate(start, args.tokens)[0].tolist()
        print("-" * 60); print(tok.decode(out)); return

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    t0 = time.time()
    for it in range(cfg.max_iters + 1):
        if it % cfg.eval_every == 0:
            l = estimate_loss(model, train_data, val_data, cfg)
            print(f"iter {it:>5} | train {l['train']:.3f} | val {l['val']:.3f} "
                  f"| {time.time()-t0:5.1f}s")
        xb, yb = get_batch(train_data, cfg)
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    torch.save(model.state_dict(), cfg.ckpt_path)
    print(f"saved -> {cfg.ckpt_path}")
    start = torch.zeros((1, 1), dtype=torch.long, device=device)
    print("-" * 60)
    print(tok.decode(model.generate(start, 500)[0].tolist()))

if __name__ == "__main__":
    main()
