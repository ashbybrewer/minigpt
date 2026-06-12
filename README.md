# minigpt — a language model from scratch

One file, ~300 readable lines, zero borrowed weights: a decoder-only Transformer — the same architecture family as GPT, Llama, and Claude — built from raw PyTorch so every moving part is visible.

```
text → tokens → embeddings → N transformer blocks → next-token probabilities
```

Train it by making those predictions match the real next token. That's the whole trick; everything else is engineering.

## Run it

```bash
pip install torch
python minigpt.py            # trains on data.txt, then samples
python minigpt.py --sample   # load checkpoint and just generate
```

Swap `data.txt` for **any** plain-text file — a corpus of your own writing, the King James Bible, Tennessee statutes — and it learns that style.

## Why it exists

Reading a real implementation beats reading ten explainers. The file is organized as a guided tour: config, tokenizer, attention, the block stack, the training loop, sampling — each section commented for what it does and why it's there. The four numbers in `Config` (`n_layer`, `n_head`, `n_embd`, `block_size`) *are* the model's scale; everything you've read about "bigger models" is turning those knobs.

## Authorship

Designed and directed by **William Brewer** (Nashville, TN). Built in collaboration with AI (Anthropic's Claude), as a study companion for the [cumberland](https://github.com/ashbybrewer/cumberland) local-LLM project.

MIT licensed.
