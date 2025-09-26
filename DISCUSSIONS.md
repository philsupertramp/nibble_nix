# 2025-09-25
## Prompt
can we talk a little about the hparams of the model architecture?
What options do I have here, I wanna be as small as possible?

## Response
Nice — let’s dig into the model hparams and trade-offs. I’ll keep it practical and give you concrete, copy-paste values you can try. Goal: **as small as possible while keeping useful correction quality for German**.

I’ll cover:

* Which architectural choices matter most,
* How each hyperparameter affects size and capability,
* Exact recommended configs (with estimated parameter counts),
* Extra techniques to shrink the runtime footprint.

---

# Quick overview — what affects model size most

1. **d\_model (hidden size)** — biggest single factor. Increasing d\_model squares several attention matrices, so it quickly raises params and compute.
2. **num\_layers (encoder / decoder)** — linear effect: more layers → more capacity but proportional growth.
3. **d\_ff (FFN inner dim)** — large contributor (FFN = two matrices of size d\_model × d\_ff). Set d\_ff as a small multiple of d\_model (common 2–4× for tiny models).
4. **vocab\_size** — embedding matrix = vocab\_size × d\_model. For small vocab (8k) and moderate d\_model it’s manageable.
5. **num\_heads** — affects compute but not total param count if head\_dim × num\_heads = d\_model; however implementation and small-head dims matter for speed.
6. **Weight sharing & tied embeddings** — drastically reduces params (tie input & output embeddings; share encoder/decoder embeddings).
7. **Architecture choice (encoder–decoder vs decoder-only)** — seq2seq (encoder–decoder) usually models correction more naturally; decoder-only can be slightly smaller for the same theoretical capacity but often needs larger context handling and trickier inference for corrections.

---

# Approximate param formulas (intuition)

(You don’t need to memorize this — it’s just to explain the math I used.)

* Embeddings: `vocab_size * d_model` (shared between encoder & decoder if tied)
* Encoder layer (approx): `4 * d_model^2 + 2 * d_model * d_ff`
* Decoder layer (approx): `8 * d_model^2 + 2 * d_model * d_ff` (self-attn + cross-attn + FFN)
* Total ≈ `emb + num_enc_layers*enc_layer + num_dec_layers*dec_layer` (ignore small biases, layernorm params)

I used those formulas to compute the numbers below.

---

# Concrete configs I recommend (try these in increasing size)

I'll assume `vocab_size = 8000` (your plan). I **tie embeddings** (input/output + encoder/decoder shared) — this is standard for T5 and saves many parameters.

All configs show approximate total parameters (rounded).

### 1) *Ultra Tiny* — truly tiny, for experimentation / edge CPU

* `d_model = 256`
* `d_ff = 1024` (4×)
* `num_enc_layers = 4`, `num_dec_layers = 4`
* `num_heads = 4` (head\_dim = 64)
* **Est. params ≈ 9.4M**
* Use when memory/latency is *super* constrained. Expect limited correction ability beyond very simple typos.

### 2) *Small / Minimal useful* — baseline you can actually use

* `d_model = 512`
* `d_ff = 2048` (4×)
* `num_enc_layers = 6`, `num_dec_layers = 6`
* `num_heads = 8` (head\_dim = 64)
* **Est. params ≈ 48M**
* Good compromise for edge devices with modest compute; should learn a lot of German typo patterns after decent training data.

### 3) *Sweet spot* — better accuracy without huge size

* `d_model = 512`
* `d_ff = 2048`
* `num_enc_layers = 8`, `num_dec_layers = 8`
* `num_heads = 8`
* **Est. params ≈ 63M**
* My recommended first “real” target. Likely to reach solid correction quality after pretraining + fine-tuning + distillation.

### 4) *Medium (higher quality)* — if you can accept more size

* `d_model = 768`
* `d_ff = 3072`
* `num_enc_layers = 12`, `num_dec_layers = 12`
* `num_heads = 12` (head\_dim = 64)
* **Est. params ≈ 204M**
* Higher quality, especially for rare edits and complex contexts, but much heavier.

---

# Why these specific choices?

* **d\_model**: increasing it improves representation capacity strongly but is quadratic in some attention matrices — so it’s the fastest way to blow up params.
* **d\_ff**: setting it to 2–4× d\_model is common; for tiny models you can drop to 2× to save params.
* **num\_layers**: depth helps model hierarchical features; for extremely small models prefer adding layers versus making d\_model very large.
* **vocab\_size**: an 8k vocab balances coverage and embedding size for German; lowering vocab saves embedding params but risks more tokenization splits and longer sequences.
* **tie embeddings**: always do this if you want to minimize params and you’re using a seq2seq model like T5.

---

# Extra knobs you can use to shrink runtime size (beyond raw architecture)

1. **Weight sharing**: tie encoder/decoder embeddings and LM head (use T5-style weight tying). This reduces params by roughly `vocab_size * d_model`.
2. **Embedding factorization / low-rank adapters**: use factorized embedding or matrix factorization to reduce embedding size (vocab projection via low-rank).
3. **Distillation**: train a small student with a larger teacher — excellent for keeping a tiny model but achieving much better accuracy.
4. **Quantization**: INT8 / 4-bit quantization at inference (post-training or QAT) reduces memory & speeds up CPU inference massively. Tools: bitsandbytes, QAT flows.
5. **Pruning**: structured pruning or removing some attention heads can save size/compute but often requires careful fine-tuning.
6. **Sparse / efficient attention variants**: not usually needed for short sequences; adds implementation complexity.
7. **LoRA / adapters**: if you need to adapt to new domains later without retraining full weights, use LoRA to keep base model small.

---

# Practical recommendations for your German typo model

* **Start with the Sweet-spot config** (≈63M) if you have modest GPU resources. It’s small enough to iterate but powerful enough to learn complex typo patterns (umlauts, compound words, diacritics, OCR confusions).
* If you absolutely must be tiny (edge device / CPU), prototype with the *Ultra Tiny* (\~9–10M) to validate pipeline, then distill down from the Sweet-spot model to that target.
* **Always tie embeddings** — it’s an easy win. Set `pad_token_id` and `decoder_start_token_id = pad_token_id` in your config.
* Use `vocab_size = 8000` for German; it’s a good balance (your dataset size supports it). If you later cut vocab to save params, re-evaluate tokenization length and sequence lengths.

---

# Head counts & layout details

* Keep `head_dim = 64` when possible; choose `num_heads = d_model / head_dim`. For `d_model=512`, `num_heads=8` is standard.
* If you want to micro-optimize, you can set head\_dim = 32 and increase num\_heads, but that increases matrix shapes and sometimes decreases hardware efficiency — usually stick with 64.

---

# Activation / normalization choices

* **GELU** vs **ReLU**: GELU gives slightly better quality but is a tiny compute cost; I recommend GELU unless you’re ultra-constrained.
* **LayerNorm placement**: Pre-norm tends to be more stable at small sizes. Use standard configs used by T5 (pre-norm style).

---

# Example `T5Config` snippet for the Sweet-spot (copy-paste)

```python
from transformers import T5Config

config = T5Config(
    vocab_size=8000,
    d_model=512,
    d_ff=2048,
    num_layers=8,
    num_decoder_layers=8,
    num_heads=8,
    dropout_rate=0.1,
    pad_token_id=1,
    decoder_start_token_id=1,
    feed_forward_proj="relu"  # or "gated-gelu" depending on HF support
)
```

Call `model.resize_token_embeddings(len(tokenizer))` after creating the model (if you added special tokens).

---

# Short checklist to reach your smallest useful model

1. Choose a **target param budget** (e.g., 25M, 50M, 63M) and pick config above or ask me to produce configs for a specific budget.
2. Train large teacher or use existing mT5/mBART (if available) to distill.
3. Use **shared embeddings + weight tying**.
4. Apply **post-training quantization** or quantized inference binaries for deployment.
5. Measure with **CER/WER** and per-error-type metrics (keyboard, diacritics, OCR) and iterate.

---
