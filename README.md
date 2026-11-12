# 03 - Model Skeleton

This branch contains the **skeleton** of the encoder-decoder Transformer of *Attention Is All You Need*. The code is in [model.py](model.py) and the flow is explained step by step, on dummy tensors, in [notebooks/model.ipynb](notebooks/model.ipynb).

It is a skeleton: the classes and the `forward` signatures are real, but `LayerNorm`, `MultiHeadAttention` and `FeedForward` are placeholders (`# TODO`) that return their input. They only keep the shapes, so the whole flow can be tested with random tensors. The real implementations come in the next step.

> ## Important: one embedding table or two?
>
> "Both languages map to the same embedding space" means here: the **same `emb_dim`**, so the encoder output and the decoder states can be mixed by cross-attention. We use **two separate token tables** (`src_tok_emb`, `tgt_tok_emb`), not one shared table.
>
> **Why.** Our two tokenizers are independent: each one numbers its characters from 0, so the same id often means different characters in the two languages (id 1 is `a` in English and an Arabic letter in Arabic). With one table, they would get the same vector. Only a few ids coincide, by luck of the layout (`#`, `<`, `>`, the ASCII digits, the space).
>
> **If we wanted ONE shared table** (what the paper does, with a joint BPE vocabulary), every symbol of both languages must get a **unique id**:
>
> 1. build a **joint vocabulary** (one tokenizer on the union of the two character sets, a single PAD / BOS / EOS), or
> 2. keep the two tokenizers and **offset the Arabic ids** after the English ones, moving the specials to the end so they exist once (about 144 ids instead of 74 + 74).
>
> Then one `nn.Embedding(joint_vocab_size, emb_dim)` serves the encoder and the decoder, and the output head can be **tied** to it (`out_head.weight = tok_emb.weight`). `tokenizer.py`, `data_prep.py` and the loss / generation (only target ids are valid outputs) would have to be adapted.
>
> | | two tables (what we do) | one table |
> |---|---|---|
> | ids | independent, no change to the tokenizers and the data | must be unique: joint vocab or offset |
> | parameters | a little more (negligible at character level) | fewer, weight tying possible |
> | shared knowledge | none | shared symbols (digits, punctuation) share a vector |
>
> The notebook shows the collision on the real tokenizers and a sketch of the offset.

## Flow

```
 src_input (B, Ts)                            tgt_input (B, Tt)
        |                                            |
 src_tok_emb + src_pos_emb                   tgt_tok_emb + tgt_pos_emb
        |                                            |
   +----------+                              +--------------+
   | Encoder  | -- enc_out (B, Ts, emb_dim) -> | Decoder      |
   | N blocks |   (keys/values of the         | N blocks     |
   +----------+    cross-attention)           +--------------+
                                                     |
                                                  out_head
                                                     |
                                        logits (B, Tt, tgt_vocab_size)
```

- **`EncoderBlock`**: self-attention (`src_mask`) + feed-forward, each with a residual connection and a norm.
- **`DecoderBlock`**: masked self-attention (`tgt_mask`, plus the causal mask later) + **cross-attention** (queries from the decoder, keys and values from `enc_out`, `src_mask`) + feed-forward. The cross-attention output has the shape of the queries, `(B, Tt, emb_dim)`.
- **`MultiHeadAttention(cfg, causal=False)`** with `forward(q, k, v, mask)`: one class for the three kinds of attention. Self vs cross needs no argument (it depends on what is passed as `q, k, v`); `causal` is a constructor argument because it is fixed per layer; `mask` is always the padding mask of the keys.

  | where | q, k, v | `causal` | `mask` |
  |---|---|---|---|
  | encoder self-attention | src, src, src | `False` | `src_mask` |
  | decoder masked self-attention | tgt, tgt, tgt | `True` | `tgt_mask` |
  | decoder cross-attention | tgt, `enc_out`, `enc_out` | `False` | `src_mask` |
- Positional embeddings: one table per side, since the two context lengths can differ.

## Placeholder or real?

| | |
|---|---|
| `LayerNorm`, `MultiHeadAttention`, `FeedForward` | placeholders, return their input |
| `EncoderBlock`, `DecoderBlock`, `Encoder`, `Decoder`, `Transformer` | real: embeddings, positions, dropout, residuals, the flow, `out_head` |

## Config

| key | value | |
|---|---|---|
| `src_vocab_size`, `tgt_vocab_size` | 74, 74 | from the two tokenizers |
| `src_context_length`, `tgt_context_length` | 32, 32 | BOS and EOS included |
| `emb_dim` | 64 | the same for both languages |
| `n_heads` | 4 | |
| `n_layers` | 2 | encoder blocks = decoder blocks |
| `ff_mult` | 4 | |
| `drop_rate` | 0.1 | |

## Inputs and output

`Transformer.forward(src_input, src_mask, tgt_input, tgt_mask)` has the same order as the tensors returned by the `collate_fn` of [data_prep.py](data_prep.py) (`tgt_output` is only used by the loss). It returns the logits `(B, Tt, tgt_vocab_size)`. `encode` and `decode` can also be called separately.

> ### `forward` is for training only, not inference
>
> - **Training** uses `forward`: the whole target is known (teacher forcing) and the causal mask lets all `Tt` positions be predicted in one pass.
> - **Inference** has no target, so the Arabic is generated token by token with `encode` and `decode` called separately:
>   1. `enc_out = encode(src_input, src_mask)` **once**, because the source never changes;
>   2. start with `tgt = [BOS]`;
>   3. loop: `logits = decode(tgt, enc_out, src_mask, tgt_mask)`, take the logits of the **last** position, pick the next token, append it, and stop on EOS or at `tgt_context_length`.
>
> Calling `forward` in that loop would re-run the encoder at every step on the same source, which is wasted work. That is why `encode` and `decode` are separate methods.

## Run

```
python model.py
```

Runs the model on random tensors, then on one real batch from the data pipeline, and checks the shapes.
