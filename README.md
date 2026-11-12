# 04 - Model Implementation

This branch contains the implementation of the encoder-decoder Transformer of *Attention Is All You Need*. The code is in [model.py](model.py) and every operation is explained step by step, tensor by tensor, on toy inputs in [notebooks/model.ipynb](notebooks/model.ipynb).

There are no placeholders anymore: `PositionalEncoding`, `LayerNorm`, `MultiHeadAttention` and `FeedForward` are implemented, and the blocks, the encoder, the decoder and the `Transformer` use them.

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

## Flow

```
 src_input (B, Ts)                              tgt_input (B, Tt)
        |                                              |
 src_tok_emb * sqrt(d) + pos_enc               tgt_tok_emb * sqrt(d) + pos_enc
        |                                              |
   +----------+                                +--------------+
   | Encoder  | -- enc_out (B, Ts, emb_dim) -> | Decoder      |
   | N blocks |   (keys/values of the          | N blocks     |
   +----------+    cross-attention)            +--------------+
                                                       |
                                                    out_head
                                                       |
                                          logits (B, Tt, tgt_vocab_size)
```

## Sinusoidal positional encoding

Attention has no notion of order, so a vector that depends on the position is added to every token. Unlike gpt-2 (a learned `nn.Embedding`), the Transformer of the paper uses a **fixed formula**, with nothing to train:

```
PE(pos, 2i)   = sin(pos / 10000^(2i / emb_dim))
PE(pos, 2i+1) = cos(pos / 10000^(2i / emb_dim))
```

Each pair of columns (`sin`, `cos`) is a wave of its own frequency: fast for the first columns, slow for the last ones, so every position gets a unique pattern, with values in `[-1, 1]`. Moving `k` positions further is a rotation of every pair, which makes relative positions easy to learn. `PositionalEncoding` builds the table once and stores it as a **buffer** (saved in the `state_dict` and moved to the GPU, but not a parameter). It has no parameter, so one instance serves both languages.

Before the addition the token embeddings are multiplied by `sqrt(emb_dim)`, as in the paper. They are initialized with a std of `1 / sqrt(emb_dim)`, so after the scaling their std is about 1, the same order as the sin / cos values.

The notebook builds the table step by step on a toy `(max_len=6, emb_dim=4)` tensor: positions, denominators, angles, sin and cos columns, the properties above, buffer vs parameter, and the sum with the embeddings.

## Attention

**`MultiHeadAttention(cfg, causal=False)`** with `forward(q, k, v, mask)` is one class for the three kinds of attention. Self vs cross needs no argument (it depends on what is passed as `q, k, v`); `causal` is a constructor argument because it is fixed per layer; `mask` is always the padding mask of the keys.

| where | q, k, v | `causal` | `mask` |
|---|---|---|---|
| encoder self-attention | src, src, src | `False` | `src_mask` |
| decoder masked self-attention | tgt, tgt, tgt | `True` | `tgt_mask` |
| decoder cross-attention | tgt, `enc_out`, `enc_out` | `False` | `src_mask` |

- **Padding mask** `(B, Tk)` (`True` = real token): the scores of the padded keys are set to `-inf`.
- **Causal mask**: an upper-triangular buffer, the scores of the future positions are set to `-inf`.
- **Cross-attention**: the scores are `(B, n_heads, Tq, Tk)` and the output has the shape of the queries, `(B, Tq, emb_dim)`.
- No attention row is ever fully masked (right padding, and position 0 is always a real BOS), so there is no `NaN`.

## Blocks

- **`EncoderBlock`**: `x = norm1(x + drop(self_att(x)))`, then `x = norm2(x + drop(ff(x)))`.
- **`DecoderBlock`**: `x = norm1(x + drop(causal_self_att(x)))`, `x = norm2(x + drop(cross_att(x, enc_out)))`, `x = norm3(x + drop(ff(x)))`.
- `Encoder` and `Decoder` stack `n_layers` blocks.

## Config

| key | value | |
|---|---|---|
| `src_vocab_size`, `tgt_vocab_size` | 74, 74 | from the two tokenizers (independent, equal only by coincidence) |
| `src_context_length`, `tgt_context_length` | 32, 32 | BOS and EOS included |
| `emb_dim` | 64 | the same for both languages, must be even and divisible by `n_heads` |
| `n_heads` | 4 | |
| `n_layers` | 2 | encoder blocks = decoder blocks |
| `ff_mult` | 4 | |
| `drop_rate` | 0.1 | |

## Inputs and output

`Transformer.forward(src_input, src_mask, tgt_input, tgt_mask)` has the same order as the tensors returned by the `collate_fn` of [data_prep.py](data_prep.py) (`tgt_output` is only used by the loss). It returns the logits `(B, Tt, tgt_vocab_size)`.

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

Runs the model on random tensors, then checks the positional encoding (`pe[0] = [0, 1, 0, 1, ...]`, values in `[-1, 1]`, buffer and not parameter), the **causal** property (changing the target from position `t` on does not change the logits before `t`), the **padding** property (the tokens under the padding do not change the output), and one real padded batch from the data pipeline (no `NaN`).
