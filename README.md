# 06 - Inference

This branch contains the inference script of the English → Arabic Transformer: it loads a checkpoint saved by `train.py` and translates a sentence. The code is in [inference.py](inference.py) and the steps are explained in [notebooks/inference.ipynb](notebooks/inference.ipynb). It follows the structure of the inference script of the gpt-2 repo (decoding strategies, a `generate` loop, `main` with argparse and checkpoint loading).

## Run

```
python inference.py --text "I see a bird." --checkpoint checkpoints/epoch_030.pt
python inference.py --text "I see a bird." --checkpoint checkpoints/epoch_030.pt --strategy temperature --temperature 0.8
```

| option | |
|---|---|
| `--text` | the English sentence (default `How are you?`) |
| `--checkpoint` | a file saved by `train.py`. Without it the weights are random and the output is gibberish (a warning is printed) |
| `--strategy` | `greedy` (default) or `temperature` |
| `--temperature` | used by `temperature` (default 1.0) |

On a Windows console, the script switches the output to UTF-8 so that the Arabic can be printed.

## The generation loop

At inference there is no target sentence: the Arabic is generated **one token at a time**.

1. The source is wrapped as `[BOS] ids [EOS]` and goes through the encoder **once**: `enc_out = model.encode(src_input, src_mask)`. A source longer than `src_context_length` is **rejected** with an error, not truncated (the same policy as the data pipeline: a cut sentence is no longer the sentence to translate).
2. The decoder starts with `tgt = [BOS]`.
3. Loop: `logits = model.decode(tgt, enc_out, src_mask, tgt_mask)`, keep the logits of the **last** position only (it predicts the next token), let the **decoding strategy** pick the next token, append it to `tgt`.
4. Stop when the model produces `>` (EOS), or when `tgt` reaches `tgt_context_length`.

The result is decoded with the Arabic tokenizer, which drops `<` and `>`.

> ## Why not call `forward` at inference?
>
> `forward(src_input, src_mask, tgt_input, tgt_mask)` is `encode` followed by `decode`, and it needs the **whole target** as input. That is what we have in training (teacher forcing) and what we do **not** have at inference, where the target is built token by token.
>
> Calling `forward` at every step would run the **encoder again** on the same source, to get the very same `enc_out`, once per generated token. The encoder cost would be paid `N` times instead of once, and it grows with the source length and the translation length. So `encode` is called **once**, before the loop, and only `decode` is inside it. The notebook counts the encoder calls on a real sentence: 10 with `forward`, 1 with `encode` once, with an identical translation.
>
> One inefficiency remains: each `decode` call still recomputes the whole target prefix, although the earlier positions never change. A **KV cache** fixes this (see below). It is not implemented.

## Decoding methods

A decoding strategy turns the logits of the last position into the next token. Two are implemented (`greedy`, `temperature`); the others are listed for reference.

| method | idea | status |
|---|---|---|
| **greedy / argmax** | take the most probable token at each step. Deterministic and fast, but it never goes back: the best token now can lead to a worse sentence overall | implemented |
| **temperature sampling** | sample from `softmax(logits / T)`. `T < 1` is sharper (closer to greedy), `T > 1` flatter and more random. A different translation at every run | implemented |
| **top-k sampling** | sample only among the `k` most probable tokens, which cuts the unlikely tail | not implemented |
| **top-p (nucleus) sampling** | sample among the smallest set of tokens whose cumulative probability reaches `p`, so the set size adapts to the step | not implemented |
| **beam search** | keep the `k` best partial translations (by total log-probability) at every step, expand them all, and return the best finished one. The usual choice for translation, because it can find a sentence with a higher total probability than greedy, at `k` times the compute | not implemented |
| **beam search + length normalization** | divide the score by the length (or apply a length penalty), because a probability is a product of numbers below 1 and so favours short outputs | not implemented |
| **KV cache** (speed, not a strategy) | store the keys and values of the positions already processed (and the cross-attention keys and values from `enc_out`), so that each step only computes the new token | not implemented |

For translation, deterministic methods (greedy, beam search) are the usual choice, since we want the most likely translation, not a creative one. The sampling methods are mostly useful for open-ended text generation. The notebook shows with a two-step toy example why beam search can beat greedy.

## Limits

- **One sentence at a time** (batch = 1). A batch would need padded sources (`src_mask` with `False` on the padding), and the sentences would finish at different steps (each one produces its own `>`), so the loop would have to track the finished rows.
- **Quality.** The model was trained on a very small dataset (166 training pairs) for 30 epochs, so the translations are rough, even on the training sentences: the model writes Arabic-looking words, some close to the target, but it is far from fluent. A bigger dataset is the way to improve this.
