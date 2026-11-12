# 02 - Preparing Data

This branch contains the data pipeline for an English → Arabic Transformer translator: a JSON file of sentence pairs, a PyTorch `Dataset`, and a `collate_fn` that pads the batches and builds the masks. The code is in [data_prep.py](data_prep.py) and is explained step by step in [notebooks/data_prep.ipynb](notebooks/data_prep.ipynb). It uses the two tokenizers from [tokenizer.py](tokenizer.py).

## Data

[data/translation.json](data/translation.json) is a list of pairs:

```json
[{"src": "How are you?", "tgt": "كيف حالك؟"}, ...]
```

`src` is the English sentence and `tgt` its Arabic translation. Only characters from the tokenizer vocabularies are used, and `#`, `<`, `>` never appear in the raw data.

## What it contains

- `TranslationDataset(pairs, src_tokenizer, tgt_tokenizer, src_context_length, tgt_context_length)`: one item per pair, `(src, tgt_in, tgt_out)`.
- `make_collate_fn(src_pad_id, tgt_pad_id)`: pads a batch and returns the masks.
- `get_dataloaders(json_path, src_tokenizer, tgt_tokenizer, ...)`: train / validation `DataLoader`s (the last 10% of the pairs is the validation set).

## Special tokens: `<` BOS and `>` EOS

Both sentences are wrapped as `[BOS] + ids + [EOS]`, by the Dataset (the tokenizer does not add them).

- **Target (Arabic)**: necessary. The decoder is autoregressive: BOS is the first token it receives to start generating, and EOS is what it must produce to stop.
- **Source (English)**: optional (the encoder reads the whole sentence at once and padding is handled by a mask). They are included anyway.

## Context length

Each language has its own context length (`src_context_length`, `tgt_context_length`, 32 by default, BOS and EOS included). A pair that exceeds one of them is **ignored**, not truncated: a truncated sentence is no longer the translation of its pair (the meaning is cut and the EOS is lost). The number of skipped pairs is printed.

## Shifted target

For each pair, the Arabic sequence `[BOS] t1 t2 ... tn [EOS]` gives:

- `tgt_in = [BOS] t1 ... tn`: the decoder input;
- `tgt_out = t1 ... tn [EOS]`: the target, `tgt_in` shifted by one token.

## Batches

The `collate_fn` pads each batch on the right: the sources to the longest source and the targets to the longest target (they have different lengths). It returns:

| tensor | shape | padding value |
|---|---|---|
| `src_input` | (B, Ts) | English pad id |
| `src_mask` | (B, Ts) | `True` for real tokens, `False` for padding |
| `tgt_input` | (B, Tt) | Arabic pad id |
| `tgt_output` | (B, Tt) | `-100` (ignored by the loss) |
| `tgt_mask` | (B, Tt) | `True` for real tokens, `False` for padding |

These are padding masks only; the causal mask of the decoder is not built here.

## Run

```
python data_prep.py
```

Builds the loaders, prints the sizes and shapes of one batch, and checks BOS/EOS, the shift, the padding and the masks.
