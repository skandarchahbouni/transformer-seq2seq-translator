# 01 - Tokenizer

This branch contains the tokenizers for an English → Arabic Transformer translator. The code is in [tokenizer.py](tokenizer.py) and is explained step by step in [notebooks/tokenizer.ipynb](notebooks/tokenizer.ipynb).

## What it contains

Two **character-level** tokenizers: `EnglishTokenizer` (source language) and `ArabicTokenizer` (target language). Every character is one token.

Both have the same API:

- `encode(text)`: text → list of ids. Characters not in the vocabulary become the unknown token. BOS/EOS are not added here.
- `decode(ids, skip_special=True)`: ids → text. PAD, BOS and EOS are dropped unless `skip_special=False`.
- `pad_id`, `bos_id`, `eos_id`, `vocab_size`.

## Vocabulary

`UNK` + regular characters + `#` (PAD) + `<` (BOS) + `>` (EOS). The special tokens are at the end, so the ids of the regular characters never change. `#`, `<` and `>` must not appear in the raw data.

- **English**: letters, digits, space, newline and `, . ? ! ' -`.
- **Arabic**: letters (U+0621 to U+064A), Arabic-Indic and ASCII digits, space, newline and `، ؛ ؟ . ! -`. Diacritics (tashkeel) are not in the vocabulary, so they become UNK.

## Special tokens

- `#` **PAD**: fills shorter sentences in a batch.
- `<` **BOS** and `>` **EOS**: added by the PyTorch Dataset, not by the tokenizer. Optional for the source (the encoder reads the whole sentence at once), but required for the target: the autoregressive decoder starts generating with BOS and stops when it produces EOS.

## Run

```
python tokenizer.py
```

Encodes and decodes an English and an Arabic sentence and checks the results.

> **Note:** there are two tokenizers (English and Arabic) and their code is duplicated on purpose. It is just to mimic the real case where the source and target languages have different tokenizers.
