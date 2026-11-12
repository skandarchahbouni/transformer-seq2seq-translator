# English → Arabic Transformer from scratch

A small **encoder-decoder Transformer** that translates English sentences into Arabic, written from scratch in PyTorch, step by step, with a notebook for every step that replays the tensor operations on toy examples.

> ## ⚠️ For educational purposes only
>
> This project exists to **understand how a Transformer works**, not to translate real text. The dataset is tiny (a few hundred hand-written sentence pairs), the model is small, and the tokenizer is deliberately simple. The translations are rough, even on the training sentences. **Do not use it for real translation.**

![Architecture of the English to Arabic Transformer](assets/architecture.png)

## Design choices

### Character-level tokenizer, for simplicity

Both languages use a **character-level** tokenizer: every character is one token. It is the simplest possible tokenizer, which keeps the focus on the model:

- tiny vocabularies (74 symbols for each language), nothing to train or download;
- no subword algorithm (BPE, WordPiece...), no out-of-vocabulary words: an unknown character just becomes the `UNK` token;
- the cost is longer sequences and a harder learning problem than with subwords, and the Arabic diacritics (tashkeel) are not in the vocabulary.

There are two independent tokenizers, one per language, with the special tokens `#` (PAD), `<` (BOS) and `>` (EOS) at the end of each vocabulary.

### A model inspired by *Attention Is All You Need*

The architecture follows the original paper ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)), at a much smaller scale:

| | this project |
|---|---|
| overall design | encoder-decoder, with **cross-attention** from the decoder to the encoder output |
| positional information | **sinusoidal** (sin / cos) encoding, fixed, no parameters |
| sub-layers | multi-head attention + feed-forward (**ReLU**), each as `norm(x + sublayer(x))` (**post-norm**) |
| decoder self-attention | **causal** mask, plus padding masks everywhere |
| embeddings | multiplied by `√d` before the positional encoding is added |
| size | 2 layers, `d = 64`, 4 heads, feed-forward ×4 (about 250 000 parameters) |

Where it differs from the paper, on purpose or for simplicity: much smaller sizes, **two separate token embedding tables** (the two character vocabularies are independent, so the same id means different characters; a single shared table would need a joint vocabulary), dropout also on the attention weights, **AdamW with a constant learning rate** (no warmup schedule, no label smoothing), and plain greedy / temperature decoding instead of beam search.

Two things worth knowing:

- **Teacher forcing.** In training, the decoder receives the true Arabic sentence shifted right and predicts every next character in a single pass. `Transformer.forward` is for **training only**.
- **Inference is different.** There is no target, so the Arabic is generated character by character: `encode` runs **once**, then `decode` is called in a loop. Calling `forward` at every step would re-run the encoder on the same source each time, which is wasted work.

## Learning path: one branch per step

The repository was built step by step, and **each step is a branch** with its own README and notebook. `main` contains the final result of all of them.

| branch | step | notebook |
|---|---|---|
| `01-Tokenizer` | the two character-level tokenizers | [tokenizer.ipynb](notebooks/tokenizer.ipynb) |
| `02-Preparing-Data` | the JSON data, the PyTorch `Dataset`, padding and masks in the `collate_fn` | [data_prep.ipynb](notebooks/data_prep.ipynb) |
| `03-Model-Skeleton` | the architecture with placeholders, to follow every tensor shape | |
| `04-Filling-Placeholders` | attention, feed-forward, layer norm and the sinusoidal positional encoding | [model.ipynb](notebooks/model.ipynb) |
| `05-Training` | the loss with padding ignored, teacher forcing, the training loop, checkpoints | [train.ipynb](notebooks/train.ipynb) |
| `06-Inference` | greedy and temperature decoding, encode once and decode in a loop | [inference.ipynb](notebooks/inference.ipynb) |

The notebooks print every intermediate tensor on tiny sizes, in the order of the code, so they are the best place to start.

## Project structure

```
├── tokenizer.py        # EnglishTokenizer and ArabicTokenizer (character level)
├── data_prep.py        # TranslationDataset, collate_fn (padding and masks), get_dataloaders
├── model.py            # Transformer: positional encoding, attention, blocks, encoder, decoder
├── train.py            # training loop, validation, checkpoints
├── inference.py        # generation loop, decoding strategies, command line
├── data/
│   └── translation.json   # the sentence pairs: [{"src": "...", "tgt": "..."}, ...]
├── notebooks/          # one notebook per step
├── assets/
│   └── architecture.png   # the diagram above
├── checkpoints/        # created by train.py (not tracked by git)
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/skandarchahbouni/transformer-seq2seq-translator.git
cd transformer-seq2seq-translator
pip install -r requirements.txt
```

Train (about 30 seconds on a CPU) then translate:

```bash
python train.py
python inference.py --text "I see a bird." --checkpoint checkpoints/epoch_030.pt
```

Each module also has a small self-check when run directly: `python tokenizer.py`, `python data_prep.py`, `python model.py`.

On a Windows console, set `PYTHONIOENCODING=utf-8` when running the scripts that print Arabic (`inference.py` already does it for its own output).

### Data

`data/translation.json` is a list of pairs, where `src` is the English sentence and `tgt` its Arabic translation. Only characters of the vocabularies are used. Pairs longer than the context length (32 tokens, including `<` and `>`) are **skipped**, never truncated, because a cut sentence is no longer a valid translation.

### Decoding

Two strategies are implemented in `inference.py`: **greedy** (argmax) and **temperature sampling**. Others, such as top-k / top-p sampling and **beam search** (the usual choice for translation), are described in the [inference notebook](notebooks/inference.ipynb) but not implemented.

## Results and limitations

With 166 training pairs, the model learns the training set quickly and then overfits: the validation loss stops improving after about 15 epochs, which is why training runs for 30. The translations are rough. For example, "Do not go." gives "لا تتتق" for the target "لا تذهب": Arabic-looking words, sometimes close to the target, far from fluent. More data is the way to improve this, along with a subword tokenizer, a learning-rate warmup and beam search.

Other limits: one sentence at a time at inference (no batching, no KV cache), and a character-level tokenizer limited to the characters of the vocabularies.

## References

- A. Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762), 2017.
