import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from tokenizer import EnglishTokenizer, ArabicTokenizer

ROOT = Path(__file__).resolve().parent  # repo root

IGNORE_INDEX = -100  # target value skipped by F.cross_entropy(ignore_index=...)


class TranslationDataset(Dataset):
    """One item per (src, tgt) pair: (src_ids, tgt_in, tgt_out).

    Both sentences are wrapped with BOS and EOS: [BOS] + ids + [EOS].
    - Source (English): BOS/EOS are optional, the encoder reads the whole sentence at once
      and padding is handled by a mask. We include them anyway.
    - Target (Arabic): BOS/EOS are necessary because the decoder is autoregressive: BOS is the
      first token it receives to start generating, and EOS is what it must produce to stop.

    tgt_in is the target without its last token (starts with BOS), tgt_out is the target
    without its first token (ends with EOS): tgt_out is tgt_in shifted by one.

    Each language has its own context length (BOS and EOS included). We do NOT truncate a
    sentence that exceeds it: a truncated sentence is no longer a valid translation of its
    pair (the meaning is cut and the EOS is lost), so it would teach the model wrong things.
    Such pairs are simply ignored.
    Items have variable length: padding happens per batch in `make_collate_fn`."""

    def __init__(self, pairs, src_tokenizer, tgt_tokenizer, src_context_length, tgt_context_length):
        self.items = []
        skipped = 0
        for pair in pairs:
            src = [src_tokenizer.bos_id] + src_tokenizer.encode(pair["src"]) + [src_tokenizer.eos_id]
            tgt = [tgt_tokenizer.bos_id] + tgt_tokenizer.encode(pair["tgt"]) + [tgt_tokenizer.eos_id]
            if len(src) > src_context_length or len(tgt) > tgt_context_length:  # doesn't fit: ignore
                skipped += 1
                continue
            src = torch.tensor(src, dtype=torch.long)
            tgt = torch.tensor(tgt, dtype=torch.long)
            self.items.append((src, tgt[:-1], tgt[1:]))
        if skipped:
            print(f"[data] skipped {skipped} pairs longer than the context length ({src_context_length}/{tgt_context_length})")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate_fn(src_pad_id, tgt_pad_id):
    """Right-pad a batch: the sources to the longest source, the targets to the longest target.
    Returns:
      src_input  (B, Ts) padded with src_pad_id
      src_mask   (B, Ts) True for real tokens, False for padding
      tgt_input  (B, Tt) padded with tgt_pad_id (starts with BOS)
      tgt_output (B, Tt) shifted by one, padded with IGNORE_INDEX (ends with EOS)
      tgt_mask   (B, Tt) True for real tokens, False for padding
    These are padding masks only: the causal mask of the decoder is built in the model."""

    def collate(batch):
        srcs, tgt_ins, tgt_outs = zip(*batch)
        Ts = max(len(s) for s in srcs)
        Tt = max(len(t) for t in tgt_ins)
        src_input = torch.full((len(batch), Ts), src_pad_id, dtype=torch.long)
        tgt_input = torch.full((len(batch), Tt), tgt_pad_id, dtype=torch.long)
        tgt_output = torch.full((len(batch), Tt), IGNORE_INDEX, dtype=torch.long)
        for i, (s, ti, to) in enumerate(zip(srcs, tgt_ins, tgt_outs)):
            src_input[i, : len(s)] = s
            tgt_input[i, : len(ti)] = ti
            tgt_output[i, : len(to)] = to
        return src_input, src_input != src_pad_id, tgt_input, tgt_output, tgt_input != tgt_pad_id

    return collate


def get_dataloaders(
    json_path,
    src_tokenizer,
    tgt_tokenizer,
    src_context_length=32,
    tgt_context_length=32,
    batch_size=8,
    val_frac=0.1,
):
    """Train / val loaders. The last `val_frac` of the pairs is used for validation."""
    with open(json_path, encoding="utf-8") as f:
        pairs = json.load(f)
    n_val = max(1, int(len(pairs) * val_frac))
    collate = make_collate_fn(src_tokenizer.pad_id, tgt_tokenizer.pad_id)
    args = (src_tokenizer, tgt_tokenizer, src_context_length, tgt_context_length)
    train = TranslationDataset(pairs[:-n_val], *args)
    val = TranslationDataset(pairs[-n_val:], *args)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, collate_fn=collate),
        DataLoader(val, batch_size=batch_size, shuffle=False, collate_fn=collate),
    )


if __name__ == "__main__":
    en, ar = EnglishTokenizer(), ArabicTokenizer()
    train_loader, val_loader = get_dataloaders(ROOT / "data" / "translation.json", en, ar, batch_size=4)
    print(f"train pairs: {len(train_loader.dataset)} | val pairs: {len(val_loader.dataset)}")

    src_input, src_mask, tgt_input, tgt_output, tgt_mask = next(iter(train_loader))
    for name, t in [("src_input", src_input), ("src_mask", src_mask), ("tgt_input", tgt_input),
                    ("tgt_output", tgt_output), ("tgt_mask", tgt_mask)]:
        print(f"{name:11}", tuple(t.shape), t.dtype)

    print("src_input[0] :", repr(en.decode(src_input[0].tolist(), skip_special=False)))
    print("tgt_input[0] :", repr(ar.decode(tgt_input[0].tolist(), skip_special=False)))
    print("tgt_output[0]:", [t for t in tgt_output[0].tolist()])
    print("tgt_mask[0]  :", tgt_mask[0].tolist())

    # checks
    assert (tgt_input[:, 0] == ar.bos_id).all() and (src_input[:, 0] == en.bos_id).all()
    for i in range(len(tgt_input)):
        n = int(tgt_mask[i].sum())  # number of real tokens
        assert tgt_output[i, n - 1] == ar.eos_id  # the last real target token is EOS
        assert torch.equal(tgt_output[i, : n - 1], tgt_input[i, 1:n])  # shifted by one
        assert (tgt_output[i, n:] == IGNORE_INDEX).all()  # padding is ignored by the loss
        assert src_input[i, int(src_mask[i].sum()) - 1] == en.eos_id
    assert src_input.shape[1] <= 32 and tgt_input.shape[1] <= 32
    print("ok")
