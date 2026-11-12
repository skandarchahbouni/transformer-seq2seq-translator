import argparse
import sys

import torch

from model import CONFIG, Transformer
from tokenizer import EnglishTokenizer, ArabicTokenizer


# --- decoding strategies: each maps next-token logits (batch, vocab) -> ids (batch, 1) ---
def greedy(logits):
    """Pick the token with the highest probability (argmax)."""
    # logits: (batch, tgt_vocab_size)
    return torch.argmax(logits, dim=-1, keepdim=True)  # (batch, 1)


def temperature_sample(logits, temperature=1.0):
    """Sample from softmax(logits / temperature).
    T < 1 sharpens the distribution (-> greedy as T -> 0), T > 1 flattens it (more random)."""
    assert temperature > 0, "temperature must be > 0 (use greedy for the T -> 0 limit)"
    # logits: (batch, tgt_vocab_size)
    probs = torch.softmax(logits / temperature, dim=-1)  # (batch, tgt_vocab_size)
    return torch.multinomial(probs, num_samples=1)  # (batch, 1)


STRATEGIES = ["greedy", "temperature"]

# NOT implemented here (see the README for what they do): top-k sampling, top-p (nucleus) sampling and,
# above all, BEAM SEARCH, which is the usual choice for translation: instead of keeping a single
# translation like greedy does, it keeps the k best partial translations (by total log-probability)
# at every step and returns the best finished one.


@torch.no_grad()
def generate(model, src_ids, src_tokenizer, tgt_tokenizer, cfg, strategy="greedy", temperature=1.0, max_new_tokens=None):
    """Autoregressively generate the target ids for ONE source sentence (batch = 1).
    `src_ids` is a list of ids from src_tokenizer.encode (without BOS / EOS).
    Returns the target ids (1, T): starts with BOS, ends with EOS (unless the context limit was reached)."""
    model.eval()
    device = next(model.parameters()).device

    # source = [BOS] + ids + [EOS], like in the Dataset
    src = [src_tokenizer.bos_id] + list(src_ids) + [src_tokenizer.eos_id]
    if len(src) > cfg["src_context_length"]:
        # no truncation (same policy as data_prep.py): a cut sentence is no longer the sentence to translate
        raise ValueError(f"source too long: {len(src)} tokens (with BOS and EOS), the limit is {cfg['src_context_length']}")
    src_input = torch.tensor([src], device=device)  # (1, Ts)
    src_mask = torch.ones_like(src_input, dtype=torch.bool)  # (1, Ts): no padding with a single sentence

    # WHY NOT model.forward(...)? forward = encode + decode and needs the WHOLE target as input, which
    # only exists in training (teacher forcing). At inference the target is built one token at a time,
    # so forward would have to be called once per generated token, and every call would run the
    # ENCODER AGAIN on the same source, although its output (enc_out) never changes: wasted work that
    # grows with the source length and with the number of generated tokens.
    # So the encoder runs ONCE, here, and only the decoder is inside the loop.
    enc_out = model.encode(src_input, src_mask)  # (1, Ts, emb_dim)

    # Remaining inefficiency (not fixed here): each decode() call still recomputes the whole target
    # prefix, although the earlier positions do not change. A KV cache would keep the keys and values
    # of the positions already processed (and the cross-attention keys / values computed from
    # enc_out), so that each step only computes the new token.
    # TODO: batch > 1 needs padded sources (src_mask with False for the padding), and the rows
    # finish at different steps (an EOS per row), so the loop must keep track of the finished rows.
    max_new_tokens = max_new_tokens or cfg["tgt_context_length"] - 1
    tgt = torch.tensor([[tgt_tokenizer.bos_id]], device=device)  # (1, 1): the decoder starts with BOS
    for _ in range(max_new_tokens):
        tgt_mask = torch.ones_like(tgt, dtype=torch.bool)  # (1, t)
        logits = model.decode(tgt, enc_out, src_mask, tgt_mask)  # (1, t, tgt_vocab_size)
        logits = logits[:, -1, :]  # last position only: (1, tgt_vocab_size)
        if strategy == "greedy":
            next_id = greedy(logits)  # (1, 1)
        elif strategy == "temperature":
            next_id = temperature_sample(logits, temperature)  # (1, 1)
        else:
            raise ValueError(f"unknown strategy: {strategy}")
        tgt = torch.cat([tgt, next_id], dim=1)  # (1, t + 1)
        if next_id.item() == tgt_tokenizer.eos_id:  # the model says the sentence is finished
            break
    return tgt


def translate(model, text, src_tokenizer, tgt_tokenizer, cfg, strategy="greedy", temperature=1.0):
    """English text -> Arabic text."""
    ids = generate(model, src_tokenizer.encode(text), src_tokenizer, tgt_tokenizer, cfg, strategy, temperature)
    return tgt_tokenizer.decode(ids[0].tolist())  # BOS and EOS are dropped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="How are you?")
    parser.add_argument("--strategy", choices=STRATEGIES, default="greedy")
    parser.add_argument("--temperature", type=float, default=1.0, help="used by the temperature strategy")
    parser.add_argument("--checkpoint", default=None, help="path to a checkpoint saved by train.py")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.checkpoint:
        # checkpoints from train.py are dicts: weights under "model", plus the cfg used in training,
        # so the model matches what was trained
        ckpt = torch.load(args.checkpoint, map_location=device)
        cfg = ckpt["cfg"]
        model = Transformer(cfg).to(device)
        model.load_state_dict(ckpt["model"])
    else:
        print("[warning] no checkpoint given: using random weights, output will be gibberish")
        cfg = CONFIG
        model = Transformer(cfg).to(device)

    src_tokenizer, tgt_tokenizer = EnglishTokenizer(), ArabicTokenizer()
    out = translate(model, args.text, src_tokenizer, tgt_tokenizer, cfg, args.strategy, args.temperature)
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console codec can't print Arabic
    print(args.text, "->", out)


if __name__ == "__main__":
    main()
