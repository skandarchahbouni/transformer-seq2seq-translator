import math

import torch
import torch.nn as nn

from tokenizer import EnglishTokenizer, ArabicTokenizer

# The encoder-decoder Transformer of "Attention Is All You Need".
# Like the paper: sinusoidal positional encoding, post-norm blocks (x = norm(x + sublayer(x)))
# and ReLU in the feed-forward. (The gpt-2 code of this repo uses pre-norm and GELU instead.)

# NOTE: src and tgt vocab sizes are independent and in general DIFFERENT. They are both 74 here
# only by coincidence: English = 1 UNK + 52 letters + 10 digits + 2 (space, newline) + 6 punctuation
# + 3 specials = 74, Arabic = 1 UNK + 42 letters + 10 Arabic-Indic digits + 10 ASCII digits
# + 2 + 6 punctuation + 3 specials = 74. That is why they are two separate keys, read from each
# tokenizer, and why src_tok_emb uses src_vocab_size while tgt_tok_emb and out_head use tgt_vocab_size.
CONFIG = {
    "src_vocab_size": EnglishTokenizer().vocab_size,  # 74 (incl. PAD, BOS, EOS)
    "tgt_vocab_size": ArabicTokenizer().vocab_size,  # 74 (incl. PAD, BOS, EOS)
    "src_context_length": 32,  # max source length (BOS and EOS included)
    "tgt_context_length": 32,  # max target length (BOS and EOS included)
    "emb_dim": 64,  # embedding dimension, the SAME for both languages
    "n_heads": 4,  # attention heads
    "n_layers": 2,  # number of encoder blocks = number of decoder blocks
    "ff_mult": 4,  # feed-forward hidden size = ff_mult * emb_dim
    "drop_rate": 0.1,  # dropout probability
}


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding: a FIXED (not learned) vector per position.
        pe[pos, 2i]   = sin(pos / 10000^(2i / emb_dim))
        pe[pos, 2i+1] = cos(pos / 10000^(2i / emb_dim))
    Each pair of columns is a wave of its own frequency (fast for the first columns, slow for the
    last ones), so every position gets a unique pattern. There is no parameter to train."""

    def __init__(self, emb_dim, max_len):
        super().__init__()
        assert emb_dim % 2 == 0, "emb_dim must be even (pairs of sin / cos)"
        position = torch.arange(max_len).unsqueeze(1)  # (max_len, 1)
        # 1 / 10000^(2i / emb_dim), computed in log space for numerical stability
        div_term = torch.exp(torch.arange(0, emb_dim, 2) * (-math.log(10000.0) / emb_dim))  # (emb_dim / 2,)
        angles = position * div_term  # (max_len, emb_dim / 2)
        pe = torch.zeros(max_len, emb_dim)
        pe[:, 0::2] = torch.sin(angles)  # even columns
        pe[:, 1::2] = torch.cos(angles)  # odd columns
        # a buffer, not a parameter: saved in the state dict and moved by .to(device), never trained
        self.register_buffer("pe", pe)  # (max_len, emb_dim)

    def forward(self, x):
        # x: (batch, seq_len, emb_dim)
        return x + self.pe[: x.shape[1]]  # (seq_len, emb_dim) is broadcast over the batch


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))  # gamma, (emb_dim,)
        self.shift = nn.Parameter(torch.zeros(emb_dim))  # beta, (emb_dim,)

    def forward(self, x):
        # x: (batch, seq_len, emb_dim)
        mean = x.mean(dim=-1, keepdim=True)  # (batch, seq_len, 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # (batch, seq_len, 1)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)  # (batch, seq_len, emb_dim)
        return self.scale * x_norm + self.shift  # (batch, seq_len, emb_dim)


class MultiHeadAttention(nn.Module):
    """One class for the three kinds of attention of the Transformer.

    Two independent choices:
    - self vs cross: NO argument, it depends on what is passed to forward().
        self-attention:   att(q=h, k=h, v=h, mask=mask)                  (q, k, v come from the same sequence)
        cross-attention:  att(q=h, k=enc_out, v=enc_out, mask=mask)      (q from the decoder, k and v from the encoder)
    - causal or not: fixed per layer, so it is a constructor argument `causal`.
        causal=True only for the decoder self-attention (a target position cannot see the next ones).

    | where                          | q, k, v                 | causal | mask passed to forward |
    |--------------------------------|-------------------------|--------|------------------------|
    | encoder self-attention         | src, src, src           | False  | src_mask               |
    | decoder masked self-attention  | tgt, tgt, tgt           | True   | tgt_mask               |
    | decoder cross-attention        | tgt, enc_out, enc_out   | False  | src_mask               |

    `mask` is always the PADDING mask of the keys (the sequence k and v come from).
    """

    def __init__(self, cfg, causal=False):
        super().__init__()
        emb_dim = cfg["emb_dim"]
        assert emb_dim % cfg["n_heads"] == 0, "emb_dim must be divisible by n_heads"
        self.n_heads = cfg["n_heads"]
        self.head_dim = emb_dim // cfg["n_heads"]
        self.causal = causal

        self.W_q = nn.Linear(emb_dim, emb_dim)
        self.W_k = nn.Linear(emb_dim, emb_dim)
        self.W_v = nn.Linear(emb_dim, emb_dim)
        self.out_proj = nn.Linear(emb_dim, emb_dim)
        self.drop = nn.Dropout(cfg["drop_rate"])

        if causal:
            # upper-triangular mask: True where a token would attend to the future.
            # Only the decoder self-attention is causal, so its length is the target context length.
            T = cfg["tgt_context_length"]
            self.register_buffer("causal_mask", torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1))

    def forward(self, q, k, v, mask=None):
        # q: (batch, Tq, emb_dim); k, v: (batch, Tk, emb_dim)
        # mask: (batch, Tk), True = real token, False = padding
        B, Tq, _ = q.shape
        Tk = k.shape[1]

        # project, then split heads -> (batch, n_heads, T, head_dim)
        q = self.W_q(q).view(B, Tq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(k).view(B, Tk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(v).view(B, Tk, self.n_heads, self.head_dim).transpose(1, 2)

        # scores -> (batch, n_heads, Tq, Tk): how much each query position looks at each key position
        scores = q @ k.transpose(2, 3) / self.head_dim**0.5
        if self.causal:
            assert Tq == Tk, "causal attention is a self-attention: Tq == Tk"
            scores = scores.masked_fill(self.causal_mask[:Tq, :Tk], float("-inf"))
        if mask is not None:
            # no query attends to padded keys. A row is never fully masked: with right padding,
            # position 0 is a real token (BOS) in every sequence and is visible to every query
            # (also with the causal mask), so softmax never gets a row of -inf (no NaN).
            scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
        weights = self.drop(torch.softmax(scores, dim=-1))  # (batch, n_heads, Tq, Tk)

        # weighted sum of values, then merge heads -> (batch, Tq, emb_dim)
        out = (weights @ v).transpose(1, 2).contiguous().view(B, Tq, -1)
        return self.out_proj(out)  # (batch, Tq, emb_dim): same shape as the queries, whatever Tk is


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden = cfg["ff_mult"] * cfg["emb_dim"]
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], hidden),  # expand
            nn.ReLU(),  # the paper uses ReLU (gpt-2 used GELU)
            nn.Linear(hidden, cfg["emb_dim"]),  # project back
        )

    def forward(self, x):
        # x: (batch, seq_len, emb_dim)
        return self.layers(x)  # (batch, seq_len, emb_dim)


class EncoderBlock(nn.Module):
    # POST-norm, like the paper: x = norm(x + sublayer(x)). (gpt-2 uses pre-norm: x + sublayer(norm(x)))
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(cfg, causal=False)  # standard self-attention
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.ff = FeedForward(cfg)
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, src_mask):
        # x: (batch, Ts, emb_dim); src_mask: (batch, Ts)
        x = self.norm1(x + self.drop(self.att(q=x, k=x, v=x, mask=src_mask)))  # self-attention  (batch, Ts, emb_dim)
        x = self.norm2(x + self.drop(self.ff(x)))  # (batch, Ts, emb_dim)
        return x  # (batch, Ts, emb_dim)


class DecoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_att = MultiHeadAttention(cfg, causal=True)  # causal (masked) self-attention
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.cross_att = MultiHeadAttention(cfg, causal=False)  # cross-attention: attends to the encoder output
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.ff = FeedForward(cfg)
        self.norm3 = LayerNorm(cfg["emb_dim"])
        self.drop = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, enc_out, src_mask, tgt_mask):
        # x: (batch, Tt, emb_dim); enc_out: (batch, Ts, emb_dim)
        # src_mask: (batch, Ts); tgt_mask: (batch, Tt)
        x = self.norm1(x + self.drop(self.self_att(q=x, k=x, v=x, mask=tgt_mask)))  # (batch, Tt, emb_dim)
        # cross-attention: queries come from the decoder, keys and values from the encoder
        x = self.norm2(x + self.drop(self.cross_att(q=x, k=enc_out, v=enc_out, mask=src_mask)))  # (batch, Tt, emb_dim)
        x = self.norm3(x + self.drop(self.ff(x)))  # (batch, Tt, emb_dim)
        return x  # (batch, Tt, emb_dim)


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.blocks = nn.ModuleList([EncoderBlock(cfg) for _ in range(cfg["n_layers"])])

    def forward(self, x, src_mask):
        # x: (batch, Ts, emb_dim) embedded source (token + position)
        for block in self.blocks:
            x = block(x, src_mask)  # (batch, Ts, emb_dim); every block ends with a norm (post-norm)
        return x  # enc_out: (batch, Ts, emb_dim)


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.blocks = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg["n_layers"])])

    def forward(self, x, enc_out, src_mask, tgt_mask):
        # x: (batch, Tt, emb_dim) embedded target (token + position)
        for block in self.blocks:
            x = block(x, enc_out, src_mask, tgt_mask)  # (batch, Tt, emb_dim)
        return x  # (batch, Tt, emb_dim)


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.emb_dim = cfg["emb_dim"]
        # ONE TABLE OR TWO?
        # "Both languages map to the same embedding space" means here: the same emb_dim, so the
        # encoder output and the decoder states can be mixed by cross-attention. We use TWO
        # separate token tables, because our tokenizers are independent and their ids collide:
        # id 1 is "a" for English but an Arabic letter for Arabic (only a few ids coincide, by luck
        # of the layout: PAD, BOS, EOS, the ASCII digits and the space). With ONE table, different
        # characters would share the same vector.
        # If we wanted ONE shared table (like the paper, which used a joint BPE vocabulary),
        # every symbol of both languages must get a UNIQUE id: build a joint vocabulary (one
        # tokenizer on the union of the two character sets, one PAD/BOS/EOS), or keep the two
        # tokenizers and offset the Arabic ids by the English vocab size. Then:
        #   tok_emb = nn.Embedding(joint_vocab_size, emb_dim)   # used by encoder AND decoder
        #   out_head.weight = tok_emb.weight                     # optional weight tying
        # and tokenizer.py / data_prep.py / the loss (target ids only) must be adapted.
        self.src_tok_emb = nn.Embedding(cfg["src_vocab_size"], cfg["emb_dim"])
        self.tgt_tok_emb = nn.Embedding(cfg["tgt_vocab_size"], cfg["emb_dim"])
        # The embeddings are multiplied by sqrt(emb_dim) in encode/decode (as in the paper). For that
        # to make sense they must START small: std = 1/sqrt(emb_dim) (nn.Embedding's default is
        # std = 1), so that after the scaling they have a std of about 1, like the sin/cos values.
        for emb in (self.src_tok_emb, self.tgt_tok_emb):
            nn.init.normal_(emb.weight, mean=0.0, std=cfg["emb_dim"] ** -0.5)
        # positions: sinusoidal, fixed, no parameters, so one module is shared by the source and the
        # target (it only has to be long enough for the longest of the two context lengths)
        self.pos_enc = PositionalEncoding(cfg["emb_dim"], max(cfg["src_context_length"], cfg["tgt_context_length"]))
        self.drop = nn.Dropout(cfg["drop_rate"])
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["tgt_vocab_size"], bias=False)

    # TRAINING vs INFERENCE
    # - forward() is used for TRAINING only. The whole target is known (teacher forcing) and the
    #   causal mask lets all Tt positions be predicted in a single pass.
    # - At INFERENCE there is no target: the Arabic is generated token by token. We call encode()
    #   ONCE (the source never changes), then call decode() in a loop: start with tgt = [BOS],
    #   take the logits of the LAST position, pick the next token, append it, and stop on EOS or
    #   at tgt_context_length. Calling forward() in that loop would re-run the encoder at every
    #   step on the same source, which is wasted work. That is why encode and decode are separate.

    def encode(self, src_input, src_mask):
        # src_input: (batch, Ts) English ids; src_mask: (batch, Ts), True = real token
        # the embeddings (initialized with std 1/sqrt(emb_dim)) are scaled by sqrt(emb_dim), as in
        # the paper: their std is about 1, the same order as the positional encoding (in [-1, 1])
        tok = self.src_tok_emb(src_input) * self.emb_dim**0.5  # (batch, Ts, emb_dim)
        x = self.drop(self.pos_enc(tok))  # (batch, Ts, emb_dim)
        return self.encoder(x, src_mask)  # enc_out: (batch, Ts, emb_dim)

    def decode(self, tgt_input, enc_out, src_mask, tgt_mask):
        # tgt_input: (batch, Tt) Arabic ids (starts with BOS); enc_out: (batch, Ts, emb_dim)
        tok = self.tgt_tok_emb(tgt_input) * self.emb_dim**0.5  # (batch, Tt, emb_dim)
        x = self.drop(self.pos_enc(tok))  # (batch, Tt, emb_dim)
        x = self.decoder(x, enc_out, src_mask, tgt_mask)  # (batch, Tt, emb_dim)
        return self.out_head(x)  # logits: (batch, Tt, tgt_vocab_size)

    def forward(self, src_input, src_mask, tgt_input, tgt_mask):
        # TRAINING ONLY (see the note above encode): not used for inference
        # same order as the tensors returned by data_prep's collate_fn (tgt_output is only
        # used by the loss, it is not an input of the model)
        enc_out = self.encode(src_input, src_mask)  # (batch, Ts, emb_dim)
        return self.decode(tgt_input, enc_out, src_mask, tgt_mask)  # (batch, Tt, tgt_vocab_size)


if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Transformer(CONFIG).to(device)
    print("parameters:", sum(p.numel() for p in model.parameters()))

    # random tensors: batch=2, source length 8, target length 6
    B, Ts, Tt = 2, 8, 6
    src_input = torch.randint(0, CONFIG["src_vocab_size"], (B, Ts)).to(device)
    tgt_input = torch.randint(0, CONFIG["tgt_vocab_size"], (B, Tt)).to(device)
    src_mask = torch.ones(B, Ts, dtype=torch.bool).to(device)
    tgt_mask = torch.ones(B, Tt, dtype=torch.bool).to(device)

    enc_out = model.encode(src_input, src_mask)
    logits = model.decode(tgt_input, enc_out, src_mask, tgt_mask)
    print("src_input", tuple(src_input.shape), "-> enc_out", tuple(enc_out.shape))
    print("tgt_input", tuple(tgt_input.shape), "+ enc_out -> logits", tuple(logits.shape))
    assert enc_out.shape == (B, Ts, CONFIG["emb_dim"])
    assert logits.shape == (B, Tt, CONFIG["tgt_vocab_size"])
    assert model(src_input, src_mask, tgt_input, tgt_mask).shape == logits.shape

    # positional encoding: pe[0] = [sin(0), cos(0), ...] = [0, 1, 0, 1, ...], values in [-1, 1],
    # and it is a buffer (saved, moved to the device) and not a parameter (not trained)
    pe = model.pos_enc.pe
    assert torch.equal(pe[0].cpu(), torch.tensor([0.0, 1.0] * (CONFIG["emb_dim"] // 2)))
    assert pe.abs().max() <= 1
    assert "pos_enc.pe" in dict(model.named_buffers()) and "pos_enc.pe" not in dict(model.named_parameters())

    # the checks below need eval() mode: dropout would make two runs differ
    model.eval()
    with torch.no_grad():
        # causal: changing the target tokens from position t on does not change the logits before t
        t = 3
        tgt_other = tgt_input.clone()
        tgt_other[:, t:] = (tgt_other[:, t:] + 1) % CONFIG["tgt_vocab_size"]
        logits_other = model(src_input, src_mask, tgt_other, tgt_mask)
        logits_eval = model(src_input, src_mask, tgt_input, tgt_mask)
        assert torch.allclose(logits_eval[:, :t], logits_other[:, :t], atol=1e-5)
        assert not torch.allclose(logits_eval[:, t:], logits_other[:, t:], atol=1e-5)  # ...but the later ones do change

        # padding: the last 3 source positions are padding, whatever the tokens under it
        pad_src_mask = src_mask.clone()
        pad_src_mask[:, -3:] = False
        src_other = src_input.clone()
        src_other[:, -3:] = (src_other[:, -3:] + 1) % CONFIG["src_vocab_size"]
        enc_a = model.encode(src_input, pad_src_mask)
        enc_b = model.encode(src_other, pad_src_mask)
        assert torch.allclose(enc_a[:, :-3], enc_b[:, :-3], atol=1e-5)  # real positions are not affected
        out_a = model.decode(tgt_input, enc_a, pad_src_mask, tgt_mask)
        out_b = model.decode(tgt_input, enc_b, pad_src_mask, tgt_mask)
        assert torch.allclose(out_a, out_b, atol=1e-5)  # the logits do not depend on the padding
    print("pe, causal and padding checks: ok")

    # one real batch from the data pipeline (padded), no NaN
    from data_prep import ROOT, get_dataloaders

    train_loader, _ = get_dataloaders(ROOT / "data" / "translation.json", EnglishTokenizer(), ArabicTokenizer(), batch_size=4)
    src_input, src_mask, tgt_input, tgt_output, tgt_mask = (t.to(device) for t in next(iter(train_loader)))
    with torch.no_grad():
        logits = model(src_input, src_mask, tgt_input, tgt_mask)
    print("real batch: src", tuple(src_input.shape), "tgt", tuple(tgt_input.shape), "-> logits", tuple(logits.shape))
    assert logits.shape == (*tgt_output.shape, CONFIG["tgt_vocab_size"])  # one score per target token
    assert torch.isfinite(logits).all()  # no NaN: no attention row is fully masked
    print("ok")
