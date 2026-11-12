import torch
import torch.nn as nn

from tokenizer import EnglishTokenizer, ArabicTokenizer

# SKELETON: the architecture of "Attention Is All You Need" (encoder-decoder Transformer).
# The flow and the shapes are real; LayerNorm, MultiHeadAttention and FeedForward are
# placeholders (TODO) that just return their input, so that every shape can be checked.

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


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        # TODO: scale (gamma) and shift (beta) parameters

    def forward(self, x):
        # x: (batch, seq_len, emb_dim)
        # TODO: normalize over the last dimension
        return x  # (batch, seq_len, emb_dim)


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
        self.causal = causal
        # TODO: W_q, W_k, W_v, out_proj, dropout

    def forward(self, q, k, v, mask=None):
        # q: (batch, Tq, emb_dim); k, v: (batch, Tk, emb_dim)
        # mask: (batch, Tk), True = real token, False = padding
        # TODO: scores = q @ k^T / sqrt(head_dim)             (batch, n_heads, Tq, Tk)
        #       if self.causal: also hide the future (upper triangle, needs Tq == Tk)
        #       hide the padded keys with mask, softmax, weights @ v, merge heads
        return q  # (batch, Tq, emb_dim): same shape as the queries, whatever Tk is


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # TODO: Linear(emb_dim, ff_mult * emb_dim), activation, Linear(ff_mult * emb_dim, emb_dim)

    def forward(self, x):
        # x: (batch, seq_len, emb_dim)
        return x  # (batch, seq_len, emb_dim)


class EncoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.att = MultiHeadAttention(cfg, causal=False)  # standard self-attention
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.ff = FeedForward(cfg)
        self.drop = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, src_mask):
        # x: (batch, Ts, emb_dim); src_mask: (batch, Ts)
        h = self.norm1(x)
        x = x + self.drop(self.att(q=h, k=h, v=h, mask=src_mask))  # self-attention  (batch, Ts, emb_dim)
        x = x + self.drop(self.ff(self.norm2(x)))  # (batch, Ts, emb_dim)
        return x  # (batch, Ts, emb_dim)


class DecoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.self_att = MultiHeadAttention(cfg, causal=True)  # causal (masked) self-attention
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.cross_att = MultiHeadAttention(cfg, causal=False)  # cross-attention: attends to the encoder output
        self.norm3 = LayerNorm(cfg["emb_dim"])
        self.ff = FeedForward(cfg)
        self.drop = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, enc_out, src_mask, tgt_mask):
        # x: (batch, Tt, emb_dim); enc_out: (batch, Ts, emb_dim)
        # src_mask: (batch, Ts); tgt_mask: (batch, Tt)
        h = self.norm1(x)
        x = x + self.drop(self.self_att(q=h, k=h, v=h, mask=tgt_mask))  # (batch, Tt, emb_dim)
        # cross-attention: queries come from the decoder, keys and values from the encoder
        x = x + self.drop(self.cross_att(q=self.norm2(x), k=enc_out, v=enc_out, mask=src_mask))  # (batch, Tt, emb_dim)
        x = x + self.drop(self.ff(self.norm3(x)))  # (batch, Tt, emb_dim)
        return x  # (batch, Tt, emb_dim)


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.blocks = nn.ModuleList([EncoderBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])

    def forward(self, x, src_mask):
        # x: (batch, Ts, emb_dim) embedded source (token + position)
        for block in self.blocks:
            x = block(x, src_mask)  # (batch, Ts, emb_dim)
        return self.final_norm(x)  # enc_out: (batch, Ts, emb_dim)


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.blocks = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])

    def forward(self, x, enc_out, src_mask, tgt_mask):
        # x: (batch, Tt, emb_dim) embedded target (token + position)
        for block in self.blocks:
            x = block(x, enc_out, src_mask, tgt_mask)  # (batch, Tt, emb_dim)
        return self.final_norm(x)  # (batch, Tt, emb_dim)


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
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
        # positions: one table per side, since the two context lengths can differ
        self.src_pos_emb = nn.Embedding(cfg["src_context_length"], cfg["emb_dim"])
        self.tgt_pos_emb = nn.Embedding(cfg["tgt_context_length"], cfg["emb_dim"])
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
        Ts = src_input.shape[1]
        tok = self.src_tok_emb(src_input)  # (batch, Ts, emb_dim)
        pos = self.src_pos_emb(torch.arange(Ts, device=src_input.device))  # (Ts, emb_dim)
        x = self.drop(tok + pos)  # (batch, Ts, emb_dim)
        return self.encoder(x, src_mask)  # enc_out: (batch, Ts, emb_dim)

    def decode(self, tgt_input, enc_out, src_mask, tgt_mask):
        # tgt_input: (batch, Tt) Arabic ids (starts with BOS); enc_out: (batch, Ts, emb_dim)
        Tt = tgt_input.shape[1]
        tok = self.tgt_tok_emb(tgt_input)  # (batch, Tt, emb_dim)
        pos = self.tgt_pos_emb(torch.arange(Tt, device=tgt_input.device))  # (Tt, emb_dim)
        x = self.drop(tok + pos)  # (batch, Tt, emb_dim)
        x = self.decoder(x, enc_out, src_mask, tgt_mask)  # (batch, Tt, emb_dim)
        return self.out_head(x)  # logits: (batch, Tt, tgt_vocab_size)

    def forward(self, src_input, src_mask, tgt_input, tgt_mask):
        # TRAINING ONLY (see the note above encode): not used for inference
        # same order as the tensors returned by data_prep's collate_fn (tgt_output is only
        # used by the loss, it is not an input of the model)
        enc_out = self.encode(src_input, src_mask)  # (batch, Ts, emb_dim)
        return self.decode(tgt_input, enc_out, src_mask, tgt_mask)  # (batch, Tt, tgt_vocab_size)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Transformer(CONFIG).to(device)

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
