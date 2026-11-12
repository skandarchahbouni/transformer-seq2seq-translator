import string


class EnglishTokenizer:
    """Character-level tokenizer for the source language (English).

    Vocabulary: unknown token, letters, digits, space, newline, a few punctuation
    marks, then the special tokens PAD, BOS and EOS (always at the end, so the ids
    of the regular characters never change)."""

    UNK = "�"
    PAD = "#"  # padding
    BOS = "<"  # beginning of sequence
    EOS = ">"  # end of sequence; PAD, BOS and EOS must not appear in the raw data
    # Note: the source side (encoder) does not really need BOS/EOS: it reads the whole
    # sentence at once and padding is handled by a mask. They are in the vocabulary only
    # to keep the same API as ArabicTokenizer, where they are essential for the decoder
    # (BOS starts the generation, EOS tells when to stop). Use them optionally here.

    CHARS = string.ascii_letters + string.digits + " \n" + ",.?!'-"

    def __init__(self):
        chars = self.UNK + self.CHARS + self.PAD + self.BOS + self.EOS
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @property
    def pad_id(self):
        return self.stoi[self.PAD]

    @property
    def bos_id(self):
        return self.stoi[self.BOS]

    @property
    def eos_id(self):
        return self.stoi[self.EOS]

    @property
    def vocab_size(self):
        return len(self.stoi)

    def encode(self, text, add_bos=False, add_eos=False):
        """Convert a string to a list of token ids (unknown chars -> UNK)."""
        unk = self.stoi[self.UNK]
        ids = [self.stoi.get(ch, unk) for ch in text]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids, skip_special=True):
        """Convert a list of token ids back to a string.
        With skip_special=True, PAD, BOS and EOS are dropped."""
        special = {self.pad_id, self.bos_id, self.eos_id}
        return "".join(self.itos[i] for i in ids if not (skip_special and i in special))


class ArabicTokenizer:
    """Character-level tokenizer for the target language (Arabic).

    Same structure as EnglishTokenizer (duplicated on purpose, see the README), with
    the Arabic character set. Diacritics (tashkeel) are not in the vocabulary, so
    they are mapped to UNK."""

    UNK = "�"
    PAD = "#"
    BOS = "<"
    EOS = ">"

    # Arabic letters U+0621..U+064A (hamza, alef variants, teh marbuta, alef maksura, ...)
    LETTERS = "".join(chr(c) for c in range(0x0621, 0x064B))
    ARABIC_DIGITS = "".join(chr(c) for c in range(0x0660, 0x066A))  # ٠..٩
    CHARS = LETTERS + ARABIC_DIGITS + string.digits + " \n" + "،؛؟.!-"

    def __init__(self):
        chars = self.UNK + self.CHARS + self.PAD + self.BOS + self.EOS
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @property
    def pad_id(self):
        return self.stoi[self.PAD]

    @property
    def bos_id(self):
        return self.stoi[self.BOS]

    @property
    def eos_id(self):
        return self.stoi[self.EOS]

    @property
    def vocab_size(self):
        return len(self.stoi)

    def encode(self, text, add_bos=False, add_eos=False):
        """Convert a string to a list of token ids (unknown chars -> UNK)."""
        unk = self.stoi[self.UNK]
        ids = [self.stoi.get(ch, unk) for ch in text]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids, skip_special=True):
        """Convert a list of token ids back to a string.
        With skip_special=True, PAD, BOS and EOS are dropped."""
        special = {self.pad_id, self.bos_id, self.eos_id}
        return "".join(self.itos[i] for i in ids if not (skip_special and i in special))


if __name__ == "__main__":
    en, ar = EnglishTokenizer(), ArabicTokenizer()
    print("vocab sizes: en =", en.vocab_size, "| ar =", ar.vocab_size)

    s_en, s_ar = "How are you?", "كيف حالك؟"
    # BOS/EOS are optional for the source (encoder), so they are False here, but they are
    # required for the target (decoder): the autoregressive generation starts with BOS
    # and stops when it produces EOS.
    ids_en = en.encode(s_en, add_bos=False, add_eos=False)
    ids_ar = ar.encode(s_ar, add_bos=True, add_eos=True)
    print(ids_en, repr(en.decode(ids_en)))
    print(ids_ar, repr(ar.decode(ids_ar)))
    print(repr(ar.decode(ids_ar, skip_special=False)))

    assert en.decode(en.encode(s_en)) == s_en
    assert ar.decode(ar.encode(s_ar)) == s_ar
    assert en.encode("€") == [0] and ar.encode("َ") == [0]  # unknown -> UNK
    assert ids_ar[0] == ar.bos_id and ids_ar[-1] == ar.eos_id
    for t in (en, ar):
        assert (t.pad_id, t.bos_id, t.eos_id) == (t.vocab_size - 3, t.vocab_size - 2, t.vocab_size - 1)
    print("ok")
