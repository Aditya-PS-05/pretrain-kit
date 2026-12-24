"""Tokenizers. Bytes by default; byte-pair encoding when asked for.

Both map text to a list of integer ids and back. Id 0..255 are bytes. The
end-of-document id comes right after the last ordinary id.
"""
import array
import collections


class ByteTokenizer:
    def __init__(self):
        self.merges = []

    @property
    def eod(self):
        return 256 + len(self.merges)

    @property
    def vocab_size(self):
        return self.eod + 1

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        parts = []
        for token in ids:
            if token == self.eod:
                continue
            parts.append(self._bytes(token))
        return b"".join(parts).decode("utf-8", "replace")

    def _bytes(self, token):
        if not 0 <= token < 256 + len(self.merges):
            raise ValueError("unknown token id %r" % (token,))
        stack, out = [token], []
        while stack:
            current = stack.pop()
            if current < 256:
                out.append(current)
            else:
                left, right = self.merges[current - 256]
                stack += [right, left]
        return bytes(out)


class BPETokenizer(ByteTokenizer):
    """Byte-pair encoding trained on a sample of the training text.

    Training is the plain algorithm: count adjacent pairs, merge the most frequent
    (the smallest pair on a tie), repeat. It never merges across a document
    boundary. It is slow for large vocabularies; that is a place to do better.
    """

    def __init__(self, documents, vocab_size, sample_bytes=300_000):
        ByteTokenizer.__init__(self)
        if vocab_size < 257:
            raise ValueError("vocab_size counts the 256 bytes and the end-of-document id: at least 257")
        sequences, used = [], 0
        for document in documents:
            data = list(document.encode("utf-8"))
            sequences.append(data)
            used += len(data)
            if used >= sample_bytes:
                break
        while 256 + len(self.merges) + 1 < vocab_size:
            counts = collections.Counter()
            for sequence in sequences:
                counts.update(zip(sequence, sequence[1:]))
            if not counts:
                break
            best = min(counts, key=lambda pair: (-counts[pair], pair))
            if counts[best] < 2:
                break
            new = 256 + len(self.merges)
            self.merges.append(best)
            sequences = [_merge(sequence, best, new) for sequence in sequences]
        self._rank = {pair: n for n, pair in enumerate(self.merges)}

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            pair = min(zip(ids, ids[1:]), key=lambda p: self._rank.get(p, len(self._rank)))
            if pair not in self._rank:
                break
            ids = _merge(ids, pair, 256 + self._rank[pair])
        return ids


def _merge(ids, pair, new):
    out, n = [], 0
    while n < len(ids):
        if n + 1 < len(ids) and ids[n] == pair[0] and ids[n + 1] == pair[1]:
            out.append(new)
            n += 2
        else:
            out.append(ids[n])
            n += 1
    return out


def build(kind, train_documents, vocab_size=512):
    if kind == "byte":
        return ByteTokenizer()
    if kind == "bpe":
        return BPETokenizer(train_documents, vocab_size)
    raise ValueError("unknown tokenizer %r: use byte or bpe" % (kind,))


def encode_split(tokenizer, documents):
    """The ids of a split in one flat array: each document followed by the end-of-document id.

    A compact array (two bytes an id while the vocabulary allows), not a list:
    a list of a gigabyte of text does not fit in memory.
    """
    ids = array.array("h" if tokenizer.vocab_size <= 32767 else "i")
    for document in documents:
        ids.extend(tokenizer.encode(document))
        ids.append(tokenizer.eod)
    return ids
