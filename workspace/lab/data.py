"""The corpus: where the text comes from and how it is split.

Two sources. With no --data, a synthetic language is generated on the spot: no
download and no licence, and small models learn it in a minute on a laptop CPU,
with enough structure (agreement across a clause, brackets that must close,
sums that must be right) for a better method to show up as a lower loss. With
--data FILE, the documents of your own text file, separated by blank lines.

The split is by document and depends only on the corpus, never on the training
seed: every run sees the same train, validation and test documents. Do not
change that, or losses stop being comparable between runs.
"""
import hashlib
import random

DATA_SEED = 20261224          # fixes the synthetic corpus; not the training seed
SPLITS = ("train", "val", "test")

_NOUNS = [("cat", "cats"), ("model", "models"), ("river", "rivers"), ("token", "tokens"), ("child", "children"),
          ("engine", "engines"), ("bird", "birds"), ("layer", "layers"), ("stone", "stones"), ("signal", "signals")]
_VERBS = [("sees", "see"), ("follows", "follow"), ("moves", "move"), ("holds", "hold"), ("finds", "find"),
          ("needs", "need"), ("draws", "draw"), ("turns", "turn")]
_ADJECTIVES = ["small", "old", "quiet", "bright", "slow", "narrow", "green", "heavy"]
_PLACES = ["near the hill", "under the bridge", "in the north", "by the gate", "at night", "after the rain"]
_OPEN, _CLOSE = "([{<", ")]}>"


def _noun_phrase(rng, plural):
    words = ["the"]
    if rng.random() < 0.5:
        words.append(rng.choice(_ADJECTIVES))
    words.append(rng.choice(_NOUNS)[plural])
    return words


def _sentence(rng):
    kind = rng.random()
    if kind < 0.55:
        # The verb agrees with the subject, however long the clause between them is.
        plural = rng.random() < 0.5
        words = _noun_phrase(rng, plural)
        while rng.random() < 0.4:
            words += ["that", rng.choice(_VERBS)[plural]] + _noun_phrase(rng, rng.random() < 0.5)
        words += [rng.choice(_VERBS)[plural]] + _noun_phrase(rng, rng.random() < 0.5)
        if rng.random() < 0.5:
            words += rng.choice(_PLACES).split()
        return " ".join(words) + "."
    if kind < 0.8:
        # Every bracket closes, in order, around short words.
        stack, out = [], []
        for _ in range(rng.randrange(4, 14)):
            if stack and (len(stack) >= 4 or rng.random() < 0.45):
                out.append(_CLOSE[stack.pop()])
            else:
                stack.append(rng.randrange(len(_OPEN)))
                out.append(_OPEN[stack[-1]] + rng.choice(_ADJECTIVES)[:3])
        out += [_CLOSE[n] for n in reversed(stack)]
        return " ".join(out) + " ."
    # A sum that is right.
    a, b = rng.randrange(100), rng.randrange(100)
    if rng.random() < 0.5:
        return "%d + %d = %d." % (a, b, a + b)
    return "%d - %d = %d." % (a + b, a, b)


def synthetic_documents(n_documents=3000, seed=DATA_SEED):
    """Documents of the synthetic language, the same list for the same arguments."""
    rng = random.Random(seed)
    return [" ".join(_sentence(rng) for _ in range(rng.randrange(3, 12))) for _ in range(n_documents)]


def read_documents(path):
    """The documents of a text file: runs of lines separated by blank lines."""
    with open(path, encoding="utf-8") as handle:
        blocks = handle.read().split("\n\n")
    documents = [block.strip() for block in blocks if block.strip()]
    if len(documents) < 20:
        raise ValueError("%s holds %d documents; at least 20 are needed to split it. "
                         "Separate documents with blank lines." % (path, len(documents)))
    return documents


def split_of(document):
    """Which split a document belongs to: a function of its text alone.

    Equal documents land in the same split, so a duplicate can never sit on both
    sides. About 90% train, 5% validation, 5% test.
    """
    bucket = int.from_bytes(hashlib.sha256(document.encode("utf-8")).digest()[:4], "big") % 100
    return "train" if bucket < 90 else ("val" if bucket < 95 else "test")


def load(path=None, n_documents=3000):
    """{"train": [...], "val": [...], "test": [...]}: lists of document strings."""
    documents = read_documents(path) if path else synthetic_documents(n_documents)
    splits = {name: [] for name in SPLITS}
    for document in documents:
        splits[split_of(document)].append(document)
    for name in SPLITS:
        if not splits[name]:
            raise ValueError("the %s split is empty: the corpus is too small" % name)
    return splits
