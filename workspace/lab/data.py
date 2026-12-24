"""The corpus: where the text comes from and how it is split.

Two sources. With no --data, a synthetic language is generated on the spot: no
download and no licence, and small models learn it in a minute on a laptop CPU,
with enough structure (agreement across a clause, brackets that must close,
sums that must be right) for a better method to show up as a lower loss. With
--data FILE, the documents of a text file: separated by blank lines, or by
lines holding only <|endoftext|> if the file has any (then blank lines are
ordinary text inside a document). `scripts/lab.sh data` downloads a few public corpora
in that form.

The split is by document and depends only on the corpus, never on the training
seed: every run sees the same train, validation and test documents. Do not
change that, or losses stop being comparable between runs.

For the synthetic language the validation and test documents are also the same
whatever --documents is: that setting sizes the training split only. With
--data, a different file is a different validation set, and a result on one
says nothing about the other.
"""
import hashlib
import random
import re

DATA_SEED = 20261224          # fixes the synthetic corpus; not the training seed
EVAL_DOCUMENTS = 3000         # validation and test come from the first this-many synthetic documents
MIN_DOCUMENTS = 100           # of a --data file: fewer leaves a split empty or too small to mean anything
END_OF_TEXT = "<|endoftext|>"   # a line of a --data file holding only this separates documents; then blank lines do not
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


def _has_end_of_text(path):
    """Whether any line of the file is END_OF_TEXT and nothing else."""
    marker = END_OF_TEXT.encode("ascii")
    with open(path, "rb") as handle:
        return any(marker in line and line.strip() == marker for line in handle)


def read_documents(path):
    """The documents of a text file.

    If any line of the file holds END_OF_TEXT and nothing else, such lines
    separate the documents and blank lines are ordinary text. Otherwise blank
    lines separate them. END_OF_TEXT inside a line is ordinary text either way,
    so a document that merely mentions it does not change how the file is read.

    Read a line at a time, so that a file of a gigabyte costs about its own
    size in memory and not several times that.
    """
    marked = _has_end_of_text(path)
    documents, lines, number = [], [], 0

    def close():
        document = "".join(lines).strip()
        if document:
            documents.append(document)
        del lines[:]

    try:
        with open(path, encoding="utf-8-sig", newline=None) as handle:       # no BOM, any line ending
            for line in handle:
                number += 1
                if marked:
                    close() if line.strip() == END_OF_TEXT else lines.append(line)
                elif lines and not line.strip(" \t\r\f\v\n"):
                    # A blank line (one holding only spaces or tabs is blank too) ends a document.
                    close() if lines[-1].endswith("\n") else lines.append(line)
                else:
                    lines.append(line)
        close()
    except UnicodeDecodeError:
        raise ValueError("%s is not UTF-8 text (soon after line %d): convert it first" % (path, number))
    if len(documents) < MIN_DOCUMENTS:
        raise ValueError(
            "%s holds %d documents; at least %d are needed to split it into train, validation and test. %s"
            % (path, len(documents), MIN_DOCUMENTS,
               "It has lines holding only %s, so those separate its documents and blank lines do not." % END_OF_TEXT
               if marked else "Separate documents with blank lines, or with lines holding only %s." % END_OF_TEXT))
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
    splits = {name: [] for name in SPLITS}
    if path:
        for document in read_documents(path):
            splits[split_of(document)].append(document)
    else:
        if n_documents < 1:
            raise ValueError("--documents must be at least 1")
        # Validation and test never depend on n_documents; training documents that hash
        # into those splits are dropped, so nothing can sit on both sides.
        for document in synthetic_documents(EVAL_DOCUMENTS):
            if split_of(document) != "train":
                splits[split_of(document)].append(document)
        splits["train"] = [d for d in synthetic_documents(n_documents) if split_of(d) == "train"]
    for name in SPLITS:
        if not splits[name]:
            raise ValueError("the %s split is empty: the corpus is too small" % name)
    return splits


def prefix(documents, max_bytes):
    """The leading documents whose text adds up to at most max_bytes (always at least one).

    Used to bound how much of a split is scored. The cut is made in the text,
    before any tokenizer, so runs with different tokenizers score the same text.
    """
    kept, total = [], 0
    for document in documents:
        total += len(document.encode("utf-8")) + 1
        if kept and total > max_bytes:
            break
        kept.append(document)
    return kept


def fingerprint(documents):
    """A short hash of a list of documents: equal for two runs that scored the same text."""
    digest = hashlib.sha256()
    for document in documents:
        digest.update(document.encode("utf-8") + b"\0")
    return digest.hexdigest()[:12]
