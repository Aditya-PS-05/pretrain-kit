---
name: tokenizer-engineering
description: Implement, debug, speed up or validate a subword tokenizer. Use for BPE training, encoding and decoding, special-token handling, matching a reference tokenizer's output exactly, or making tokenizer training faster.
---

# Tokenizer engineering

Tokenizer bugs are silent: the model still trains, on slightly wrong ids. The only reliable check is exact agreement with a reference or a specification, on inputs chosen to hit the corners.

## Decisions a BPE implementation must pin down

Two implementations that differ in any of these produce different vocabularies. When matching a reference, find its answer to each before writing code.

- **Units.** Byte-level BPE starts from the UTF-8 bytes of the text, so the base vocabulary is ids 0 to 255. Character-level starts from code points.
- **Pair counting.** Whether overlapping occurrences count. In `[a, a, a]` the pair `(a, a)` appears twice if they do.
- **Replacement.** Normally left to right without overlap: `[a, a, a]` becomes `[X, a]`.
- **Tie-breaking.** When two pairs have the same count, which wins: the first seen, the smallest by id, or the smallest by byte string. This is the most common source of mismatches.
- **Pre-tokenisation.** If the text is first split into words (by a regex or on whitespace), merges never cross a word boundary and counts are taken over words times their frequency.
- **Stopping.** At a vocabulary size, or when no pair occurs more than once.

## Encoding and decoding

- Encoding applies merges in the order they were learned. Applying each merge in turn over the whole sequence gives the same result as repeatedly merging the lowest-ranked pair present.
- Decode by joining the bytes of all tokens and then decoding once. Decoding token by token breaks any character whose bytes are split across tokens: `"é"` becomes two replacement characters.
- Use `errors="replace"` when decoding model output; a model can emit a sequence that is not valid UTF-8.

## Special tokens

- Split the text on special tokens first, then encode each ordinary segment on its own. No merge may span a special token.
- Where one special token is a prefix of another, match the longest.
- Give special tokens ids outside the range the merges use.
- Decide what decoding does with an unknown id, and make it an error, not a silent skip.

## Tests that catch real bugs

- Round trip: `decode(encode(x)) == x` for any valid text, including empty text, whitespace runs, emoji and mixed scripts.
- Repeated characters: `"aaaa"` and `"aaaaa"`. These expose overlap and replacement mistakes.
- Many ties: a short text over a two-letter alphabet.
- Text unseen in training, including bytes that never occurred.
- Small cases worked by hand. Do not test an implementation only against a copy of itself.

## Making training fast

The simple trainer recounts every pair after every merge, which costs (number of merges) times (corpus size). A fast trainer updates only what a merge changes:

- Keep the count of every pair, and for each pair the positions where it occurs.
- When a pair is merged, only the pairs touching those positions change: the neighbour on each side loses one pair and gains one. Update those counts and nothing else.
- Find the best pair with a heap whose stale entries are skipped when popped, or with buckets by count.
- Store the sequence so that deleting a token is cheap: a linked list over an array, or mark-and-skip.
- Check it against the simple trainer on thousands of small random corpora before trusting it, with ties and long runs of one character. Tie-breaking must match exactly, so the heap key must include the tie-break rule.
