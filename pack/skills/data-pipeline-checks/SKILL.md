---
name: data-pipeline-checks
description: Build or debug the data side of language-model training. Use for train and validation splits, leakage, deduplication, sequence packing, token shard loaders, shuffling, resuming a data stream, and computing loss or perplexity over a dataset.
---

# Data pipeline checks

A data bug does not crash. It gives a validation number that is too good, or a model trained on less data than you think. Test each property below directly instead of inspecting the code.

## Splits and leakage

- **Deduplicate before splitting.** If duplicates are removed afterwards, one copy can end up in each split. Normalise first (case, whitespace) so trivial variants count as duplicates.
- **Split by group, not by document.** Everything from one source (a repository, a book, a site) goes to the same side. Otherwise the model is validated on text adjacent to what it trained on.
- **Assign splits with a stable hash.** Python's built-in `hash()` is salted per process, so the split changes on every run. Use `hashlib.sha256` of the seed and the group key.
- **Check it.** Assert that the two splits share no group and no normalised text, that every surviving document is in exactly one split, and that two separate processes produce the same split.

## Deduplication

- Exact: hash the normalised text.
- Near: compare shingle sets (word n-grams) with Jaccard similarity. State the threshold and whether it is inclusive.
- Decide what a new document is compared against. The usual rule is greedy: against documents already kept, not against ones already dropped. The two rules give different results when A is near B, B is near C, but A is not near C.
- Very short documents need a rule of their own, since they have no n-grams.

## Packing and windows

- Append the end-of-text token after every document. Decide explicitly what happens to an empty document: dropped, or kept as a lone end-of-text token. Implementations differ here, so check the specification.
- An input window `x = t[i : i+T]` needs `y = t[i+1 : i+T+1]`, so it needs `T + 1` tokens. The last window of a shard is usually where this goes wrong.
- Decide what happens to the tail that does not fill a window or a batch, and whether a window may cross a shard or document boundary. Count the tokens in and the tokens out to confirm nothing else is lost.
- Check the token dtype against the vocabulary. Converting an array of ids with `.astype(np.uint16)` silently turns 70000 into 4464. NumPy 2 raises only for a plain Python int (`np.array([70000], dtype=np.uint16)`), so a quick test of that kind does not show the problem.

## Shuffling and resuming

- Derive each epoch's order from the seed and the epoch number, so it differs between epochs and repeats between runs.
- The loader's state is small: epoch, position within the epoch's order, offset within the shard. Save it with the checkpoint as plain numbers.
- Test resume by comparison: run one loader for N batches; run another for K batches, save, restore into a fresh loader, and continue. The two streams must be identical for several values of K, including exactly at an epoch boundary.

## Evaluation over a dataset

- Average the loss over tokens, not over batches. If the last batch is smaller, the mean of batch means is wrong: losses of 1, 1, 1 and 5 on batches of 4, 4, 4 and 1 tokens average 2.0 by batch and 1.31 by token.
- Every predicted token must be counted exactly once. Overlapping chunks count some twice; chunks cut without the extra target token drop one prediction at each boundary.
- Perplexity is `exp` of the mean per-token loss in nats.
- Accumulate sums in float64 and divide once at the end.
- Call `model.eval()` and wrap the loop in `torch.no_grad()`.
