---
name: architecture-porting
description: Implement a model component from a description, port weights between two implementations, or prove two implementations compute the same thing. Use for attention, positional encodings such as RoPE, normalisation layers, KV caches, state-dict key mapping, parameter counting, and any "outputs must match the reference" task.
---

# Implementing and porting model components

The goal is always the same: two pieces of code must produce the same numbers. Reading the code and judging it equivalent is not evidence. Run both on the same inputs and compare.

## The equivalence workflow

1. Use float64 and a fixed seed. Call `torch.set_num_threads(1)`.
2. Give both implementations identical weights, through a state-dict mapping loaded with `strict=True`. Strict loading reports every missing and unexpected key; fix them all.
3. Compare outputs on random inputs with `torch.testing.assert_close(a, b, rtol=0, atol=1e-10)`. In float32 expect agreement to about 1e-5.
4. If they differ, compare layer by layer from the input and find the first layer where they part. Fix that one, then repeat.
5. Vary the shapes: batch size 1 and more, sequence length 1, one head, an odd number of layers. Many bugs cancel at the default shape.

## Traps, in the order they usually bite

**Linear layers.** `nn.Linear(in, out).weight` has shape `(out, in)`. Older checkpoints often store the transpose, shape `(in, out)`, applied as `x @ W + b`. Porting needs `.t()` on every such matrix, and on none of the others.

**Fused projections.** A single matrix producing query, key and value must be split in the right order, weights and bias both. Check the order in the source model's forward pass, not its variable names.

**Head reshaping.** `(B, T, C)` becomes `(B, heads, T, C // heads)` by `view(B, T, heads, C // heads).transpose(1, 2)`. Reshaping straight to the final shape scrambles the data without raising an error.

**Attention scale.** Scores are divided by the square root of the head dimension, `C // heads`, not of `C`.

**Causal mask.** Position t may attend to positions up to and including t. Test causality directly: change the tokens after position t and check that outputs up to t do not move.

**Normalisation.** Pre-norm and post-norm blocks are different networks. `nn.LayerNorm` uses `eps=1e-5` unless told otherwise. On unit-variance inputs, a different epsilon (1e-6 or 1e-12, both common) shows up as differences of a few times 1e-6 on average and up to about 3e-5, more where the variance is small. That is far above float64 noise, so an equivalence check catches it.

**Activations.** `nn.GELU()` is the exact form. The tanh approximation differs from it by up to about 5e-4, enough to fail an equivalence check.

**Weight tying.** If the output head shares the embedding matrix, it is one tensor. Count it once, and port it once.

**Copies.** When building a new state dict, clone tensors. Returning views of the source lets a later in-place edit change both models.

## Rotary position embeddings

Pin down four things before comparing with a reference: which elements are paired (adjacent `(2i, 2i+1)` or split halves `(i, i + D/2)`), the frequencies (commonly `base ** (-2i / D)`), the rotation direction, and where positions start. Then check properties that do not depend on any reference:

- The norm of every vector is unchanged.
- Position 0 is the identity.
- The dot product of a rotated query at position m and a rotated key at position n depends only on `m - n`. Shift both positions by the same amount and it must not change.

## KV caches

The uncached forward pass is the specification. A cached path is correct when it gives the same logits for every way of splitting the sequence into chunks.

- The position of a new token is the number of tokens already cached, not zero.
- Append the new keys and values first, then attend, so a token can attend to itself.
- Each layer has its own cache entry.
- Concatenate along the time dimension. With shape `(B, heads, T, d)` that is dimension 2.
- Test one token at a time, a multi-token prompt followed by single tokens, batch sizes above 1, and more than one layer.

## Counting parameters

Derive the count per component and check it against `sum(p.numel() for p in model.parameters())` on several small configurations, with biases on and off and with tying on and off. Only then use the formula at sizes too large to build.
