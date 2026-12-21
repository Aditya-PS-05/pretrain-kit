---
name: training-loop-debugging
description: Find why a training run diverges, produces NaN or inf, stalls, or gives different results than expected. Use for loss blow-ups, hand-written loss functions, gradient accumulation, gradient clipping, learning-rate schedules, optimizer implementations and resuming from checkpoints.
---

# Debugging a training loop

Work from the first wrong number, not the last. A NaN at step 300 usually started as an inf or a huge value many steps earlier.

## Find where it first goes wrong

1. Log the loss every step and stop at the first non-finite value: `if not torch.isfinite(loss): break`.
2. At that step, check in order: the input batch, the logits, the loss, then each parameter's gradient norm.
3. If the loss is finite but the gradients are not, the fault is in the backward pass of some operation: a square root or log at zero, a division by a tiny number.
4. If everything is finite but growing, the learning rate is too high for this point in training, or gradients are accumulating.

## The usual causes

| Symptom | Cause | Fix |
|---|---|---|
| inf or NaN loss on confident predictions | `log(softmax(x))` written by hand: softmax rounds to 0, the log gives -inf | `F.cross_entropy(logits, targets)` or `log_softmax` |
| Loss grows steadily from step 1 | `optimizer.zero_grad()` missing, so gradients sum over steps | Clear gradients once per update |
| NaN straight after normalising inputs | Division by a standard deviation of zero (a constant feature) | Divide by `max(std, eps)` |
| Blow-up in the first few hundred steps | No warmup, or learning rate too high | Add warmup; lower the rate |
| Occasional spikes | A few batches with very large gradients | Clip the gradient norm |
| Overflow only in half precision | Values past the float16 range | Keep the loss and normalisation in float32 |

Check a hand-written loss against the built-in on both ordinary logits and extreme ones (magnitude 1e4). With logits `[1e4, 0, -1e4]` and target 1, the hand-written form gives inf where `F.cross_entropy` gives 10000.

## Gradient accumulation

To make K small batches equal one large batch under a mean-reduced loss:

- Divide each small batch's loss by K before `backward()`. Without this the gradient is K times too large.
- That holds only when every small batch contributes equally. If the loss is a mean over tokens and the small batches hold different numbers of real tokens (padding, packing, a short last batch), weight each by its token count over the total instead: `loss_i * n_i / sum(n)`. Dividing by K then over-weights the short batches.
- Clip once, on the accumulated gradient, just before the step. Clipping each small batch gives a different update.
- Call `optimizer.step()` once per K batches, then clear the gradients.
- Clear any gradients left from before the first small batch.

Test it: the parameters after one accumulated update must equal those after one large-batch update, to about 1e-10 in float64.

`torch.nn.utils.clip_grad_norm_` returns the norm from before clipping. Log that value; it shows how often clipping is active.

## Learning-rate schedules

- Fix the indexing first: is `step` the number of updates already done, or the index of the one about to happen? Off-by-one errors here give a learning rate of zero on the first update, or a schedule that never reaches its floor.
- Print the value at every boundary: 0, the last warmup step, the first step after warmup, the last step, and one past the end.
- The decay phase should run over `total_steps - warmup_steps`, not `total_steps`.
- On resume, the schedule must continue from the saved step. Restarting the warmup is a common, quiet bug.

## Optimizer details

- AdamW applies weight decay to the weights directly; Adam with `weight_decay` adds it to the gradient, where Adam's normalisation rescales it. They are not interchangeable. With a zero gradient, learning rate 0.1 and weight decay 0.1, one step takes a weight of 1.0 to 0.99 under AdamW and to 0.9 under Adam.
- When re-implementing an optimizer, match the library's trajectory numerically in float64 over 100 steps. Do not trust a formula from memory: the order of weight decay, bias correction and where epsilon is added all change the numbers. Use a large epsilon such as 1e-3 in one test so a misplaced epsilon shows.

## Confirm the fix

- Rerun the failing configuration to completion, on more than one seed.
- Check that the model can drive the loss near zero on a single repeated batch. If it cannot, something is still wrong.
- For any comparison in float64, set `torch.set_num_threads(1)` and a fixed seed so results repeat.
