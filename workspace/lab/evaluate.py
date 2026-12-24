"""How a model is scored. Every comparison in this project rests on this file.

Do not change it in the same piece of work as the method you are testing:
`ptk guard` pins it, so that a claim made with a changed evaluation is caught.

The loss is the mean cross-entropy in nats per token, over every token of the
split that has at least one token of context, in fixed windows that do not
depend on any seed. Lower is better. It is comparable between runs only when
they share the tokenizer: a different tokenizer changes what a token is.
`bits_per_byte` is the same total divided by the size of the text, so it is
comparable across tokenizers, and it is the number to compare methods on.
"""
import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate(model, ids, n_bytes, max_tokens=None):
    """{"loss", "ppl", "bits_per_byte", "tokens"} for a model on a split's ids.

    ids: 1-D LongTensor of the text to score. n_bytes: the UTF-8 length of that
    text. Every token after the first is scored. To score less, cut the text
    before tokenizing it (lab.data.prefix), so that every tokenizer scores the
    same text; max_tokens cuts by tokens instead and is only right when the
    tokenizer is the same in everything being compared.
    """
    if len(ids) < 2:
        raise ValueError("nothing to score: the text is %d token(s) long" % len(ids))
    was_training = model.training
    model.eval()
    context = model.config.context
    whole = len(ids) - 1
    if max_tokens is not None:
        ids = ids[: max_tokens + 1]
    total, count = 0.0, 0
    # Windows of context + 1 ids that overlap by one: each id but the first is a target exactly once.
    starts = range(0, len(ids) - 1, context)
    for first in range(0, len(starts), 64):
        batch = [ids[s : s + context + 1] for s in starts[first : first + 64]]
        full = [w for w in batch if len(w) == context + 1]
        for group in ([torch.stack(full)] if full else []) + [w[None] for w in batch if len(w) != context + 1]:
            logits = model(group[:, :-1])
            total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), group[:, 1:].reshape(-1),
                                     reduction="sum").item()
            count += group[:, 1:].numel()
    if was_training:
        model.train()
    loss = total / count
    scored_share = count / (whole + 1)            # of the text's bytes, the share that was scored
    return {"loss": loss, "ppl": math.exp(min(loss, 50.0)),
            "bits_per_byte": total / math.log(2) / max(1.0, n_bytes * scored_share), "tokens": count}
