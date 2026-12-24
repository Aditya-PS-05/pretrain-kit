"""Train the model once and report how it did.

    python -m lab.train                       # the baseline: about a quarter of a minute on a laptop CPU
    python -m lab.train --seed 3 --lr 3e-3
    python -m lab.train --data my_corpus.txt --tokenizer bpe --vocab-size 1024 --steps 2000

Progress goes to standard error. The last line of standard output is one JSON
object with the results, which is what `ptk` records:

    {"val_bits_per_byte": 0.83, "val_loss": 0.57, "train_loss": 0.56, "steps": 400, "bytes_seen": 1638400, ...}

What the fields mean:

    val_bits_per_byte   the number to compare methods on: bits the model needs per byte of
                        validation text. Lower is better, whatever the tokenizer.
    val_loss            the same in nats per token; comparable only between runs that share a tokenizer
    train_loss          the finished model scored on training text, the same way as validation,
                        so train_loss against val_loss is the generalisation gap
    train_loss_running  the mean of the last 20 batch losses during training (dropout on, weights
                        still moving): a progress figure, not comparable with val_loss
    steps               optimizer steps taken
    bytes_seen          how much training text those steps read: the budget to hold equal
    tokens_seen         the same in tokens
    eval_set            a hash of the validation text: two runs are comparable only if it is equal
    train_split_bytes   how much training text the run could draw from (smaller with --train-bytes)
    platform, device, threads
                        where the run happened. The same seed gives slightly different numbers on
                        another platform (the lab's container is Linux), so compare runs made in one place

One seed fixes everything random in a run: the initial weights, the batches
and dropout. The corpus and its split do not depend on it. The same seed gives
the same numbers only on the same device with the same --threads: a different
thread count changes the order of additions, and the last digits with it.
"""
import argparse
import json
import json
import math
import platform
import sys
import time

import torch
import torch.nn.functional as F

from . import data as corpus
from . import tokenizer as tokenizers
from .evaluate import evaluate
from .model import LM, ModelConfig


def read_config(path, parser):
    """A JSON object of option names and values, checked against the parser's options."""
    try:
        with open(path, encoding="utf-8") as handle:
            given = json.load(handle)
    except (OSError, ValueError) as exc:
        parser.error("--config %s: %s" % (path, exc))
    if not isinstance(given, dict):
        parser.error("--config %s: expected a JSON object of options" % path)
    known = {action.dest: action for action in parser._actions}
    values = {}
    for key, value in given.items():
        name = key.lstrip("-").replace("-", "_")
        if name.startswith("_"):
            continue                                    # "_comment" and the like
        action = known.get(name)
        if action is None or name in ("config", "help"):
            parser.error("--config %s: there is no option --%s" % (path, key.lstrip("-")))
        if action.choices and value not in action.choices:
            parser.error("--config %s: %s must be one of %s" % (path, key, ", ".join(map(str, action.choices))))
        if isinstance(action, argparse.BooleanOptionalAction):
            if not isinstance(value, bool):
                parser.error("--config %s: %s must be true or false" % (path, key))
        elif action.type in (int, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or abs(value) > 1e300 or value != value:
                parser.error("--config %s: %s must be a number" % (path, key))
            if action.type is int and value != int(value):
                parser.error("--config %s: %s must be a whole number" % (path, key))
            value = action.type(value)
        elif not isinstance(value, str) or not value.strip():
            parser.error("--config %s: %s must be text, and not empty (leave it out for the default)" % (path, key))
        values[name] = value
    return values


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default=None,
                   help="a JSON file of options, such as configs/stories-laptop.json: {\"steps\": 2000, ...}. "
                        "Options given on the command line win over the file (--no-amp turns off an "
                        "\"amp\": true)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-2,
                   help="peak learning rate. The default was chosen by a sweep on this corpus and model "
                        "(3e-3 to 3e-2, three seeds each): 1e-2 and 1.5e-2 were best, 2e-2 diverged on some seeds")
    p.add_argument("--warmup", type=int, default=40, help="steps of linear warmup")
    p.add_argument("--schedule", choices=("cosine", "linear", "constant"), default="cosine")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0, help="0 turns clipping off")
    p.add_argument("--context", type=int, default=128)
    p.add_argument("--d-model", type=int, default=96)
    p.add_argument("--n-layer", type=int, default=3)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--positions", choices=("learned", "rotary"), default="learned",
                   help="how the model knows where a token is: a learned table, or rotary (relative) positions")
    p.add_argument("--data", default=None,
                   help="a text file of documents separated by blank lines (or by <|endoftext|> lines)")
    p.add_argument("--train-bytes", type=int, default=0,
                   help="train on at most this much of the training split's text (0: all of it). "
                        "Validation and test are not affected")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False,
                   help="train in 16-bit floats (bfloat16 autocast): several times faster on a recent GPU. "
                        "Scoring stays in 32-bit. A run with it and a run without are different methods")
    p.add_argument("--documents", type=int, default=3000,
                   help="size of the synthetic corpus the training split is taken from; "
                        "validation and test do not change with it")
    p.add_argument("--tokenizer", choices=("byte", "bpe"), default="byte")
    p.add_argument("--vocab-size", type=int, default=512, help="for --tokenizer bpe")
    p.add_argument("--eval-every", type=int, default=0, help="also report validation loss every N steps")
    p.add_argument("--max-seconds", type=float, default=0,
                   help="stop training after this long; 0 is no limit. The schedule still runs to --steps, so a "
                        "run stopped this way never finished its decay, and how far it got depends on the machine")
    p.add_argument("--eval-bytes", type=int, default=1_000_000,
                   help="score at most this much text of a split, cut at a document boundary")
    p.add_argument("--device", default="auto",
                   help="auto (a CUDA GPU if there is one, else the CPU), cpu, cuda or mps. Apple's mps is "
                        "never picked by auto: it does not repeat a seed exactly")
    p.add_argument("--threads", type=int, default=0, help="CPU threads; 0 leaves PyTorch's default")
    p.add_argument("--test", action=argparse.BooleanOptionalAction, default=False,
                   help="also score the test split: for a final result only")
    first, _ = p.parse_known_args(argv)
    if first.config:
        p.set_defaults(**read_config(first.config, p))
    args = p.parse_args(argv)
    for name, least in (("steps", 0), ("batch_size", 1), ("context", 1), ("warmup", 0), ("eval_every", 0),
                        ("eval_bytes", 1), ("threads", 0), ("train_bytes", 0)):
        if getattr(args, name) < least:
            p.error("--%s must be at least %d" % (name.replace("_", "-"), least))
    return args


def learning_rate(step, args):
    """The learning rate for a step, counted from 0."""
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    if args.schedule == "constant":
        return args.lr
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    if args.schedule == "linear":
        return args.lr * (1.0 - progress)
    return args.lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")      # mps is not picked by itself: it is not bit-reproducible


def make_optimizer(model, args):
    """AdamW, with weight decay on matrices only (not on biases, norms or embeddings' gains)."""
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    rest = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                              {"params": rest, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))


def run(args):
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    started = time.time()

    splits = corpus.load(args.data, args.documents)
    if args.train_bytes:
        splits["train"] = corpus.prefix(splits["train"], args.train_bytes)
    tokenizer = tokenizers.build(args.tokenizer, splits["train"], args.vocab_size)

    def encoded(documents):
        ids = tokenizers.encode_split(tokenizer, documents)
        # Kept as small integers (the training split can be gigabytes); widened a batch at a time.
        tensor = torch.frombuffer(ids, dtype=torch.int16 if ids.typecode == "h" else torch.int32)
        return tensor, sum(len(d.encode("utf-8")) + 1 for d in documents)

    train_ids, train_bytes = encoded(splits["train"])
    if len(train_ids) <= args.context + 1:
        raise SystemExit("the training split has %d tokens: too few for a context of %d"
                         % (len(train_ids), args.context))
    # What is scored: the start of each split, cut in the text so every tokenizer scores the same.
    scored = {name: corpus.prefix(splits[name], args.eval_bytes) for name in corpus.SPLITS}
    scored["train"] = corpus.prefix(splits["train"], sum(len(d.encode("utf-8")) + 1 for d in scored["val"]))

    def score(name):
        ids, n_bytes = encoded(scored[name])
        return evaluate(model, ids.long().to(device), n_bytes)

    model = LM(ModelConfig(vocab_size=tokenizer.vocab_size, context=args.context, d_model=args.d_model,
                           n_layer=args.n_layer, n_head=args.n_head, dropout=args.dropout,
                           positions=args.positions)).to(device)
    optimizer = make_optimizer(model, args)
    sampler = torch.Generator().manual_seed(args.seed)       # the batches, on the CPU whatever the device
    print("%d parameters, %d training tokens, vocabulary %d, %s"
          % (model.n_parameters(), len(train_ids), tokenizer.vocab_size, device), file=sys.stderr)

    model.train()
    recent, step, curve, stopped_early = [], 0, [], False
    train_started = time.time()
    for step in range(1, args.steps + 1):
        starts = torch.randint(0, len(train_ids) - args.context, (args.batch_size,), generator=sampler)
        batch = torch.stack([train_ids[s : s + args.context + 1] for s in starts]).long().to(device)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step - 1, args)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp):
            logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
        if not torch.isfinite(loss):
            raise SystemExit("the loss is %s at step %d: the run diverged" % (loss.item(), step))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        recent = (recent + [loss.item()])[-20:]
        if args.eval_every and step % args.eval_every == 0:
            eval_started = time.time()
            val = score("val")["loss"]
            train_started += time.time() - eval_started      # time spent scoring is not training time
            curve.append([step, round(val, 5)])
            print("step %d  train %.4f  val %.4f" % (step, sum(recent) / len(recent), val), file=sys.stderr)
        elif step % 50 == 0:
            print("step %d  train %.4f" % (step, sum(recent) / len(recent)), file=sys.stderr)
        if args.max_seconds and time.time() - train_started > args.max_seconds:
            print("stopped at step %d: --max-seconds" % step, file=sys.stderr)
            stopped_early = step < args.steps
            break
    train_seconds = time.time() - train_started

    val, train = score("val"), score("train")
    tokens_seen = step * args.batch_size * args.context
    result = {
        "val_bits_per_byte": round(val["bits_per_byte"], 6),
        "val_loss": round(val["loss"], 6),
        "train_loss": round(train["loss"], 6),
        "train_loss_running": round(sum(recent) / len(recent), 6) if recent else None,
        "steps": step,
        "tokens_seen": tokens_seen,
        "bytes_seen": round(tokens_seen * train_bytes / len(train_ids)),
        "train_split_bytes": train_bytes,
        "parameters": model.n_parameters(),
        "tokenizer": args.tokenizer if args.tokenizer == "byte" else "%s-%d" % (args.tokenizer, tokenizer.vocab_size),
        "eval_set": corpus.fingerprint(scored["val"]),
        "device": str(device),
        "platform": "%s-%s" % (platform.system().lower(), platform.machine().lower()),
        "threads": torch.get_num_threads(),
        "train_seconds": round(train_seconds, 2),
        "seconds": round(time.time() - started, 2),
        "seed": args.seed,
    }
    if args.amp:
        result["amp"] = "bfloat16"
    if stopped_early:
        result["stopped_early"] = True
    if curve:
        result["val_curve"] = curve
    if args.test:
        test = score("test")
        result["test_bits_per_byte"] = round(test["bits_per_byte"], 6)
        result["test_loss"] = round(test["loss"], 6)
    return result


def main(argv=None):
    result = run(parse(argv))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
