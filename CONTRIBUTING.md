# Contributing

## A task

Read [tasks/AUTHORING.md](tasks/AUTHORING.md) first; it is the whole contract. In short, a task is accepted when:

1. `python3 scripts/validate_tasks.py <task>` prints `OK`: the reference scores 1.0, and a do-nothing agent, every mutant and both cheats score 0.
2. A second correct solution, written differently from the reference, also scores 1.0 (`python3 scripts/try_solution.py <task> <folder>`). Tests must not demand one implementation.
3. Someone who has read only `instruction.md` can solve it. Have a person or a model try, and fix every sentence they had to guess at.
4. Someone has tried to score 1.0 without doing the work, with the tests' source in hand, and each attempt was graded, not argued about. Each one that worked becomes a mutant. This is for every task, not only hard ones: `SECURITY.md`, findings 12 and 13, show that such a pass found a passing shortfall in every one of 28 tasks that had already passed steps 1 to 3, including three whose builders had already run a review of their own. Have someone other than the task's author do it.

## Code and docs

Run `scripts/check_all.sh` before sending a change (build the judge image first; the README's Develop section has the command). The scripts and `ptk` support Python 3.9 and later and use only the standard library.

State in docs only what you ran or measured, with the number. If a run went wrong (a time-out, a sleeping laptop, a skipped step), say so next to the result.

## A result

See [results/README.md](results/README.md).

## Security

Report a way to pass a task without solving it, or to make a grader run agent code as root, privately to the maintainers before opening an issue. `SECURITY.md` lists what is known.
