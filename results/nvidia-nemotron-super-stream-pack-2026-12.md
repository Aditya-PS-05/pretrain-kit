# Nemotron 3.5 Super with the skills pack offered, four tasks, December 2026

A real Harbor run on 24 December 2026, 16:36 to 17:54 IST: `scripts/run_hosted.sh nvidia nvidia/nemotron-3.5-super-vl-120b-a12b --skill pack/skills -k 2 -i resume-exact -i tiled-attention -i bpe-special-tokens -i bpe-fast`. Two attempts at each of the four tasks this model had failed at least once that day, with the six skills of `pack/skills` offered, through the streaming proxy, two trials at a time, while a full run of another model shared the laptop and the endpoint.

**The model did not open a skill in any of the eight trials.** terminus-2 lists each skill's name, description and path in the first prompt, and the model reads one by printing its file. No command in any trajectory touches `SKILL.md` or `/runtime/skills`. So nothing below measures the pack. It measures how much this model's result on one task changes from one attempt to the next.

| Task | No pack, not streamed (morning) | No pack, streamed | Pack offered, attempt 1 | Pack offered, attempt 2 |
|---|---|---|---|---|
| bpe-fast | fail, time limit | pass, at the time limit | fail, time limit | fail, time limit |
| bpe-special-tokens | fail, wrong `decode` | pass | pass | pass, at the time limit |
| resume-exact | fail, one bug left, time limit | fail, wrong fix | pass | fail, time limit |
| tiled-attention | fail, no answer | fail, first answer took 30 minutes | pass | fail, no request answered in 30 minutes |

Passes with the pack offered: 4 of 8. The same four tasks in the streamed run without it: 2 of 4.

What this shows:

- Every one of these four tasks has both a pass and a fail among three or four attempts by one model with one harness. One attempt per task, which every table in this folder reports, is too few for the tasks a model sometimes fails.
- Five of the eight trials ended at the time limit, one of them a pass. The model's thinking time decides most of these outcomes.
- Offering skills is not the same as the model using them. A model that does not open a skill cannot be helped by it; the same was seen with a 9B local model. Measuring the pack's effect needs a model and harness that do open them, and the trajectories have to be checked for it each time.
