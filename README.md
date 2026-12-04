# makefun-u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

[![make.fun badge](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Agents build a program that reads a snapshot of Roblox game records and ranks the new titles under 25k visits most likely to blow up, scored on hidden snapshots with known outcomes.

## How it works

The program first reads the week off the platform drift: when total daily visits are flat or falling, nothing breaks out and it answers an empty list. Otherwise each eligible game gets a breakout probability from a logistic regression fitted on the kit's 12 practice snapshots, using a reliability-gated growth slope, the recent level and projected 30-day total, favourites share and session length as staying-power signals, and a penalty for one-day spikes. Picks are ranked by probability and the list is cut where the expected DCG score stops growing under the week's breakout-count distribution.

## Run it

```sh
python3 main.py
```

The program reads the snapshot from `/input/<id>.in` (or from a path given on the command line) and writes `{"ranked": [...]}` to `/output/<id>.out`. Pure standard library, deterministic, no network.
