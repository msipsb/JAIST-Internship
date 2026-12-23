# The tenth deck: a test on a deck that was never used

All choices of the method were made on the same nine decks. Here one more deck is played with the same agents, search and
opponents, and the finished method is tested on it without any change. The plan was written before the deck was played:
`test-plan.md`.

| File | What |
|---|---|
| `test-plan.md` | the deck and why, the engine check, the tests, and every later change |
| `run_games.py` | plays the games: several at a time, fixed seeds, can be stopped and started again |
| `analyze.py` | features, engine check, tests T1 to T3. `python analyze.py standin` repeats the stored scores of an old deck |
| `bear_trap.patch` | the only change to SabberStone |
| `bear-trap-comparison/` | why the card was made to work: features of 1,800 Hunter games for each of the two versions, `compare.py`, and its output |
| `results.md` | the result in short, with limits |
| `results/` | the scores and the table of features; `summary.md` has all tables |

## The simulator

The original simulator was on a lab computer that can no longer be used, and `github.com/HearthSim/SabberStone` is offline.
The games here use a copy of its last version (commit `1db6e2711a13b9061a5de2cd6fc4a00827203d6b`, January 15, 2021), put
together from public forks and checked file by file against the git hashes of that commit. Software Heritage keeps the original:
<https://archive.softwareheritage.org/browse/origin/directory/?origin_url=https://github.com/HearthSim/SabberStone>

Setup on Linux (.NET SDK 8, Python 3.11 or newer with `pythonnet`; `analyze.py` needs numpy, pandas, scikit-learn, joblib):

1. Put the SabberStone source in `deliverable/SabberStone/` and apply `bear_trap.patch` there (`patch -p1 < bear_trap.patch`).
2. In `core-extensions/SabberStoneBasicAI`, run `dotnet build -c Debug`.
3. `python run_games.py check --test` plays 25 games in about a minute.

## Run

    python run_games.py check
    python analyze.py features logs/check results/check_games.csv.gz
    python analyze.py check results/check_games.csv.gz
    python run_games.py tenth
    python analyze.py features logs/tenth results/tenth_games.csv.gz
    python analyze.py tests results/tenth_games.csv.gz
    python analyze.py tests9 results/tenth_games.csv.gz

    python analyze.py extra results/tenth_games.csv.gz
    python analyze.py summary

    python bear-trap-comparison/compare.py ../log_v2_analysis/out/features.csv

On 4 cores the 4,050 check games took 21 minutes and the 4,500 new games 43 minutes. The raw logs (2 GB) are not in this repo.
