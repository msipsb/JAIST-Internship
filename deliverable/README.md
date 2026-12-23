# Play-style inference in Hearthstone — code, data and results

Can a model read a **player's style** from a game log, or is it just reading the
**deck** they brought? This folder holds the final answer to that question, the
code that produced it, and the derived data needed to reproduce every number and
figure without re-running the simulator.

Two datasets, one question:

| dataset | what it is | what it can answer |
| --- | --- | --- |
| **`log_v2`** | 40,492 simulated games logged as **per-decision JSONL** — every decision records the *legal options* alongside the *chosen* action | the full question, including choice-relative features |
| **`log_power`** | 40,500 re-simulated games written in the **official Hearthstone `Power.log` format** | what is still recoverable from a *real client log* |

The `log_power` study exists because the `log_v2` result depends on information a
real Hearthstone log does not contain. It is the reality check.

---

## 1. Setup

5 play-styles × 9 decks, fully crossed.

* **Styles** (SabberStone's heuristic AI agents, each a different scoring
  function): `aggro`, `control`, `midrange`, `fatigue`, `ramp`.
* **Decks** (one per hero class): AggroPirateWarrior, MidrangeBuffPaladin,
  MidrangeJadeShaman, MidrangeSecretHunter, MiraclePirateRogue, MurlocDruid,
  RenoKazakusDragonPriest, RenoKazakusMage, ZooDiscardWarlock.
* **Matrix**: 5 P1 agents × 5 P2 agents × 9 P2 decks × 20 games = 4,500 games per
  P1 deck cell; 9 cells = 40,500 games.
* **Model policy** everywhere: unsupervised = KMeans (k=5), supervised = LDA,
  metric = adjusted Rand index (ARI). **Chance is 0 for ARI** and
  0.20 for accuracy (random guess among 5 equal styles).

**The 9 decks are 9 different hero classes, so cross-deck really is a domain
shift.** Class cards cannot cross classes; card-name Jaccard averages **0.020**
over the 36 deck pairs, peaking at 0.154 for the two Reno highlander decks. Each
deck runs 13–22 cards no other deck runs. `deck_family` is therefore a
*strategic* grouping, not a compositional one — which is why leave-one-deck-out
(LODO) and leave-one-archetype-out (LOAO) land so close together.

---

## 2. Headline results

### 2.1 `log_v2` — choice-relative features (the main contribution)

Every action is scored against the options that were **legally available at that
decision**, so the deck becomes the denominator instead of part of the signal.
A style is "what you picked out of what you were offered".

Leave-one-archetype-out, 5 styles. Chance: accuracy 0.20, ARI 0:

| feature set | acc N=1 | acc N=10 | ARI_direct N=10 | ARI_lda N=10 |
| --- | --- | --- | --- | --- |
| raw (no norm) | 0.406 | 0.509 | 0.242 | 0.293 |
| **raw+deckz (OLD baseline)** | 0.455 | **0.762** | 0.334 | 0.533 |
| choice only (proposed) | 0.453 | 0.671 | 0.255 | 0.412 |
| choice+deckz | 0.465 | 0.782 | 0.324 | 0.485 |
| **raw+choice+deckz (BEST)** | **0.532** | **0.849** | **0.416** | **0.684** |

> **Corrected 2026-12-22.** `v2_cross_deck.py` used to average pooled games with a plain mean, so one undefined value
> blanked the feature for the whole pooled sample (at N=10, measured over all style and deck cells: about 76% of the attack-target values, 36% of `ch_face_pref`).
> It now ignores undefined games. Only the N=10 numbers changed. The old N=10 values, in table order, were
> 0.517 / 0.760 / 0.527 / 0.617 / 0.812.

**Result: `raw+choice+deckz` beats the old deck-normalisation baseline**, 0.762 →
0.849 at N=10 and 0.455 → 0.532 at N=1, while staying a plain LDA on
interpretable statistics. It wins on **every fold** (aggro 0.774→0.865,
combo_tempo 0.789→0.849, highlander_control 0.702→0.803, midrange 0.782→0.881),
so it is not one lucky deck family.

**The original hypothesis holds only in part.** The idea was that choice-relative
features would *replace* deck-normalisation. They do not: choice alone (0.671)
beats un-normalised raw (0.509) but still loses to old deck-z (0.762) at N=10.
With deck-normalisation, the 12 choice features (0.782) about match the 20 raw
ones (0.762). The two blocks are **complementary** — choice is worth +8.8 points
on top of the baseline. In the hard case, a **single game, unsupervised**, choice
alone wins: ARI_direct 0.115 vs 0.064, nearly double.

Note that every `+deckz` set, the best one included, fits its per-deck z-score on
the **test** deck's own games (without labels), so it is transductive. The
comparison with the old baseline is fair because both do this. Only `raw` and
`choice` never see the test deck, and `choice` alone does not beat the baseline
at N=10. In use, the z-score needs a pool of games from the new deck with a
similar mix of styles.
With an uneven mix the accuracy drops: 0.80 / 0.68 / 0.56 when one style is 40% /
60% / 80% of the games, and 0.77 / 0.65 / 0.49 / 0.20 with only 4 / 3 / 2 / 1 styles
(10 seeds, 0.858 with an even mix; `log_v2_analysis/out/uneven_styles_summary.md`).
Without any scaling the same features get 0.66 for every mix.
A fix that uses no labels wins back more than half of the loss when the mix is very
uneven: 0.79 / 0.77 at 60% / 80% and 0.77 / 0.73 / 0.56 with 3 / 2 / 1 styles. It gains
nothing at 40% (0.80) and little with 4 styles (0.79), and the even mix falls to 0.80.
A careful version keeps the even mix (0.855): 0.83 / 0.76 / 0.68 at 40% / 60% / 80% and
0.80 / 0.71 / 0.57 / 0.28 with 4 / 3 / 2 / 1 styles. No scaling (0.66) is still better than
the first fix with 1 style, and than the careful one with 2 or 1 styles. The fix needs to
know which games belong to the same player, and it was developed on these same 9 decks
(`log_v2_analysis/out/fix_uneven_styles_summary.md`).

**Why it helps.** `ch_face_pref` — *given that both a face attack and a minion
trade were legal here, did the player go face?* — is the **most cross-deck-stable
of all 32 features** (profile correlation 0.995). It holds aggro at 0.74–0.81 in
every deck family while ramp/control sit at 0.17–0.35. Its absolute counterpart
`raw_face_dmg_per_turn` scores 0.412, because the deck varies that value more
than the style does. The principle: *condition on the dilemma actually arising,
then measure the choice within it.*

Two secondary findings:

1. **No metric reverses across decks.** All 32 features have positive cross-deck
   profile correlation, so there is nothing to prune. The earlier reversal result
   (`mana_eff` −0.86, `cost_tilt` −0.77) came from *card-sequence-only* data and
   does not reproduce once engine-trace features exist.
2. **The sibling-deck leak is small.** LODO 0.871 vs LOAO 0.849 — transfer
   is mostly not propped up by a same-family deck staying in training.

### 2.2 `log_power` — what survives on a real client log

Same 5×9 matrix, but the file is a genuine `Power.log`. **No decision records
exist in a real client log**, so the `ch_*` block cannot be rebuilt; this is
necessarily a raw-statistics study (35 per-game statistics, P1's viewpoint only).

| protocol | LDA | KMeans (fit on train) | KMeans (fit on held-out) |
| --- | --- | --- | --- |
| pooled, per game | 0.118 | 0.038 | — |
| within-deck (mean of 9) | **0.221** | — | 0.082 |
| cross-deck LODO (mean of 9) | 0.127 | 0.050 | 0.088 |
| cross-family LOAO (mean of 4) | 0.118 | 0.039 | 0.050 |

Every single-game score is above chance (ARI 0) but low; within-deck LDA is the best.
Pooling games into fingerprints reaches ARI 0.90 at N=50 (LDA) with decks
pooled, but across decks the same aggregation plateaus at 0.469 (LODO) / 0.597
(LOAO) at N=100 — **pooling fixes noise, not domain shift.** Per-deck z-scoring
lifts LODO 0.127 → 0.156, so part of the gap is a per-deck offset but most is
not: the statistics rank the styles in a *different order* on different decks.
The sharpest tell is KMeans transfer — centroids carried from the training decks
(0.050) score **worse** than re-clustering the held-out deck from scratch
(0.088), i.e. they encode the deck rather than the style.

### 2.3 How much the rich log buys you

Within-deck ARI vs number of games pooled, same games and same method, only the
feature set differs (`out/cardseq_vs_full_ari.csv`):

| games pooled (N) | raw+choice (full log) | card-sequence only |
| --- | --- | --- |
| 1 | 0.152 | 0.047 |
| 10 | 0.568 | 0.218 |
| 25 | 0.826 | 0.358 |
| 50 | 0.962 | 0.499 |
| 100 | 0.997 | 0.692 |

The full log needs ~10 games to pass where the card sequence needs ~50.

### 2.4 A new deck with the style labels hidden

Here the method gets one unseen deck's games with no style labels, and is not told how many styles there are. The styles
really present are varied from 1 to 5. It is only told which N games come from the same player.

| games per player (N) | players per style | right number of styles | ARI, 5 styles present | ARI, LDA trained on other decks |
| --- | --- | --- | --- | --- |
| 10 | 90 | 88% | 0.79 | 0.71 |
| 25 | 36 | 97% | 0.95 | 0.87 |
| 50 | 18 | 97% | 0.98 | 0.94 |

**It needs many players at once.** With only 18 players per style and 10 games each, it finds the right number of styles in
60% of runs, and the trained LDA then groups the players better (ARI 0.72 against 0.66).

The main step is to measure the game-to-game noise inside each player's own games and scale it out before grouping. On 3
of the 4 deck families the chosen method groups the players without training decks. Style labels from the other families
were still used to choose that method. The styles are AI agents, so all players of one
style are the same. Real players differ, and this test does not cover that. Code: `log_v2_analysis/new_deck_unknown_styles.py`.
All tables and limits: `log_v2_analysis/out/new_deck_summary.md`.

### 2.5 Bottom line

Style is recoverable, but **only with the deck accounted for**. Choice-relative
features are the best deck-independent signal found so far and they improve
cross-deck transfer on every fold — but they supplement deck-normalisation, they
do not replace it. On a real client log, where choice-relative features are
impossible, single-game cross-deck inference is low, but above chance
(accuracy about 0.40 against 0.20).

---

## 3. What is in this folder

Layout mirrors the source repository, so every script's relative paths work
unchanged if you treat this folder as the project root.

### Simulation pipeline (generates the datasets)

| file | role |
| --- | --- |
| `sabberstone_simulator.py` | loads the SabberStone C# engine in-process via pythonnet and drives the match loop (mulligan → look-ahead search → apply best line) |
| `sim_rich.py` | plays one game and writes **per-decision JSONL**: legal options, chosen task, full pre-action state, attributed post-action events |
| `decks_v2.py` | the 9 deck lists, rebuilt at runtime — `Decks.cs` has crash-prone cards commented out, leaving 6 of 9 decks under 30 cards (Zoo at 11); 47 of the 49 commented copies are in fact implemented, so this restores them |
| `tenth_deck/` | a test on a tenth deck that was never used for any choice: plan, code to play the games, results |
| `log_v2/run_batch_matrix_v2.py` | the 40,500-game matrix driver — resumable, atomic writes |
| `log_v2/run_batch_v2.ipynb` | notebook runner, one cell per P1 deck |
| `log_power/sim_powerlog.py` | same game, `GameConfig.History=True`, rendered to `Power.log` |
| `log_power/powerlog_render.py` | engine PowerHistory → client text format, plus viewpoint hiding |
| `log_power/run_batch_powerlog.py` / `.ipynb` | the `Power.log` matrix driver |
| `log_power/roundtrip_check.py` | simulate → render → parse with **hslog** (HearthSim's parser) → diff winner, turns, health, armor and both boards against the engine |
| `log_power/README.md` | format details, verification, known limits |

### Analysis — `log_v2`

| file | role |
| --- | --- |
| `log_v2_analysis/README.md` | the detailed write-up |
| `log_v2_analysis/cross_deck_SHOW.ipynb` | **the readable narrative version — start here** |
| `log_v2_analysis/v2_features.py` | parse → `raw_*` (absolute) + `ch_*` (choice-relative) blocks |
| `log_v2_analysis/v2_cross_deck.py` | LOAO/LODO evaluation, all feature sets, figures |
| `log_v2_analysis/cardseq_vs_full_ari.py` | full-log vs card-sequence-only ARI-vs-N |
| `log_v2_analysis/three_blocks/playstyle_v2_raw_v1to4.ipynb` | full 10-section study, raw metrics only |
| `log_v2_analysis/three_blocks/playstyle_v2_choice.ipynb` | same study, choice-relative only |
| `log_v2_analysis/three_blocks/playstyle_v2_both.ipynb` | same study, both blocks |
| `log_v2_analysis/_make_*.py` | notebook generators — **edit these, not the `.ipynb`** |

The three `three_blocks` notebooks are identical section-for-section; only the
feature block selected in section 1 differs, so any difference between them is
attributable to the features alone.

### Analysis — `log_power`

| file | role |
| --- | --- |
| `log_power_analysis/README.md` | the detailed write-up |
| `log_power_analysis/playstyle_powerlog.ipynb` | the analysis |
| `log_power_analysis/powerlog_features.py` | `.log` packet stream → 35 per-game statistics |

### Data included

| file | contents |
| --- | --- |
| `log_v2_analysis/out/features.csv` | **40,492 games × 35 features + labels** (20 MB) |
| `log_power_analysis/out/features.csv` | **40,497 games × 35 features + labels** (20 MB) |
| `log_v2_analysis/out/cross_deck_results.csv` | the headline table |
| `log_v2_analysis/out/cross_deck_per_fold.csv` | per-fold detail |
| `log_v2_analysis/out/feature_stability.csv` | cross-deck profile correlation per feature |
| `log_v2_analysis/out/within_deck_reference.csv` | within-deck ceiling (choice 0.541 vs raw 0.517) |
| `log_v2_analysis/out/cardseq_vs_full_ari.csv` | §2.3 curve |
| `log_v2_analysis/out/fig_*.png` | 5 result figures |

**Raw game logs are not included** — `log_v2/` is 7.2 GB of JSONL and
`log_power/` 16 GB. The two `features.csv` files are the derived tables every
analysis actually reads, so **all notebooks and result scripts run from this
folder as-is**. Only the two parse steps need the raw logs.

---

## 4. Reproducing

### From the included data (no raw logs needed)

```sh
py -3 log_v2_analysis/v2_cross_deck.py          # headline table + figures
py -3 log_v2_analysis/cardseq_vs_full_ari.py    # ARI-vs-N curve
jupyter lab log_v2_analysis/cross_deck_SHOW.ipynb
jupyter lab log_power_analysis/playstyle_powerlog.ipynb
```

The notebooks import `evaluate()` from `v2_cross_deck.py` rather than restating
the logic, so their numbers cannot drift from the script's.

### From raw logs (regenerating `features.csv`)

```sh
py -3 log_v2_analysis/v2_features.py            # 40,492 games -> out/features.csv (~8 min, disk-bound)
py -3 log_power_analysis/powerlog_features.py   # 16 GB of logs -> out/features.csv (~10 min)
```

### From scratch (regenerating the datasets)

Requires the SabberStone C# engine built into DLLs — see the build notes in the
header of `sabberstone_simulator.py`. The engine source is **not** bundled here;
clone it separately.

```sh
py -3 log_v2/run_batch_matrix_v2.py --deck1 all        # ~10-15 h, ~7 GB
py -3 log_power/run_batch_powerlog.py --deck1 all      # ~12-16 h, ~16 GB
```

Both are resumable (existing files are skipped, writes are atomic).

### Environment

Two interpreters are in play and installing into the wrong one fails silently:

* **`py -3`** — the global interpreter, used for all analysis scripts and the
  analysis notebook kernels. Needs `pandas`, `numpy`, `scikit-learn`,
  `matplotlib`, `nbformat`.
* **`.venv`** — has **pythonnet**, required by anything that loads the C# engine
  (`sabberstone_simulator.py`, `sim_rich.py`, `decks_v2.py`, both batch
  runners). Must use the default .NET Framework loader — a 32-bit-only `dotnet`
  makes coreclr fail.

`hslog` is needed only by `roundtrip_check.py`, and only in the interpreter that
runs it.

---

## 5. Caveats

* **`search_score` is never read.** Every decision logs the agent's own internal
  evaluation score. Each play-style *is* a different scoring function, so using
  it would score ~100% and mean nothing.
* **Three `ch_*` columns are excluded from the models** (kept in the CSV):
  `ch_hero_attack_face_pref` is undefined for the 3 weaponless decks, so its
  presence encodes deck identity; `ch_n_options` and `ch_face_dilemma_rate`
  describe the deck's option supply rather than the preference within it.
* **Labels never touch the features.** `style`/`deck` come from each cell's
  `summary.csv`, joined on file name; the `.log` never names the agent.
* **Four `raw_*` features count own-turn events only.** `raw_own_turn_dmg_taken_per_turn`,
  `raw_own_turn_minions_lost_per_turn`, `raw_own_turn_heal_per_turn` and
  `raw_opp_minions_killed_per_turn` miss what happens in the opponent's turn.
  `raw_face_dmg_per_turn` uses the same records but loses almost nothing (aggro 2.93
  here, 2.91 in `log_power`). For
  aggro, damage taken is 0.02 per turn here and 4.33 in `log_power`, which counts
  the full game. A fix needs the raw `log_v2` logs, which no longer exist. The first
  three were renamed on 2026-12-22 (before: `raw_dmg_taken_per_turn`,
  `raw_my_minions_lost_per_turn`, `raw_heal_per_turn`). Without these
  three, accuracy on an unseen deck family at N=10 is 0.850 instead of 0.858
  (10 seeds, `out/cog_summary.md` in `deliverable/log_v2_analysis/`).
* **Focal player is P1 only.** The opponent is never used as a labelled sample,
  to avoid correlated duplicate rows.
* **`log_power` games are new games.** They were re-simulated, not converted —
  they do **not** correspond to `log_v2` games; never join the two by index.
* **~0.8% of tries crash inside SabberStone** (`log_v2`: 320 of 40,812,
  `log_power`: 281 of 40,778). Each crash is an `ERROR` row in `summary.csv`, and
  the game is played again, with a new seed, the next time the batch is run. The
  counts are 40,492 / 40,497 rather than 40,500 because a few games never
  finished. The error messages of these runs are not in the repo. When the same
  decks were played again for `tenth_deck/`, 18 of 23 crashes came from a bug in
  placing minions.
* **`deck_family` is a judgement call.** Edit `DECK_FAMILY` in `v2_features.py`
  to regroup. MurlocDruid (mean cost 2.80) is grouped as aggro but curves closest
  to midrange.
* **Timestamps in `log_power` are synthetic**, derived from each game's RNG seed.
  Real think time correlates with the agent, so genuine timing would leak the
  label.
