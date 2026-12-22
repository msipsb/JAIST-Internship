# Chat summary: result check and paper plan (2026-12-22)

## Start here (handoff)

**Goal:** a full paper for IEEE CoG 2027. Due March 1, 2027, 8 pages with references, double-blind.

**Scope:** the paper claims AI agent styles only. Human players are future work.

**Where the work is:** in `main` (pull request #1 is merged).

**Main claim to use:** agent style can be read on a deck the model has never seen. With 10 games averaged and an unseen
deck family, `raw+choice+deckz` gets 0.858 ± 0.004 accuracy, against 0.761 ± 0.002 for the old method (chance 0.20).
It wins on every held-out deck and family. Without the 3 own-turn features it still gets 0.850.

### Done

- [x] Step 1: 10 random splits, with the spread
- [x] Step 2: simple baselines. Win + game length alone reach ARI 0.68 at N=120, so 0.99 alone is weak evidence
- [x] Step 3: remove one feature group at a time. Attack target matters most, hero power adds nothing
- [x] Fixed a missing-value bug in `v2_cross_deck.py`, then updated its results, figures, READMEs and notebook
- [x] Renamed 3 raw features to `raw_own_turn_*`, because they count only the player's own turns, and tested without them
- [x] The ARI plots now draw chance at 0
- [x] Step 4: new deck with style labels hidden and the number of styles unknown. With 10 games per player the method finds
  the right number of styles in 88% of runs, and with 25 games in 97%. ARI with all 5 styles is 0.79 and 0.95.
  This needs many players: with 18 per style and 10 games each it is right in 60% of runs, and the trained LDA groups better
- [x] Other classifiers: the new features beat the old ones with all 7 classifiers (+0.09 to +0.11), and none beats LDA at
  10 or more games per player. Tables: `deliverable/log_v2_analysis/out/other_classifiers_summary.md`
- [x] Uneven styles in the new deck: 0.858 needs an even mix. It falls to 0.68 when one style is 60% of the games, and to
  0.65 with 3 styles. State this in the paper. Tables: `deliverable/log_v2_analysis/out/uneven_styles_summary.md`
- [x] Fix for uneven styles, without labels: 0.79 when one style is 60% of the games and 0.77 with 3 styles, but the even mix
  falls to 0.80, and there is no gain when one style is 40%. A careful version keeps the even mix (0.855) and gains less (0.76 and 0.71).
  The games must be grouped by player, and the fix was developed on these same 9 decks.
  Tables: `deliverable/log_v2_analysis/out/fix_uneven_styles_summary.md`

### To do

- Step 5 (human games) is future work, not part of this paper
- [ ] Check CoG fees and rules on the official site
- [ ] Decide whether to make the repo private (it is public, and CoG is double-blind)
- [ ] Write the paper

### Which file has what

| File | What |
|---|---|
| `deliverable/log_v2_analysis/out/cog_summary.md` | All tables from steps 1-3, and the limits |
| `deliverable/log_v2_analysis/cog_experiments.py` | Makes them (10 seeds, about 3-4 minutes) |
| `deliverable/log_v2_analysis/out/new_deck_summary.md` | All tables from step 4, and the limits |
| `deliverable/log_v2_analysis/new_deck_unknown_styles.py` | Makes them (10 seeds, about 30 minutes) |
| `deliverable/README.md` | Full project description and main results |
| `deliverable/log_v2_analysis/v2_cross_deck.py` | Earlier evaluation, one seed: 0.849 for the best set. Small difference from 0.858 because the method differs a little |

`log_v2_analysis/` and `deliverable/log_v2_analysis/` hold the same files, except `cog_*`, `new_deck_*`, `other_classifiers*`, `fix_uneven_styles*` and
`uneven_styles*` with their files in `out/` (only in `deliverable`) and two `_patch_*.py` helpers. Change both.

## 1. Result check

**Data used:** `deliverable/log_v2_analysis/out/features.csv` (40,492 games, 5 styles, 9 decks). 32 features: raw + choice-based.

**Not checked:** the simulator and the log reading, because the raw logs no longer exist.

**Method:** split games 50/50 into train and test, scale using the train half only, then average separate groups of N games (no game used twice). LDA learns from the train half. KMeans (k=5) clusters the test half.

### All decks mixed (mean of 5 random splits)

| Games averaged (N) | LDA ARI | KMeans ARI |
|---|---|---|
| 1 | 0.253 | 0.045 |
| 10 | 0.789 | 0.393 |
| 50 | 0.998 | 0.939 |
| 120 | 1.000 | 0.997 |

### By deck (first check, one split only: REPLACED by `cog_summary.md`)

Do not use these in the paper. With per-deck normalization, LDA reaches ARI 0.96 on an unseen deck at N=50. The same-deck
LDA value of 0.821 was low only because it had too few training points; the new value is 0.997.

| N | Same deck, LDA | Same deck, KMeans | Unseen deck, LDA | Unseen deck, KMeans |
|---|---|---|---|---|
| 1 | 0.326 | 0.135 | 0.237 | 0.143 |
| 10 | 0.815 | 0.544 | 0.518 | 0.533 |
| 50 | 0.821 | 0.953 | 0.617 | 0.949 |

How to read this table:

- "Unseen deck, KMeans" clusters the new deck's own games. It does not carry clusters over from other decks, so it is not proof of transfer.
- At N=50 there are few points per deck (about 45-90 for testing), so these numbers are rough. The same-deck LDA also has few points to learn from.
- No per-deck normalization was used here. The repo README reports better transfer with it: accuracy 0.849 at N=10 on unseen deck families.

## 2. Fix before submitting

1. **KMeans is not fully unsupervised.** Style labels decide which games are averaged together. State the assumption that the games are known to come from the same player.
2. **The styles are 5 AI agents, not human players.** Write "agent style."
3. **ARI chance is about 0, not 0.20.** The 0.20 line fits accuracy, not ARI.
4. **Do not rely on 0.99 alone.** Averaging removes noise, so a high score is expected. Focus on how many games are needed and what happens on a new deck.

## 3. Venues

Your needs: a low fee is OK, conference or journal, no fixed date.

| Venue | Cost | Timing and limits |
|---|---|---|
| [IEEE CoG 2027](https://cog2027.u-aizu.ac.jp/), Aizuwakamatsu, Japan, Aug 2-5 | Registration fee not found | Full paper due **March 1, 2027**; 8 pages with references; double-blind |
| [IEEE Transactions on Games](https://transactions.games/submit/submission-guidelines) | Free without open access, up to 10 pages; $200 for each extra page ([fee rules](https://cis.ieee.org/publications/t-games/tciaig-page-charges)) | Any time |
| [Entertainment Computing](https://www.sciencedirect.com/science/journal/18759521/publish/open-access-options) | Free without open access | Any time |
| [ICGA Journal](https://journals.sagepub.com/author-instructions/icg) | Free without open access | Any time |
| [FDG 2027](http://fdg2027.org/authorinformation.html), Melbourne, June 21-24 | Registration fee not found | Metadata due Jan 4, paper due Jan 11, 2027 (too soon) |

- No 2027 paper deadline was found for AIIDE or the IPSJ Game Programming Workshop.
- The official sites could not be opened directly. These details come from searches of their pages, so check fees and dates before submitting.

## 4. Steps to strengthen the paper

| Step | Raw logs needed? |
|---|---|
| 1. Repeat every result with several random splits and report the spread | No |
| 2. Compare with simple baselines (win rate and game length only) | No |
| 3. Remove one feature group at a time | No |
| 4. Test a new deck with style labels hidden and the number of styles unknown | No |
| 5. Test on human games | No, but it needs new human game logs |

- Real Hearthstone logs do not show all legal options, so the choice-based features cannot be built for step 5. Use the simpler statistics from the `log_power` study.
- The raw logs no longer exist. They would be needed only to add a new feature or to check the log reading. The README estimates 10-15 hours to simulate the `log_v2` games again.
