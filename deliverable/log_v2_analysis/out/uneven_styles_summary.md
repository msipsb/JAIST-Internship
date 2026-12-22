# A new deck whose styles are uneven

Made by `uneven_styles.py`. 10 seeds, 9 decks, LDA, held-out deck families. Values are mean ± SD over seeds, after averaging over the pools of a condition, the decks and the 4 families. N = games averaged per fingerprint. Chance: accuracy 0.20. Figure: `fig_uneven_styles.png` (N=10; bars and gray band = lowest to highest of the 9 decks).

## Main findings (N=10 unless noted)

- **The main result needs an even mix.** 0.858 holds when the new deck's games have all 5 styles in equal number. If one
  style is 40% / 60% / 80% of the games, accuracy falls to 0.80 / 0.68 / 0.56. With random mixes it is 0.73 on average.
- **Missing styles hurt more.** With 4 / 3 / 2 / 1 styles present, accuracy is 0.77 / 0.65 / 0.49 / 0.20 (chance).
- **The cause is the scaling.** The model and the test fingerprints are the same in every row; only the games used for
  the deck's mean and SD change. When one style is very common, the deck average moves toward it, so that style looks
  "average" and gets another name. A smaller pool alone changes nothing (0.857 with 900 games).
- **Past a point, scaling is no better than not scaling.** Without scaling the new features get 0.66 for any mix. Scaling is
  about equal to that at 60% or with 3 styles, and worse at 80% or with 2 or 1 styles.
  That 0.66 is for LDA. Without scaling, gradient boosting gets 0.73 (`other_classifiers_summary.md`), which is as good as the
  scaled LDA with random mixes and better than it at 60% or with 3 styles.
- **For the players as mixed it is worse still,** because the common style loses most: 0.60 at 60% and 0.38 at 80%. Always
  answering the most common style would get 0.60 and 0.80.
- **More games per player do not fix it.** At N=50 the same rows are 0.90 / 0.72 / 0.58 for a common style, and
  0.87 / 0.71 / 0.50 / 0.20 for missing styles.
- **The new features still beat the old ones** on all 9 decks up to 60% and down to 3 styles, but the lead shrinks from
  0.10 to 0.05 and 0.04. With 2 or 1 styles there is no clear lead (6 and 4 of 9 decks).
- **Which style is common matters a lot.** A common `aggro` is the worst case (0.37 at 60%), then `ramp`. A common `fatigue`,
  `midrange` or `control` does much less harm (0.77 to 0.81 at 60%).
- **Knowing which styles are present helps.** With 3 styles, accuracy goes from 0.65 to 0.84 if the LDA may only answer
  those 3. That also makes the task easier (3 choices instead of 5).

## What the paper can say

- State next to 0.858 that the new deck's games must hold the styles in about equal number. In our data this is true by design.
- Do not say that the method works on "any new deck" or on a deck with only a few kinds of players.

## Limits

- The training decks always have all 5 styles in equal number. Only the new deck's mix is changed.
- Every test fingerprint of a present style is scored, also games outside the 900-game pool. This gives the same test
  points in every row. A check that scored only the pool's own games, with the functions of `cog_experiments.py` (3 seeds, not
  saved), gave the same averages within 0.005: 0.852 equal, 0.673 at 60%, 0.554 at 80%, 0.773 with 4 styles, 0.196 with 1.
- "All games" for the old features is 0.760 here and 0.761 in `cog_summary.md`: here each style counts equally, there each
  fingerprint does (a few cells have fewer than 900 games). The scores themselves are the same.
- SD is over seeds (sampling only). Decks differ more, see the table by deck.
- No fix was tested. Two ideas: re-weight the pool by the predicted styles and scale again, or group players
  without labels first (`new_deck_unknown_styles.py`, PR 3).

## N=10, accuracy with every present style counted equally

| pool | new features, scaled | old features, scaled | new features, not scaled | choice only, not scaled |
|---|---|---|---|---|
| all games | 0.858 ± 0.004 | 0.760 ± 0.002 | 0.661 ± 0.006 | 0.666 ± 0.003 |
| equal, 900 | 0.857 ± 0.003 | 0.760 ± 0.003 | 0.661 ± 0.006 | 0.666 ± 0.003 |
| one style 40% | 0.800 ± 0.004 | 0.721 ± 0.003 | 0.661 ± 0.006 | 0.666 ± 0.003 |
| one style 60% | 0.676 ± 0.002 | 0.627 ± 0.004 | 0.661 ± 0.006 | 0.666 ± 0.003 |
| one style 80% | 0.556 ± 0.003 | 0.530 ± 0.003 | 0.661 ± 0.006 | 0.666 ± 0.003 |
| random mix | 0.730 ± 0.012 | 0.670 ± 0.009 | 0.661 ± 0.007 | 0.666 ± 0.003 |
| 4 styles | 0.771 ± 0.003 | 0.697 ± 0.003 | 0.661 ± 0.006 | 0.666 ± 0.003 |
| 3 styles | 0.654 ± 0.003 | 0.612 ± 0.003 | 0.661 ± 0.006 | 0.666 ± 0.003 |
| 2 styles | 0.485 ± 0.002 | 0.471 ± 0.003 | 0.661 ± 0.006 | 0.666 ± 0.003 |
| 1 style | 0.199 ± 0.005 | 0.200 ± 0.005 | 0.661 ± 0.006 | 0.666 ± 0.003 |

## N=10, accuracy with styles weighted as they are in the pool

| pool | new features, scaled | old features, scaled | new features, not scaled | always answer the most common style |
|---|---|---|---|---|
| all games | 0.858 ± 0.004 | 0.760 ± 0.002 | 0.661 ± 0.006 | 0.200 ± 0.000 |
| equal, 900 | 0.857 ± 0.003 | 0.760 ± 0.003 | 0.661 ± 0.006 | 0.200 ± 0.000 |
| one style 40% | 0.785 ± 0.003 | 0.705 ± 0.003 | 0.661 ± 0.006 | 0.400 ± 0.000 |
| one style 60% | 0.595 ± 0.003 | 0.555 ± 0.004 | 0.661 ± 0.006 | 0.600 ± 0.000 |
| one style 80% | 0.378 ± 0.005 | 0.370 ± 0.004 | 0.661 ± 0.006 | 0.800 ± 0.000 |
| random mix | 0.681 ± 0.020 | 0.626 ± 0.018 | 0.665 ± 0.023 | 0.452 ± 0.017 |
| 4 styles | 0.771 ± 0.003 | 0.697 ± 0.003 | 0.661 ± 0.006 | 0.250 ± 0.000 |
| 3 styles | 0.654 ± 0.003 | 0.612 ± 0.003 | 0.661 ± 0.006 | 0.333 ± 0.000 |
| 2 styles | 0.485 ± 0.002 | 0.471 ± 0.003 | 0.661 ± 0.006 | 0.500 ± 0.000 |
| 1 style | 0.199 ± 0.005 | 0.200 ± 0.005 | 0.661 ± 0.006 | 1.000 ± 0.000 |

## N=10, by deck (new features, scaled)

| pool | new beats old | new - old | scaled beats not scaled | worst deck | best deck |
|---|---|---|---|---|---|
| all games | 9 of 9 | 0.098 ± 0.004 | 9 of 9 | 0.744 | 0.921 |
| equal, 900 | 9 of 9 | 0.096 ± 0.003 | 9 of 9 | 0.747 | 0.920 |
| one style 40% | 9 of 9 | 0.079 ± 0.002 | 7 of 9 | 0.695 | 0.855 |
| one style 60% | 9 of 9 | 0.049 ± 0.003 | 6 of 9 | 0.601 | 0.726 |
| one style 80% | 8 of 9 | 0.026 ± 0.002 | 2 of 9 | 0.525 | 0.590 |
| random mix | 9 of 9 | 0.059 ± 0.005 | 7 of 9 | 0.646 | 0.763 |
| 4 styles | 9 of 9 | 0.074 ± 0.003 | 7 of 9 | 0.661 | 0.829 |
| 3 styles | 9 of 9 | 0.042 ± 0.002 | 5 of 9 | 0.553 | 0.696 |
| 2 styles | 6 of 9 | 0.014 ± 0.004 | 0 of 9 | 0.408 | 0.551 |
| 1 style | 4 of 9 | -0.002 ± 0.003 | 0 of 9 | 0.192 | 0.207 |

## Every N, new features, scaled, present styles counted equally

| pool | N=1 | N=10 | N=25 | N=50 |
|---|---|---|---|---|
| all games | 0.532 ± 0.001 | 0.858 ± 0.004 | 0.937 ± 0.005 | 0.969 ± 0.006 |
| equal, 900 | 0.532 ± 0.001 | 0.857 ± 0.003 | 0.935 ± 0.008 | 0.968 ± 0.010 |
| one style 40% | 0.521 ± 0.000 | 0.800 ± 0.004 | 0.866 ± 0.005 | 0.895 ± 0.005 |
| one style 60% | 0.491 ± 0.001 | 0.676 ± 0.002 | 0.709 ± 0.006 | 0.723 ± 0.006 |
| one style 80% | 0.453 ± 0.001 | 0.556 ± 0.003 | 0.572 ± 0.006 | 0.581 ± 0.006 |
| random mix | 0.504 ± 0.002 | 0.730 ± 0.012 | 0.777 ± 0.014 | 0.794 ± 0.016 |
| 4 styles | 0.499 ± 0.001 | 0.771 ± 0.003 | 0.838 ± 0.005 | 0.869 ± 0.005 |
| 3 styles | 0.450 ± 0.001 | 0.654 ± 0.003 | 0.694 ± 0.005 | 0.706 ± 0.006 |
| 2 styles | 0.368 ± 0.001 | 0.485 ± 0.002 | 0.494 ± 0.004 | 0.496 ± 0.005 |
| 1 style | 0.197 ± 0.001 | 0.199 ± 0.005 | 0.203 ± 0.007 | 0.197 ± 0.006 |

## Every N, old features, scaled, present styles counted equally

| pool | N=1 | N=10 | N=25 | N=50 |
|---|---|---|---|---|
| all games | 0.455 ± 0.001 | 0.760 ± 0.002 | 0.858 ± 0.007 | 0.905 ± 0.008 |
| equal, 900 | 0.455 ± 0.001 | 0.760 ± 0.003 | 0.854 ± 0.007 | 0.902 ± 0.008 |
| one style 40% | 0.449 ± 0.000 | 0.721 ± 0.003 | 0.795 ± 0.005 | 0.830 ± 0.005 |
| one style 60% | 0.434 ± 0.001 | 0.627 ± 0.004 | 0.664 ± 0.004 | 0.676 ± 0.005 |
| one style 80% | 0.412 ± 0.001 | 0.530 ± 0.003 | 0.542 ± 0.004 | 0.548 ± 0.004 |
| random mix | 0.441 ± 0.001 | 0.670 ± 0.009 | 0.725 ± 0.012 | 0.745 ± 0.013 |
| 4 styles | 0.432 ± 0.000 | 0.697 ± 0.003 | 0.772 ± 0.005 | 0.810 ± 0.006 |
| 3 styles | 0.398 ± 0.000 | 0.612 ± 0.003 | 0.661 ± 0.006 | 0.676 ± 0.006 |
| 2 styles | 0.337 ± 0.001 | 0.471 ± 0.003 | 0.492 ± 0.004 | 0.496 ± 0.007 |
| 1 style | 0.203 ± 0.000 | 0.200 ± 0.005 | 0.202 ± 0.007 | 0.203 ± 0.011 |

## N=10, how often the common style itself is recognized (new features, scaled)

| common style | equal | 40% | 60% | 80% | 100% |
|---|---|---|---|---|---|
| aggro | 0.997 | 0.903 | 0.363 | 0.020 | 0.001 |
| control | 0.762 | 0.663 | 0.501 | 0.300 | 0.136 |
| fatigue | 0.930 | 0.893 | 0.826 | 0.689 | 0.491 |
| midrange | 0.815 | 0.763 | 0.680 | 0.539 | 0.362 |
| ramp | 0.786 | 0.485 | 0.193 | 0.043 | 0.005 |

## N=10, accuracy over all 5 styles, by which style is common (new features, scaled)

| common style | one style 40% | one style 60% | one style 80% |
|---|---|---|---|
| aggro | 0.685 | 0.366 | 0.214 |
| control | 0.835 | 0.768 | 0.659 |
| fatigue | 0.839 | 0.804 | 0.741 |
| midrange | 0.846 | 0.810 | 0.744 |
| ramp | 0.794 | 0.633 | 0.422 |

## N=10, missing styles: what if the LDA is told which styles are present?

With 1 style, being told gives the answer away.

| pool | not told (main) | told which styles are present |
|---|---|---|
| 4 styles | 0.771 ± 0.003 | 0.835 ± 0.003 |
| 3 styles | 0.654 ± 0.003 | 0.836 ± 0.002 |
| 2 styles | 0.485 ± 0.002 | 0.866 ± 0.002 |
| 1 style | 0.199 ± 0.005 | 1.000 ± 0.000 |

## N=10, missing styles: every choice of styles (new features, scaled)

| styles present | pool | acc |
|---|---|---|
| control+fatigue+midrange+ramp | 4 styles | 0.617 |
| aggro+control+fatigue+midrange | 4 styles | 0.734 |
| aggro+control+midrange+ramp | 4 styles | 0.819 |
| aggro+control+fatigue+ramp | 4 styles | 0.840 |
| aggro+fatigue+midrange+ramp | 4 styles | 0.843 |
| control+midrange+ramp | 3 styles | 0.243 |
| aggro+fatigue+midrange | 3 styles | 0.522 |
| control+fatigue+ramp | 3 styles | 0.531 |
| aggro+control+fatigue | 3 styles | 0.576 |
| fatigue+midrange+ramp | 3 styles | 0.671 |
| aggro+control+midrange | 3 styles | 0.734 |
| aggro+midrange+ramp | 3 styles | 0.779 |
| control+fatigue+midrange | 3 styles | 0.803 |
| aggro+control+ramp | 3 styles | 0.829 |
| aggro+fatigue+ramp | 3 styles | 0.852 |
| control+ramp | 2 styles | 0.070 |
| midrange+ramp | 2 styles | 0.151 |
| aggro+fatigue | 2 styles | 0.223 |
| aggro+midrange | 2 styles | 0.372 |
| control+midrange | 2 styles | 0.477 |
| aggro+control | 2 styles | 0.514 |
| fatigue+ramp | 2 styles | 0.646 |
| control+fatigue | 2 styles | 0.682 |
| fatigue+midrange | 2 styles | 0.844 |
| aggro+ramp | 2 styles | 0.873 |
| aggro | 1 style | 0.001 |
| ramp | 1 style | 0.005 |
| control | 1 style | 0.136 |
| midrange | 1 style | 0.362 |
| fatigue | 1 style | 0.491 |

## N=10, random mixes, by the share of the most common style

Unlike in the other tables, every pool counts once here, so families with more decks weigh more.

| most common style | pools | new features, scaled | new features, not scaled | scaling helps in |
|---|---|---|---|---|
| under 30% | 48 | 0.836 | 0.669 | 92% |
| 30-40% | 301 | 0.782 | 0.659 | 85% |
| 40-50% | 279 | 0.734 | 0.667 | 70% |
| 50-60% | 167 | 0.677 | 0.662 | 65% |
| 60-70% | 78 | 0.657 | 0.657 | 60% |
| over 70% | 27 | 0.513 | 0.637 | 33% |
