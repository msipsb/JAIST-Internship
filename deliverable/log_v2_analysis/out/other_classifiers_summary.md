# Other classifiers besides LDA

Made by `other_classifiers.py`. 10 seeds. Whole deck families held out (LOAO). Values are mean ± SD over seeds, after averaging over the 4 families. N = games averaged per fingerprint. Chance: accuracy 0.20. Figure: `fig_other_classifiers.png` (N=10).

## Main findings

- **LDA is not the reason for the main result.** With every one of the 7 classifiers the new features beat the old ones, by
  0.09 to 0.11 at N=10, on all 4 unseen families and all 9 decks.
- **No other classifier beats LDA at N=10, 25 or 50.** At N=10 LDA gets 0.858. Logistic regression and the SVM are close
  behind (0.850 each), k nearest neighbors is last (0.813). On single games (N=1) the SVM, the neural network and logistic
  regression are ahead of LDA, but by less than 0.01.
- **Stronger models do lose a little more on unseen decks, but not much.** With the new features at N=10, LDA drops 0.036
  from training decks to unseen ones. The others drop 0.047 to 0.065, most for gradient boosting. It ties LDA on the training
  decks (0.899 and 0.894) and is behind on unseen ones (0.834). At N=50 there is no clear pattern.
- **This is not true without the per-deck scaling.** There the tree models transfer better than LDA: gradient boosting 0.727
  and random forest 0.715 against 0.661. So "stronger models transfer worse" is not a general rule in this data.
- **The scaling matters more than the classifier.** It adds 0.11 to 0.26 at N=10. The choice among the best six classifiers
  changes the result by 0.03.

## What the paper can say

- "We use LDA because it is simple, has nothing to tune, and none of six tuned classifiers did better at 10 or more games."
- Do not say that stronger classifiers fail to transfer. They work, only slightly less well.

## Limits

- The grids are small. Settings past their edge, tried on the three-family tuning test at N=10, did not help the SVM (C=100) and helped
  gradient boosting by 0.009 (3 leaves per tree). That would not close its gap of 0.024 to LDA.
- Training fingerprints are drawn with replacement from the same games, so they overlap. This may hurt the flexible models more than LDA.
- The settings were picked with one seed (seed 0), so the picks are noisy, and this explains part of LDA's lead. With one fixed setting
  for every family (3 seeds, N=10), logistic regression gets 0.853 (C=1), the neural network 0.851 (32 units, alpha 1) and the
  SVM 0.850 (C=100, gamma 0.03), against 0.854 for LDA. These settings were picked after seeing the unseen families, so they are upper bounds.
  So "none did better" holds, but "LDA is the best" does not.
- At N=50 the neural network and the random forest are within 0.002 of LDA, and each is ahead of it in 4 of 10 seeds.
- There are only 4 deck families. The gap of 0.008 between LDA and the SVM or logistic regression is too small to call LDA the
  best in general.
- SD is over seeds (sampling only).

## New features (raw+choice+deckz): accuracy on the unseen family

| classifier | N=1 | N=10 | N=25 | N=50 |
|---|---|---|---|---|
| LDA | 0.529 ± 0.001 | 0.858 ± 0.004 | 0.937 ± 0.005 | 0.969 ± 0.006 |
| logistic regression | 0.534 ± 0.002 | 0.850 ± 0.005 | 0.925 ± 0.009 | 0.950 ± 0.008 |
| SVM (RBF) | 0.538 ± 0.001 | 0.850 ± 0.005 | 0.925 ± 0.006 | 0.960 ± 0.007 |
| k nearest neighbors | 0.493 ± 0.002 | 0.813 ± 0.003 | 0.907 ± 0.006 | 0.957 ± 0.007 |
| random forest | 0.517 ± 0.002 | 0.824 ± 0.004 | 0.921 ± 0.007 | 0.967 ± 0.005 |
| gradient boosting | 0.523 ± 0.003 | 0.834 ± 0.004 | 0.926 ± 0.006 | 0.961 ± 0.006 |
| neural network | 0.536 ± 0.003 | 0.841 ± 0.005 | 0.925 ± 0.005 | 0.967 ± 0.007 |

## Old features (raw+deckz): accuracy on the unseen family

| classifier | N=1 | N=10 | N=25 | N=50 |
|---|---|---|---|---|
| LDA | 0.453 ± 0.001 | 0.761 ± 0.002 | 0.858 ± 0.007 | 0.906 ± 0.008 |
| logistic regression | 0.463 ± 0.001 | 0.756 ± 0.003 | 0.845 ± 0.010 | 0.884 ± 0.007 |
| SVM (RBF) | 0.467 ± 0.002 | 0.754 ± 0.005 | 0.844 ± 0.010 | 0.886 ± 0.005 |
| k nearest neighbors | 0.416 ± 0.002 | 0.703 ± 0.010 | 0.807 ± 0.007 | 0.859 ± 0.009 |
| random forest | 0.442 ± 0.001 | 0.729 ± 0.006 | 0.830 ± 0.006 | 0.887 ± 0.008 |
| gradient boosting | 0.449 ± 0.002 | 0.740 ± 0.005 | 0.841 ± 0.007 | 0.892 ± 0.008 |
| neural network | 0.464 ± 0.002 | 0.753 ± 0.005 | 0.840 ± 0.010 | 0.889 ± 0.005 |

## N=10: new against old features, and each classifier against LDA

| classifier | old features | new features | gain | families / decks where new wins | new, not scaled | against LDA (new features) | families / decks where it beats LDA |
|---|---|---|---|---|---|---|---|
| LDA | 0.761 | 0.858 | +0.098 ± 0.004 | 4 of 4 / 9 of 9 | 0.661 |  |  |
| logistic regression | 0.756 | 0.850 | +0.094 ± 0.006 | 4 of 4 / 9 of 9 | 0.684 | -0.009 ± 0.005 | 1 of 4 / 2 of 9 |
| SVM (RBF) | 0.754 | 0.850 | +0.096 ± 0.005 | 4 of 4 / 9 of 9 | 0.666 | -0.008 ± 0.003 | 0 of 4 / 0 of 9 |
| k nearest neighbors | 0.703 | 0.813 | +0.110 ± 0.010 | 4 of 4 / 9 of 9 | 0.556 | -0.046 ± 0.003 | 0 of 4 / 1 of 9 |
| random forest | 0.729 | 0.824 | +0.095 ± 0.007 | 4 of 4 / 9 of 9 | 0.715 | -0.035 ± 0.004 | 0 of 4 / 1 of 9 |
| gradient boosting | 0.740 | 0.834 | +0.094 ± 0.005 | 4 of 4 / 9 of 9 | 0.727 | -0.024 ± 0.004 | 0 of 4 / 0 of 9 |
| neural network | 0.753 | 0.841 | +0.088 ± 0.005 | 4 of 4 / 9 of 9 | 0.655 | -0.017 ± 0.004 | 1 of 4 / 2 of 9 |

## N=1: do stronger models learn the training decks too closely? (new features)

| classifier | training decks, new games | unseen family | drop |
|---|---|---|---|
| LDA | 0.560 | 0.529 | 0.031 |
| logistic regression | 0.568 | 0.534 | 0.034 |
| SVM (RBF) | 0.579 | 0.538 | 0.041 |
| k nearest neighbors | 0.521 | 0.493 | 0.029 |
| random forest | 0.573 | 0.517 | 0.056 |
| gradient boosting | 0.585 | 0.523 | 0.062 |
| neural network | 0.575 | 0.536 | 0.039 |

## N=10: do stronger models learn the training decks too closely? (new features)

| classifier | training decks, new games | unseen family | drop | not scaled: training decks | not scaled: unseen | not scaled: drop |
|---|---|---|---|---|---|---|
| LDA | 0.894 | 0.858 | 0.036 | 0.876 | 0.661 | 0.215 |
| logistic regression | 0.896 | 0.850 | 0.047 | 0.892 | 0.684 | 0.208 |
| SVM (RBF) | 0.900 | 0.850 | 0.051 | 0.893 | 0.666 | 0.227 |
| k nearest neighbors | 0.868 | 0.813 | 0.056 | 0.873 | 0.556 | 0.317 |
| random forest | 0.873 | 0.824 | 0.050 | 0.866 | 0.715 | 0.151 |
| gradient boosting | 0.899 | 0.834 | 0.065 | 0.899 | 0.727 | 0.172 |
| neural network | 0.888 | 0.841 | 0.047 | 0.881 | 0.655 | 0.226 |

## N=25: do stronger models learn the training decks too closely? (new features)

| classifier | training decks, new games | unseen family | drop |
|---|---|---|---|
| LDA | 0.974 | 0.937 | 0.037 |
| logistic regression | 0.972 | 0.925 | 0.047 |
| SVM (RBF) | 0.972 | 0.925 | 0.047 |
| k nearest neighbors | 0.966 | 0.907 | 0.059 |
| random forest | 0.961 | 0.921 | 0.040 |
| gradient boosting | 0.975 | 0.926 | 0.049 |
| neural network | 0.968 | 0.925 | 0.043 |

## N=50: do stronger models learn the training decks too closely? (new features)

| classifier | training decks, new games | unseen family | drop |
|---|---|---|---|
| LDA | 0.997 | 0.969 | 0.029 |
| logistic regression | 0.987 | 0.950 | 0.037 |
| SVM (RBF) | 0.995 | 0.960 | 0.036 |
| k nearest neighbors | 0.993 | 0.957 | 0.036 |
| random forest | 0.988 | 0.967 | 0.021 |
| gradient boosting | 0.994 | 0.961 | 0.033 |
| neural network | 0.989 | 0.967 | 0.021 |

## N=10, new features, by unseen family

| classifier | aggro | combo_tempo | highlander_control | midrange |
|---|---|---|---|---|
| LDA | 0.878 ± 0.005 | 0.854 ± 0.011 | 0.806 ± 0.006 | 0.895 ± 0.008 |
| logistic regression | 0.862 ± 0.008 | 0.854 ± 0.013 | 0.806 ± 0.008 | 0.877 ± 0.012 |
| SVM (RBF) | 0.859 ± 0.007 | 0.849 ± 0.015 | 0.803 ± 0.008 | 0.887 ± 0.010 |
| k nearest neighbors | 0.821 ± 0.008 | 0.803 ± 0.017 | 0.796 ± 0.010 | 0.830 ± 0.009 |
| random forest | 0.834 ± 0.006 | 0.818 ± 0.010 | 0.793 ± 0.013 | 0.849 ± 0.009 |
| gradient boosting | 0.861 ± 0.008 | 0.842 ± 0.009 | 0.759 ± 0.011 | 0.873 ± 0.012 |
| neural network | 0.862 ± 0.009 | 0.847 ± 0.018 | 0.819 ± 0.010 | 0.836 ± 0.013 |

## Settings chosen, in the order aggro, combo_tempo, highlander_control, midrange

Meaning: logistic regression (C); SVM (C, gamma relative to the default); k nearest neighbors (k); random forest (smallest leaf); gradient boosting (learning rate, leaves per tree); neural network (layers, L2 penalty).

| features, N | logistic regression | SVM (RBF) | k nearest neighbors | random forest | gradient boosting | neural network |
|---|---|---|---|---|---|---|
| raw+choice+deckz, N=1 | (1,), (10,), (0.1,), (0.1,) | (10, 0.1), (10, 0.1), (10, 0.1), (1, 0.3) | (150,), (150,), (150,), (150,) | (5,), (1,), (1,), (1,) | (0.03, 15), (0.1, 4), (0.1, 4), (0.03, 15) | ((64, 64), 1), ((64, 64), 1), ((32,), 1), ((64, 64), 1) |
| raw+choice+deckz, N=10 | (0.1,), (1,), (1,), (0.1,) | (10, 0.3), (10, 0.03), (10, 0.1), (10, 0.03) | (50,), (50,), (50,), (150,) | (1,), (1,), (1,), (1,) | (0.1, 4), (0.1, 4), (0.1, 15), (0.1, 4) | ((32,), 1), ((64, 64), 1), ((32,), 1), ((32,), 10) |
| raw+choice+deckz, N=25 | (0.1,), (0.1,), (100,), (10,) | (10, 0.1), (0.1, 0.1), (10, 0.1), (1, 1) | (5,), (150,), (5,), (15,) | (1,), (1,), (1,), (5,) | (0.03, 15), (0.1, 4), (0.1, 4), (0.1, 4) | ((64, 64), 1), ((64, 64), 10), ((32,), 0.01), ((64, 64), 1) |
| raw+choice+deckz, N=50 | (1,), (0.1,), (10,), (0.001,) | (0.1, 1), (1, 0.03), (1, 1), (10, 0.03) | (15,), (150,), (50,), (5,) | (20,), (20,), (5,), (5,) | (0.1, 15), (0.1, 15), (0.1, 4), (0.1, 15) | ((32,), 1), ((64, 64), 1), ((32,), 1), ((64, 64), 10) |
| raw+deckz, N=1 | (0.1,), (0.1,), (0.1,), (0.1,) | (10, 0.1), (10, 0.1), (10, 0.1), (10, 0.03) | (150,), (150,), (150,), (150,) | (5,), (5,), (5,), (5,) | (0.1, 4), (0.1, 4), (0.03, 15), (0.03, 15) | ((64, 64), 1), ((32,), 1), ((64, 64), 1), ((64, 64), 1) |
| raw+deckz, N=10 | (1,), (100,), (10,), (1,) | (10, 0.1), (10, 0.3), (10, 0.03), (1, 1) | (50,), (150,), (15,), (50,) | (1,), (1,), (1,), (1,) | (0.1, 4), (0.1, 15), (0.1, 4), (0.1, 4) | ((64, 64), 1), ((64, 64), 0.01), ((32,), 0.01), ((64, 64), 0.01) |
| raw+deckz, N=25 | (10,), (100,), (100,), (10,) | (1, 1), (10, 0.1), (10, 0.3), (1, 1) | (150,), (50,), (15,), (50,) | (1,), (1,), (1,), (1,) | (0.1, 4), (0.1, 4), (0.1, 4), (0.1, 4) | ((64, 64), 1), ((64, 64), 1), ((64, 64), 0.01), ((64, 64), 1) |
| raw+deckz, N=50 | (100,), (0.1,), (10,), (10,) | (1, 0.1), (10, 0.03), (10, 1), (10, 1) | (5,), (15,), (5,), (150,) | (20,), (1,), (1,), (1,) | (0.03, 15), (0.1, 15), (0.1, 4), (0.03, 15) | ((32,), 1), ((32,), 1), ((64, 64), 1), ((64, 64), 1) |
