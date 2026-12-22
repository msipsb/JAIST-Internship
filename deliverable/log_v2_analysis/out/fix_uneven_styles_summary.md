# Repairing the drop with uneven styles

Made by `fix_uneven_styles.py`. 10 seeds, 9 decks, LDA, held-out deck families. Values are mean ± SD over seeds, after averaging over pools, decks and the 4 families. N = games per player. Accuracy counts the present styles equally unless stated. Chance: 0.20. Figure: `fig_fix_uneven_styles.png` (N=10; bars = lowest to highest of the 9 decks).

## Main findings (N=10, new features, unless noted)

- **A strong drop can be repaired in large part, but not for free.** The fix with the best average on the training families
  (`chosen`) lifts the average of the 9 conditions from 0.64 to 0.76. One style at 60% / 80%: 0.68 / 0.56 becomes 0.79 / 0.77.
  With 3 / 2 / 1 styles: 0.65 / 0.49 / 0.20 becomes 0.77 / 0.73 / 0.56. This wins back 55% to 71% of the loss.
- **A small drop is not repaired by `chosen`.** With one style at 40% it gains nothing (0.800 to 0.798, better on 4 of 9 decks), and with
  4 styles only a little (0.77 to 0.79). The careful version below is better in both cases (0.83 and 0.80).
- **The price is paid on the even mix.** `chosen` falls from 0.857 to 0.803 there, on all 9 decks (up to -0.19 on one deck).
  The loss is 0.027 at N=25 and 0.042 at N=50.
- **A careful version keeps the even mix.** `chosen, even mix kept` loses 0.002 / 0.011 / 0.001 on the even mix at N=10 / 25 / 50.
  At N=10 it still helps with uneven mixes on 9 of 9 decks (8 of 9 with one style). The gain is smaller than that of `chosen` when the
  mix is very uneven: 0.76 at 60%, 0.68 at 80%, 0.71 with 3 styles, 0.57 with 2 styles.
- **At N=25 the careful version helps much less.** It is better on 6 of 9 decks when one style is common, and on only 2 or 3 of 9 when
  styles are missing (4 / 3 / 2 / 1 styles: 0.833 / 0.710 / 0.511 / 0.218, against 0.838 / 0.694 / 0.494 / 0.203 with no fix).
  At N=50 it helps on 8 or 9 of 9 decks again.
- **Not scaling at all is the other choice.** The LDA without per-deck scaling gets 0.66 for any mix (`uneven_styles_summary.md`).
  `chosen` is better than that except with 1 style (0.56). The careful version is about equal to it at 80% (0.68) and worse with
  2 or 1 styles (0.57 and 0.28).
- **When the mix is very uneven, more games help only after the fix.** With no fix, one style at 60% stays near 0.7 (0.68 / 0.71 / 0.72 at
  N=10 / 25 / 50), and the same holds at 80% and with 3 or fewer styles. With `chosen`, 60% gives 0.79 / 0.90 / 0.90. When the mix is
  only a little uneven, more games help with no fix too (40%: 0.80 / 0.87 / 0.90, 4 styles: 0.77 / 0.84 / 0.87).
- **`shift` alone looks best of all** (average 0.78, even mix 0.836). It was not picked for the aggro family at N=10 and N=50,
  so naming it as "our method" would be a choice made after seeing the test results. The two `chosen` rows are the fair ones.
- **One style only stays weak** (0.56, and 0.23 for the midrange family). One group of players has nothing to be compared with.
- The new features stay ahead of the old ones after the fix too (even mix 0.80 against 0.72, 60% 0.79 against 0.70).

## What the paper can say

- Without labels, more than half of the loss from a very uneven mix (one style at 60% or more, or 3 or fewer styles) can be won back if
  the N games of each player are known. There is a trade-off: this fix costs some accuracy when the mix is even, and it does not help
  when the mix is only a little uneven.
- With only one style in the new deck, not scaling is still better (0.66 against 0.56).
- Do not call the fix new. Correcting for a new class mix with EM is Saerens et al. (Neural Computation, 2002), and a class mix that changes
  together with a shift of the features is Zhang et al. (ICML, 2013). Mixing old and new averages is also known from
  test-time normalization. Read these papers before citing them; only their titles and records were checked here.

## Limits

- The kinds of fix were worked out on training-only splits of the same 9 decks, and every family is the unseen one in turn. So the
  settings never saw the held-out family, but the list of ideas is not fully independent of it. A tenth deck would be the clean test.
- One more idea (train the LDA on training decks that are scaled with uneven mixes too) was tried in development and dropped:
  no better than `blend`.
- Only 3 other families are left for choosing, so the chosen setting changes from family to family (last table).
- N=1 is not covered. `reweight` and `shift` need games grouped by player.
- At N=50 with one style at 80%, each rare style has only 45 games, so the fix sees no player of those styles, but they still count in
  the score. This may be why `chosen` is lower there at N=50 (0.80) than at N=25 (0.88). Some random mixes have the same
  problem, at every N.
- AI agents only, 900 games per new deck, exactly N games per player.

## Checks

- `no fix` gives exactly the recalls of `uneven_styles.py` in all 30,240 shared rows.
- Shuffling the held-out family's style labels changes nothing in the trained model, and the order of the players changes no answer.
- A second optimizer (L-BFGS, own code) finds the same optimum for `shift` in 126 of 126 pools and names every player the same.
- Scoring only the players of the pool itself, on newly drawn pools (2 seeds), gives the same picture: every average within 0.02
  of the tables below, `chosen` 0.816 and `chosen, even mix kept` 0.854 on the even mix.
- Running part of the test again (one seed, 2 families) gives the same scores.

## N=10, new features

| method | average of the 9 | equal, 900 | one style 40% | one style 60% | one style 80% | random mix | 4 styles | 3 styles | 2 styles | 1 style |
|---|---|---|---|---|---|---|---|---|---|---|
| no fix | 0.636 ± 0.002 | 0.857 ± 0.003 | 0.800 ± 0.004 | 0.676 ± 0.002 | 0.556 ± 0.003 | 0.730 ± 0.012 | 0.771 ± 0.003 | 0.654 ± 0.003 | 0.485 ± 0.002 | 0.199 ± 0.005 |
| chosen | 0.757 ± 0.007 | 0.803 ± 0.005 | 0.798 ± 0.004 | 0.792 ± 0.006 | 0.771 ± 0.006 | 0.794 ± 0.006 | 0.790 ± 0.005 | 0.772 ± 0.006 | 0.732 ± 0.007 | 0.562 ± 0.032 |
| chosen, even mix kept | 0.696 ± 0.003 | 0.855 ± 0.004 | 0.826 ± 0.004 | 0.757 ± 0.005 | 0.676 ± 0.009 | 0.786 ± 0.010 | 0.802 ± 0.008 | 0.712 ± 0.005 | 0.571 ± 0.007 | 0.278 ± 0.008 |
| blend | 0.728 ± 0.004 | 0.791 ± 0.007 | 0.781 ± 0.005 | 0.753 ± 0.005 | 0.709 ± 0.004 | 0.770 ± 0.007 | 0.770 ± 0.005 | 0.738 ± 0.004 | 0.677 ± 0.004 | 0.562 ± 0.004 |
| feature blend | 0.768 ± 0.004 | 0.824 ± 0.005 | 0.816 ± 0.004 | 0.791 ± 0.005 | 0.753 ± 0.005 | 0.805 ± 0.006 | 0.807 ± 0.005 | 0.778 ± 0.004 | 0.725 ± 0.005 | 0.609 ± 0.009 |
| reweight | 0.702 ± 0.003 | 0.845 ± 0.004 | 0.841 ± 0.004 | 0.831 ± 0.007 | 0.789 ± 0.013 | 0.820 ± 0.008 | 0.793 ± 0.011 | 0.691 ± 0.006 | 0.507 ± 0.010 | 0.198 ± 0.007 |
| shift | 0.781 ± 0.005 | 0.836 ± 0.003 | 0.832 ± 0.004 | 0.828 ± 0.006 | 0.803 ± 0.006 | 0.827 ± 0.005 | 0.825 ± 0.005 | 0.807 ± 0.006 | 0.765 ± 0.005 | 0.504 ± 0.032 |

## N=10, new features, styles weighted as they are in the pool

| method | average of the 9 | equal, 900 | one style 40% | one style 60% | one style 80% | random mix | 4 styles | 3 styles | 2 styles | 1 style |
|---|---|---|---|---|---|---|---|---|---|---|
| no fix | 0.600 ± 0.003 | 0.857 ± 0.003 | 0.785 ± 0.003 | 0.595 ± 0.003 | 0.378 ± 0.005 | 0.681 ± 0.020 | 0.771 ± 0.003 | 0.654 ± 0.003 | 0.485 ± 0.002 | 0.199 ± 0.005 |
| chosen | 0.754 ± 0.009 | 0.803 ± 0.005 | 0.794 ± 0.005 | 0.784 ± 0.007 | 0.758 ± 0.017 | 0.786 ± 0.018 | 0.790 ± 0.005 | 0.772 ± 0.006 | 0.732 ± 0.007 | 0.562 ± 0.032 |
| chosen, even mix kept | 0.671 ± 0.004 | 0.855 ± 0.004 | 0.814 ± 0.004 | 0.707 ± 0.006 | 0.553 ± 0.015 | 0.750 ± 0.018 | 0.802 ± 0.008 | 0.712 ± 0.005 | 0.571 ± 0.007 | 0.278 ± 0.008 |
| blend | 0.713 ± 0.005 | 0.791 ± 0.007 | 0.771 ± 0.005 | 0.719 ± 0.004 | 0.642 ± 0.005 | 0.750 ± 0.018 | 0.770 ± 0.005 | 0.738 ± 0.004 | 0.677 ± 0.004 | 0.562 ± 0.004 |
| feature blend | 0.755 ± 0.005 | 0.824 ± 0.005 | 0.808 ± 0.005 | 0.764 ± 0.005 | 0.695 ± 0.008 | 0.788 ± 0.013 | 0.807 ± 0.005 | 0.778 ± 0.004 | 0.725 ± 0.005 | 0.609 ± 0.009 |
| reweight | 0.689 ± 0.003 | 0.845 ± 0.004 | 0.836 ± 0.003 | 0.809 ± 0.007 | 0.726 ± 0.018 | 0.799 ± 0.015 | 0.793 ± 0.011 | 0.691 ± 0.006 | 0.507 ± 0.010 | 0.198 ± 0.007 |
| shift | 0.778 ± 0.006 | 0.836 ± 0.003 | 0.829 ± 0.005 | 0.821 ± 0.008 | 0.792 ± 0.018 | 0.820 ± 0.014 | 0.825 ± 0.005 | 0.807 ± 0.006 | 0.765 ± 0.005 | 0.504 ± 0.032 |

## N=10, blend with one fixed weight for all decks

Weight of the new deck's own mean and SD; the rest is the average of the training decks. For reading the trade-off only: no weight was chosen from this table.

| weight | average of the 9 | equal, 900 | one style 40% | one style 60% | one style 80% | random mix | 4 styles | 3 styles | 2 styles | 1 style |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.669 ± 0.011 | 0.669 ± 0.011 | 0.669 ± 0.011 | 0.669 ± 0.011 | 0.669 ± 0.011 | 0.669 ± 0.011 | 0.669 ± 0.011 | 0.669 ± 0.011 | 0.669 ± 0.011 | 0.669 ± 0.011 |
| 0.1 | 0.701 ± 0.007 | 0.708 ± 0.006 | 0.707 ± 0.006 | 0.707 ± 0.007 | 0.706 ± 0.006 | 0.708 ± 0.007 | 0.705 ± 0.007 | 0.701 ± 0.007 | 0.693 ± 0.007 | 0.674 ± 0.008 |
| 0.25 | 0.726 ± 0.006 | 0.749 ± 0.007 | 0.747 ± 0.006 | 0.740 ± 0.006 | 0.730 ± 0.005 | 0.746 ± 0.007 | 0.741 ± 0.007 | 0.728 ± 0.005 | 0.705 ± 0.004 | 0.652 ± 0.009 |
| 0.35 | 0.734 ± 0.005 | 0.772 ± 0.008 | 0.767 ± 0.006 | 0.754 ± 0.005 | 0.730 ± 0.004 | 0.763 ± 0.008 | 0.760 ± 0.007 | 0.739 ± 0.005 | 0.701 ± 0.005 | 0.619 ± 0.007 |
| 0.5 | 0.735 ± 0.004 | 0.806 ± 0.007 | 0.795 ± 0.005 | 0.761 ± 0.004 | 0.709 ± 0.003 | 0.781 ± 0.007 | 0.784 ± 0.005 | 0.747 ± 0.005 | 0.678 ± 0.004 | 0.549 ± 0.004 |
| 0.65 | 0.718 ± 0.003 | 0.834 ± 0.005 | 0.812 ± 0.004 | 0.752 ± 0.003 | 0.671 ± 0.004 | 0.784 ± 0.006 | 0.797 ± 0.003 | 0.737 ± 0.004 | 0.636 ± 0.005 | 0.436 ± 0.005 |
| 0.75 | 0.698 ± 0.003 | 0.847 ± 0.004 | 0.816 ± 0.003 | 0.736 ± 0.003 | 0.638 ± 0.004 | 0.776 ± 0.007 | 0.799 ± 0.002 | 0.722 ± 0.003 | 0.598 ± 0.002 | 0.346 ± 0.004 |
| 0.9 | 0.663 ± 0.002 | 0.859 ± 0.005 | 0.811 ± 0.003 | 0.703 ± 0.002 | 0.587 ± 0.004 | 0.753 ± 0.010 | 0.788 ± 0.002 | 0.686 ± 0.003 | 0.532 ± 0.002 | 0.248 ± 0.004 |
| 1 (no fix) | 0.636 ± 0.002 | 0.857 ± 0.003 | 0.800 ± 0.004 | 0.676 ± 0.002 | 0.556 ± 0.003 | 0.730 ± 0.012 | 0.771 ± 0.003 | 0.654 ± 0.003 | 0.485 ± 0.002 | 0.199 ± 0.005 |

## N=25, new features

| method | average of the 9 | equal, 900 | one style 40% | one style 60% | one style 80% | random mix | 4 styles | 3 styles | 2 styles | 1 style |
|---|---|---|---|---|---|---|---|---|---|---|
| no fix | 0.676 ± 0.004 | 0.935 ± 0.008 | 0.866 ± 0.005 | 0.709 ± 0.006 | 0.572 ± 0.006 | 0.777 ± 0.014 | 0.838 ± 0.005 | 0.694 ± 0.005 | 0.494 ± 0.004 | 0.203 ± 0.007 |
| chosen | 0.872 ± 0.006 | 0.908 ± 0.008 | 0.907 ± 0.005 | 0.902 ± 0.005 | 0.879 ± 0.003 | 0.901 ± 0.007 | 0.903 ± 0.005 | 0.889 ± 0.008 | 0.848 ± 0.005 | 0.707 ± 0.036 |
| chosen, even mix kept | 0.715 ± 0.005 | 0.924 ± 0.009 | 0.894 ± 0.006 | 0.809 ± 0.012 | 0.710 ± 0.015 | 0.822 ± 0.018 | 0.833 ± 0.009 | 0.710 ± 0.009 | 0.511 ± 0.009 | 0.218 ± 0.006 |
| blend | 0.781 ± 0.007 | 0.852 ± 0.008 | 0.841 ± 0.007 | 0.804 ± 0.006 | 0.750 ± 0.006 | 0.829 ± 0.010 | 0.831 ± 0.006 | 0.797 ± 0.006 | 0.728 ± 0.005 | 0.600 ± 0.010 |
| feature blend | 0.823 ± 0.004 | 0.887 ± 0.007 | 0.877 ± 0.007 | 0.846 ± 0.005 | 0.797 ± 0.005 | 0.863 ± 0.009 | 0.870 ± 0.007 | 0.837 ± 0.006 | 0.780 ± 0.004 | 0.655 ± 0.005 |
| reweight | 0.725 ± 0.005 | 0.921 ± 0.010 | 0.916 ± 0.007 | 0.854 ± 0.019 | 0.805 ± 0.012 | 0.844 ± 0.022 | 0.825 ± 0.016 | 0.689 ± 0.008 | 0.468 ± 0.013 | 0.198 ± 0.006 |
| shift | 0.872 ± 0.006 | 0.908 ± 0.008 | 0.907 ± 0.005 | 0.902 ± 0.005 | 0.879 ± 0.003 | 0.901 ± 0.007 | 0.903 ± 0.005 | 0.889 ± 0.008 | 0.848 ± 0.005 | 0.707 ± 0.036 |

## N=50, new features

| method | average of the 9 | equal, 900 | one style 40% | one style 60% | one style 80% | random mix | 4 styles | 3 styles | 2 styles | 1 style |
|---|---|---|---|---|---|---|---|---|---|---|
| no fix | 0.692 ± 0.003 | 0.968 ± 0.010 | 0.895 ± 0.005 | 0.723 ± 0.006 | 0.581 ± 0.006 | 0.794 ± 0.016 | 0.869 ± 0.005 | 0.706 ± 0.006 | 0.496 ± 0.005 | 0.197 ± 0.006 |
| chosen | 0.871 ± 0.011 | 0.926 ± 0.015 | 0.915 ± 0.007 | 0.898 ± 0.008 | 0.800 ± 0.012 | 0.905 ± 0.015 | 0.912 ± 0.009 | 0.885 ± 0.012 | 0.840 ± 0.014 | 0.759 ± 0.027 |
| chosen, even mix kept | 0.772 ± 0.004 | 0.967 ± 0.007 | 0.924 ± 0.004 | 0.816 ± 0.004 | 0.670 ± 0.008 | 0.866 ± 0.015 | 0.913 ± 0.004 | 0.799 ± 0.006 | 0.633 ± 0.007 | 0.362 ± 0.010 |
| blend | 0.819 ± 0.008 | 0.907 ± 0.007 | 0.892 ± 0.007 | 0.840 ± 0.007 | 0.767 ± 0.006 | 0.873 ± 0.015 | 0.884 ± 0.006 | 0.840 ± 0.009 | 0.749 ± 0.012 | 0.624 ± 0.015 |
| feature blend | 0.834 ± 0.006 | 0.915 ± 0.009 | 0.902 ± 0.005 | 0.860 ± 0.005 | 0.798 ± 0.008 | 0.881 ± 0.008 | 0.895 ± 0.006 | 0.851 ± 0.007 | 0.775 ± 0.010 | 0.632 ± 0.009 |
| reweight | 0.697 ± 0.005 | 0.961 ± 0.010 | 0.942 ± 0.010 | 0.881 ± 0.013 | 0.460 ± 0.009 | 0.824 ± 0.016 | 0.841 ± 0.014 | 0.692 ± 0.009 | 0.468 ± 0.015 | 0.203 ± 0.008 |
| shift | 0.900 ± 0.007 | 0.940 ± 0.014 | 0.934 ± 0.006 | 0.927 ± 0.006 | 0.820 ± 0.015 | 0.930 ± 0.009 | 0.936 ± 0.010 | 0.921 ± 0.009 | 0.888 ± 0.009 | 0.802 ± 0.023 |

## N=10, old features

| method | average of the 9 | equal, 900 | one style 40% | one style 60% | one style 80% | random mix | 4 styles | 3 styles | 2 styles | 1 style |
|---|---|---|---|---|---|---|---|---|---|---|
| no fix | 0.588 ± 0.002 | 0.760 ± 0.003 | 0.721 ± 0.003 | 0.627 ± 0.004 | 0.530 ± 0.003 | 0.670 ± 0.009 | 0.697 ± 0.003 | 0.612 ± 0.003 | 0.471 ± 0.003 | 0.200 ± 0.005 |
| chosen | 0.656 ± 0.006 | 0.718 ± 0.005 | 0.712 ± 0.003 | 0.701 ± 0.006 | 0.675 ± 0.010 | 0.705 ± 0.007 | 0.702 ± 0.004 | 0.680 ± 0.006 | 0.635 ± 0.006 | 0.376 ± 0.035 |
| chosen, even mix kept | 0.610 ± 0.003 | 0.762 ± 0.003 | 0.729 ± 0.004 | 0.652 ± 0.004 | 0.560 ± 0.003 | 0.688 ± 0.008 | 0.709 ± 0.003 | 0.635 ± 0.003 | 0.511 ± 0.003 | 0.240 ± 0.005 |

## N=10, decks where the fix beats no fix (and the change on the worst and best deck)

| method | equal, 900 | one style 40% | one style 60% | one style 80% | random mix | 4 styles | 3 styles | 2 styles | 1 style |
|---|---|---|---|---|---|---|---|---|---|
| chosen | 0 of 9 (-0.19 to -0.00) | 4 of 9 (-0.14 to +0.06) | 9 of 9 (+0.01 to +0.21) | 9 of 9 (+0.08 to +0.34) | 7 of 9 (-0.04 to +0.17) | 6 of 9 (-0.12 to +0.08) | 8 of 9 (-0.01 to +0.21) | 9 of 9 (+0.12 to +0.32) | 9 of 9 (+0.02 to +0.55) |
| chosen, even mix kept | 3 of 9 (-0.01 to +0.01) | 9 of 9 (+0.01 to +0.04) | 9 of 9 (+0.04 to +0.14) | 9 of 9 (+0.05 to +0.25) | 9 of 9 (+0.03 to +0.08) | 9 of 9 (+0.02 to +0.06) | 9 of 9 (+0.03 to +0.08) | 9 of 9 (+0.03 to +0.13) | 8 of 9 (-0.00 to +0.20) |
| blend | 0 of 9 (-0.19 to -0.01) | 3 of 9 (-0.14 to +0.04) | 9 of 9 (+0.01 to +0.12) | 9 of 9 (+0.07 to +0.21) | 6 of 9 (-0.04 to +0.09) | 4 of 9 (-0.12 to +0.08) | 8 of 9 (-0.01 to +0.16) | 9 of 9 (+0.09 to +0.25) | 9 of 9 (+0.21 to +0.47) |
| feature blend | 3 of 9 (-0.24 to +0.02) | 7 of 9 (-0.19 to +0.06) | 8 of 9 (-0.06 to +0.16) | 9 of 9 (+0.03 to +0.28) | 8 of 9 (-0.11 to +0.13) | 7 of 9 (-0.17 to +0.10) | 8 of 9 (-0.05 to +0.18) | 9 of 9 (+0.13 to +0.32) | 9 of 9 (+0.26 to +0.61) |
| reweight | 1 of 9 (-0.04 to +0.00) | 9 of 9 (+0.02 to +0.06) | 9 of 9 (+0.10 to +0.21) | 9 of 9 (+0.15 to +0.28) | 9 of 9 (+0.05 to +0.15) | 7 of 9 (-0.02 to +0.05) | 9 of 9 (+0.01 to +0.06) | 6 of 9 (-0.02 to +0.05) | 5 of 9 (-0.02 to +0.01) |
| shift | 0 of 9 (-0.08 to -0.00) | 7 of 9 (-0.02 to +0.06) | 9 of 9 (+0.07 to +0.21) | 9 of 9 (+0.14 to +0.34) | 9 of 9 (+0.03 to +0.17) | 9 of 9 (+0.01 to +0.08) | 9 of 9 (+0.12 to +0.21) | 9 of 9 (+0.12 to +0.33) | 9 of 9 (+0.02 to +0.55) |

## N=10, by unseen family

| method: family | equal, 900 | one style 40% | one style 60% | one style 80% | random mix | 4 styles | 3 styles | 2 styles | 1 style |
|---|---|---|---|---|---|---|---|---|---|
| chosen: aggro | 0.735 | 0.730 | 0.720 | 0.698 | 0.726 | 0.720 | 0.700 | 0.666 | 0.589 |
| chosen: combo_tempo | 0.845 | 0.842 | 0.840 | 0.818 | 0.840 | 0.838 | 0.821 | 0.805 | 0.756 |
| chosen: highlander_control | 0.769 | 0.765 | 0.762 | 0.758 | 0.761 | 0.754 | 0.741 | 0.748 | 0.672 |
| chosen: midrange | 0.863 | 0.856 | 0.848 | 0.809 | 0.847 | 0.848 | 0.824 | 0.709 | 0.232 |
| chosen, even mix kept: aggro | 0.866 | 0.834 | 0.745 | 0.637 | 0.782 | 0.816 | 0.736 | 0.605 | 0.341 |
| chosen, even mix kept: combo_tempo | 0.846 | 0.841 | 0.827 | 0.797 | 0.821 | 0.808 | 0.715 | 0.537 | 0.201 |
| chosen, even mix kept: highlander_control | 0.812 | 0.776 | 0.697 | 0.622 | 0.743 | 0.756 | 0.667 | 0.545 | 0.274 |
| chosen, even mix kept: midrange | 0.894 | 0.854 | 0.759 | 0.647 | 0.798 | 0.829 | 0.731 | 0.598 | 0.295 |
| no fix: aggro | 0.875 | 0.819 | 0.682 | 0.563 | 0.734 | 0.793 | 0.670 | 0.484 | 0.195 |
| no fix: combo_tempo | 0.854 | 0.799 | 0.682 | 0.545 | 0.738 | 0.782 | 0.684 | 0.503 | 0.203 |
| no fix: highlander_control | 0.803 | 0.750 | 0.635 | 0.542 | 0.698 | 0.719 | 0.598 | 0.444 | 0.204 |
| no fix: midrange | 0.894 | 0.832 | 0.705 | 0.574 | 0.750 | 0.791 | 0.664 | 0.509 | 0.194 |

## Settings chosen, for the new deck family in the order aggro, combo_tempo, highlander_control, midrange

Meaning: blend (w); feature blend (a); reweight (rounds); shift (prior, even, use mix).

| features | chosen | chosen, even mix kept | blend | feature blend | reweight | shift |
|---|---|---|---|---|---|---|
| raw+choice+deckz, N=10 | ('blend', 0.35); ('shift', 10, 0.3, False); ('shift', 3, 0.3, False); ('shift', 0.3, 0.3, False) | ('blend', 0.75); ('reweight', 20); ('feature blend', 0.03); ('feature blend', 0.03) | ('blend', 0.35); ('blend', 0.5); ('blend', 0.5); ('blend', 0.5) | ('feature blend', 3); ('feature blend', 0.3); ('feature blend', 0.3); ('feature blend', 0.3) | ('reweight', 20); ('reweight', 20); ('reweight', 20); ('reweight', 20) | ('shift', 1, 3, False); ('shift', 10, 0.3, False); ('shift', 3, 0.3, False); ('shift', 0.3, 0.3, False) |
| raw+choice+deckz, N=25 | ('shift', 1, 0.3, False); ('shift', 10, 1, False); ('shift', 1, 0.3, False); ('shift', 0.3, 1, False) | ('reweight', 20); ('feature blend', 0.03); ('reweight', 20); ('none',) | ('blend', 0.35); ('blend', 0.5); ('blend', 0.5); ('blend', 0.5) | ('feature blend', 3); ('feature blend', 0.3); ('feature blend', 0.3); ('feature blend', 0.3) | ('reweight', 20); ('reweight', 20); ('reweight', 20); ('reweight', 1) | ('shift', 1, 0.3, False); ('shift', 10, 1, False); ('shift', 1, 0.3, False); ('shift', 0.3, 1, False) |
| raw+choice+deckz, N=50 | ('blend', 0.5); ('shift', 10, 3, False); ('shift', 1, 1, False); ('shift', 3, 3, False) | ('blend', 0.65); ('feature blend', 0.03); ('feature blend', 0.03); ('feature blend', 0.03) | ('blend', 0.5); ('blend', 0.5); ('blend', 0.5); ('blend', 0.5) | ('feature blend', 3); ('feature blend', 0.3); ('feature blend', 0.3); ('feature blend', 0.1) | ('reweight', 1); ('reweight', 20); ('reweight', 20); ('reweight', 20) | ('shift', 3, 3, False); ('shift', 10, 3, False); ('shift', 1, 1, False); ('shift', 3, 3, False) |
| raw+deckz, N=10 | ('shift', 10, 1, False); ('shift', 10, 1, False); ('shift', 3, 0.3, False); ('blend', 0.5) | ('blend', 0.9); ('feature blend', 0.03); ('feature blend', 0.1); ('none',) | ('blend', 0.65); ('blend', 0.65); ('blend', 0.75); ('blend', 0.5) | ('feature blend', 0.03); ('feature blend', 0.3); ('feature blend', 0.3); ('feature blend', 0.3) | ('reweight', 20); ('reweight', 20); ('reweight', 20); ('reweight', 20) | ('shift', 10, 1, False); ('shift', 10, 1, False); ('shift', 3, 0.3, False); ('shift', 0.3, 1, False) |
| raw+deckz, N=25 | ('shift', 1, 3, False); ('shift', 10, 1, False); ('shift', 3, 3, True); ('blend', 0.5) | ('blend', 0.9); ('none',); ('feature blend', 0.03); ('reweight', 3) | ('blend', 0.75); ('blend', 0.75); ('blend', 0.75); ('blend', 0.5) | ('feature blend', 0.03); ('feature blend', 0.1); ('feature blend', 0.1); ('feature blend', 0.03) | ('reweight', 3); ('reweight', 20); ('reweight', 20); ('reweight', 20) | ('shift', 1, 3, False); ('shift', 10, 1, False); ('shift', 3, 3, True); ('shift', 1, 1, False) |
| raw+deckz, N=50 | ('shift', 3, 1, False); ('shift', 3, 3, False); ('shift', 3, 3, False); ('shift', 10, 0.3, False) | ('blend', 0.9); ('none',); ('feature blend', 0.1); ('none',) | ('blend', 0.75); ('blend', 0.9); ('blend', 0.75); ('blend', 0.5) | ('feature blend', 0.03); ('feature blend', 0.1); ('feature blend', 0.3); ('feature blend', 0.03) | ('reweight', 1); ('reweight', 20); ('reweight', 20); ('reweight', 1) | ('shift', 3, 1, False); ('shift', 3, 3, False); ('shift', 3, 3, False); ('shift', 10, 0.3, False) |
