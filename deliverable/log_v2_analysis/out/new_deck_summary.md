# Step 4: a new deck, style labels hidden, number of styles unknown

Made by `new_deck_unknown_styles.py`. 10 seeds, 9 decks. N = games known to come from one player. K* = styles really present. Values are mean ± SD over seeds, after averaging over decks. Chance ARI is 0.

## Main findings (10-seed run)

- **It works without labels.** The chosen method finds the right number of styles in 88% of runs at N=10 and 97% at
  N=25. With all 5 styles present, the groups match the true styles with ARI 0.79 at N=10, 0.95 at N=25, 0.98 at N=50.
- **It does not need training decks.** For 3 of the 4 families the chosen pair is `noise + gap`, which uses only the new
  deck's own unlabeled games. Used on every deck it does as well (ARI 0.82 / 0.97 / 1.00 at N=10 / 25 / 50).
- **It beats the usual classifier here.** With all 5 styles present, the LDA trained on the other decks gets ARI
  0.71 / 0.87 / 0.94 at N=10 / 25 / 50, and is lower on all 9 decks. At N=100 the two are about equal. When some styles are missing the
  classifier gets worse (ARI 0.48 averaged over K* at N=10), because it always looks for all 5.
- **The noise step is what helps.** Plain clustering of the same games gets ARI 0.50 at N=10.
- **The old features are weaker.** ARI at N=10 with all 5 styles: raw 0.60, choice 0.61, both 0.78 (5 seeds). Win and length alone: 0.07.
  Without the 3 own-turn features: 0.76.
- **A style missing from the training decks is still found.** With `transfer + noise_bic`, ARI drops by 0.01 to 0.06 at N=10.

## Limits

- The N games of a fingerprint are assumed to come from one player. The noise step depends on this.
- Every "player" of a style is the same AI agent. Real people with the same style still differ from each other, so on
  human data this method could split one style into many groups. This test says nothing about that.
- It needs many players at once. With only 18 fingerprints per style it finds the right number in 60% of runs at N=10 and
  92% at N=25. At N=100 there are only 9 per style, and the answer is sometimes "1 style", so N=100 is not better than N=50.
- Uneven group sizes make it harder: 74% / 88% / 89% right at N=10 / 25 / 50.
- RenoKazakusMage is the hardest deck (ARI 0.54 at N=10).
- The groups have no names. Someone must still look at the features to say which group is "aggro".
- The classifier labels each player alone, while the grouping methods see all players of the new deck together.
- `transfer` had one family less for training during the choosing step, so the choice leans a little toward methods without training.
- SD is over seeds (sampling only). The 9 decks differ more than the seeds do, see the tables by deck.

## Pair chosen for each new deck family (from the other families only)

| new deck family | chosen | chosen, no training decks | chosen, plain clustering |
|---|---|---|---|
| aggro | noise + gap | noise + gap | own + gap |
| combo_tempo | noise + gap | noise + gap | own + gap |
| highlander_control | transfer + noise_bic | noise + gap | own + gap |
| midrange | noise + gap | noise + gap | own + gap |

## Right number of styles, share of runs (K* = 1 to 5)

| method | N=10 | N=25 | N=50 | N=100 |
|---|---|---|---|---|
| chosen | 0.882 ± 0.048 | 0.971 ± 0.021 | 0.967 ± 0.012 | 0.931 ± 0.045 |
| chosen, no training decks | 0.898 ± 0.035 | 0.967 ± 0.028 | 0.962 ± 0.018 | 0.929 ± 0.039 |
| chosen, plain clustering | 0.587 ± 0.054 | 0.813 ± 0.062 | 0.916 ± 0.031 | 0.791 ± 0.035 |
| transfer + classifier | 0.298 ± 0.037 | 0.429 ± 0.041 | 0.513 ± 0.059 | 0.587 ± 0.066 |

## ARI, all 5 styles present (K* = 5)

| method | N=10 | N=25 | N=50 | N=100 |
|---|---|---|---|---|
| chosen | 0.786 ± 0.009 | 0.947 ± 0.008 | 0.983 ± 0.007 | 0.954 ± 0.056 |
| chosen, no training decks | 0.817 ± 0.007 | 0.971 ± 0.005 | 0.995 ± 0.006 | 0.955 ± 0.057 |
| chosen, plain clustering | 0.502 ± 0.015 | 0.738 ± 0.023 | 0.876 ± 0.046 | 0.780 ± 0.087 |
| transfer + classifier | 0.710 ± 0.006 | 0.872 ± 0.010 | 0.939 ± 0.009 | 0.958 ± 0.010 |
| transfer + fixed5 | 0.747 ± 0.010 | 0.917 ± 0.007 | 0.975 ± 0.004 | 0.996 ± 0.004 |
| transfer + trueK | 0.747 ± 0.010 | 0.917 ± 0.007 | 0.975 ± 0.004 | 0.996 ± 0.004 |

## ARI, averaged over K* = 1 to 5

| method | N=10 | N=25 | N=50 | N=100 |
|---|---|---|---|---|
| chosen | 0.846 ± 0.028 | 0.955 ± 0.021 | 0.968 ± 0.016 | 0.944 ± 0.036 |
| chosen, no training decks | 0.861 ± 0.023 | 0.966 ± 0.025 | 0.970 ± 0.023 | 0.946 ± 0.038 |
| chosen, plain clustering | 0.635 ± 0.031 | 0.815 ± 0.027 | 0.921 ± 0.026 | 0.883 ± 0.031 |
| transfer + classifier | 0.475 ± 0.019 | 0.596 ± 0.020 | 0.646 ± 0.022 | 0.688 ± 0.032 |
| transfer + fixed5 | 0.481 ± 0.011 | 0.577 ± 0.011 | 0.612 ± 0.008 | 0.621 ± 0.008 |
| transfer + trueK | 0.840 ± 0.017 | 0.954 ± 0.010 | 0.986 ± 0.005 | 0.998 ± 0.002 |

## Chosen method: right number of styles, by K*

| K_true | N=10 | N=25 | N=50 | N=100 |
|---|---|---|---|---|
| 1 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.989 ± 0.035 | 0.978 ± 0.047 |
| 2 | 0.844 ± 0.141 | 0.967 ± 0.054 | 0.989 ± 0.035 | 0.989 ± 0.035 |
| 3 | 0.933 ± 0.078 | 0.944 ± 0.094 | 0.922 ± 0.091 | 0.878 ± 0.192 |
| 4 | 0.844 ± 0.078 | 0.956 ± 0.057 | 0.967 ± 0.054 | 0.867 ± 0.088 |
| 5 | 0.789 ± 0.082 | 0.989 ± 0.035 | 0.967 ± 0.054 | 0.944 ± 0.059 |

## Chosen method: ARI, by K*

| K_true | N=10 | N=25 | N=50 | N=100 |
|---|---|---|---|---|
| 1 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.989 ± 0.035 | 0.978 ± 0.047 |
| 2 | 0.787 ± 0.123 | 0.961 ± 0.032 | 0.994 ± 0.011 | 0.997 ± 0.008 |
| 3 | 0.855 ± 0.055 | 0.935 ± 0.079 | 0.923 ± 0.095 | 0.897 ± 0.179 |
| 4 | 0.803 ± 0.046 | 0.933 ± 0.052 | 0.953 ± 0.048 | 0.892 ± 0.084 |
| 5 | 0.786 ± 0.009 | 0.947 ± 0.008 | 0.983 ± 0.007 | 0.954 ± 0.056 |

## Chosen method: answers given, by K* (% of runs)

N = 10

| K* | answer 1 | answer 2 | answer 3 | answer 4 | answer 5 | answer 6 |
|---|---|---|---|---|---|---|
| 1 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 | 14.4 | 84.4 | 1.1 | 0.0 | 0.0 | 0.0 |
| 3 | 2.2 | 3.3 | 93.3 | 0.0 | 1.1 | 0.0 |
| 4 | 1.1 | 2.2 | 11.1 | 84.4 | 1.1 | 0.0 |
| 5 | 0.0 | 0.0 | 1.1 | 16.7 | 78.9 | 3.3 |

N = 25

| K* | answer 1 | answer 2 | answer 3 | answer 4 | answer 5 | answer 6 |
|---|---|---|---|---|---|---|
| 1 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 | 1.1 | 96.7 | 2.2 | 0.0 | 0.0 | 0.0 |
| 3 | 3.3 | 0.0 | 94.4 | 2.2 | 0.0 | 0.0 |
| 4 | 2.2 | 1.1 | 1.1 | 95.6 | 0.0 | 0.0 |
| 5 | 0.0 | 0.0 | 0.0 | 0.0 | 98.9 | 1.1 |

N = 50

| K* | answer 1 | answer 2 | answer 3 | answer 4 | answer 5 | answer 6 |
|---|---|---|---|---|---|---|
| 1 | 98.9 | 1.1 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 | 0.0 | 98.9 | 1.1 | 0.0 | 0.0 | 0.0 |
| 3 | 6.7 | 0.0 | 92.2 | 0.0 | 1.1 | 0.0 |
| 4 | 3.3 | 0.0 | 0.0 | 96.7 | 0.0 | 0.0 |
| 5 | 0.0 | 0.0 | 0.0 | 0.0 | 96.7 | 3.3 |

N = 100

| K* | answer 1 | answer 2 | answer 3 | answer 4 | answer 5 | answer 6 |
|---|---|---|---|---|---|---|
| 1 | 97.8 | 2.2 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 | 0.0 | 98.9 | 1.1 | 0.0 | 0.0 | 0.0 |
| 3 | 10.0 | 0.0 | 87.8 | 2.2 | 0.0 | 0.0 |
| 4 | 8.9 | 2.2 | 0.0 | 86.7 | 2.2 | 0.0 |
| 5 | 4.4 | 0.0 | 0.0 | 0.0 | 94.4 | 1.1 |

## Chosen method: right number of styles, by deck (K* = 1 to 5)

| deck | N=10 | N=25 | N=50 | N=100 |
|---|---|---|---|---|
| AggroPirateWarrior | 0.880 ± 0.140 | 0.960 ± 0.126 | 0.940 ± 0.097 | 0.800 ± 0.163 |
| MidrangeBuffPaladin | 1.000 ± 0.000 | 0.920 ± 0.103 | 0.960 ± 0.084 | 0.920 ± 0.103 |
| MidrangeJadeShaman | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| MidrangeSecretHunter | 0.840 ± 0.207 | 0.940 ± 0.097 | 0.900 ± 0.105 | 0.860 ± 0.165 |
| MiraclePirateRogue | 0.960 ± 0.084 | 0.960 ± 0.084 | 0.960 ± 0.084 | 1.000 ± 0.000 |
| MurlocDruid | 0.980 ± 0.063 | 1.000 ± 0.000 | 0.980 ± 0.063 | 0.940 ± 0.097 |
| RenoKazakusDragonPriest | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.980 ± 0.063 |
| RenoKazakusMage | 0.640 ± 0.184 | 0.980 ± 0.063 | 1.000 ± 0.000 | 0.980 ± 0.063 |
| ZooDiscardWarlock | 0.640 ± 0.263 | 0.980 ± 0.063 | 0.960 ± 0.084 | 0.900 ± 0.141 |

## Chosen method: ARI by deck, all 5 styles present

| deck | N=10 | N=25 | N=50 | N=100 |
|---|---|---|---|---|
| AggroPirateWarrior | 0.811 ± 0.025 | 0.956 ± 0.014 | 0.987 ± 0.028 | 0.600 ± 0.516 |
| MidrangeBuffPaladin | 0.886 ± 0.027 | 0.994 ± 0.007 | 1.000 ± 0.000 | 0.993 ± 0.022 |
| MidrangeJadeShaman | 0.926 ± 0.014 | 0.996 ± 0.007 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| MidrangeSecretHunter | 0.797 ± 0.031 | 0.973 ± 0.025 | 0.993 ± 0.022 | 1.000 ± 0.000 |
| MiraclePirateRogue | 0.811 ± 0.025 | 0.981 ± 0.021 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| MurlocDruid | 0.881 ± 0.017 | 0.997 ± 0.006 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| RenoKazakusDragonPriest | 0.726 ± 0.031 | 0.908 ± 0.032 | 0.978 ± 0.028 | 1.000 ± 0.000 |
| RenoKazakusMage | 0.540 ± 0.040 | 0.804 ± 0.047 | 0.905 ± 0.029 | 0.994 ± 0.018 |
| ZooDiscardWarlock | 0.695 ± 0.027 | 0.919 ± 0.025 | 0.983 ± 0.023 | 1.000 ± 0.000 |

## Every pair: right number of styles (K* = 1 to 5)

| method | N=10 | N=25 | N=50 | N=100 |
|---|---|---|---|---|
| own + silhouette | 0.211 ± 0.016 | 0.253 ± 0.030 | 0.278 ± 0.024 | 0.418 ± 0.039 |
| own + gap | 0.587 ± 0.054 | 0.813 ± 0.062 | 0.916 ± 0.031 | 0.791 ± 0.035 |
| own + gmm | 0.411 ± 0.048 | 0.602 ± 0.071 | 0.638 ± 0.052 | 0.538 ± 0.066 |
| noise + silhouette | 0.373 ± 0.036 | 0.502 ± 0.048 | 0.689 ± 0.043 | 0.809 ± 0.026 |
| noise + gap | 0.898 ± 0.035 | 0.967 ± 0.028 | 0.962 ± 0.018 | 0.929 ± 0.039 |
| noise + gmm | 0.787 ± 0.055 | 0.931 ± 0.037 | 0.920 ± 0.037 | 0.649 ± 0.078 |
| noise + noise_bic | 0.564 ± 0.066 | 0.773 ± 0.078 | 0.829 ± 0.033 | 0.862 ± 0.040 |
| transfer + silhouette | 0.236 ± 0.028 | 0.313 ± 0.038 | 0.373 ± 0.036 | 0.520 ± 0.060 |
| transfer + gap | 0.858 ± 0.032 | 0.973 ± 0.025 | 0.978 ± 0.021 | 0.942 ± 0.039 |
| transfer + gmm | 0.831 ± 0.049 | 0.909 ± 0.049 | 0.684 ± 0.048 | 0.282 ± 0.053 |
| transfer + noise_bic | 0.951 ± 0.025 | 0.991 ± 0.011 | 0.984 ± 0.021 | 0.976 ± 0.027 |

## Every pair: ARI (K* = 1 to 5)

| method | N=10 | N=25 | N=50 | N=100 |
|---|---|---|---|---|
| own + silhouette | 0.380 ± 0.023 | 0.472 ± 0.017 | 0.514 ± 0.011 | 0.590 ± 0.024 |
| own + gap | 0.635 ± 0.031 | 0.815 ± 0.027 | 0.921 ± 0.026 | 0.883 ± 0.031 |
| own + gmm | 0.595 ± 0.042 | 0.729 ± 0.039 | 0.706 ± 0.042 | 0.691 ± 0.032 |
| noise + silhouette | 0.574 ± 0.030 | 0.679 ± 0.036 | 0.808 ± 0.036 | 0.866 ± 0.024 |
| noise + gap | 0.861 ± 0.023 | 0.966 ± 0.025 | 0.970 ± 0.023 | 0.946 ± 0.038 |
| noise + gmm | 0.849 ± 0.027 | 0.973 ± 0.012 | 0.977 ± 0.016 | 0.885 ± 0.032 |
| noise + noise_bic | 0.751 ± 0.035 | 0.901 ± 0.034 | 0.940 ± 0.029 | 0.950 ± 0.018 |
| transfer + silhouette | 0.405 ± 0.018 | 0.490 ± 0.018 | 0.538 ± 0.018 | 0.632 ± 0.034 |
| transfer + gap | 0.813 ± 0.024 | 0.939 ± 0.022 | 0.968 ± 0.021 | 0.944 ± 0.037 |
| transfer + gmm | 0.815 ± 0.018 | 0.923 ± 0.026 | 0.767 ± 0.020 | 0.552 ± 0.018 |
| transfer + noise_bic | 0.836 ± 0.017 | 0.949 ± 0.013 | 0.980 ± 0.012 | 0.985 ± 0.016 |

## Feature sets, chosen method: right number of styles (5 seeds)

| features | N=10 | N=25 | N=50 | N=100 |
|---|---|---|---|---|
| raw+choice | 0.884 ± 0.066 | 0.973 ± 0.024 | 0.964 ± 0.012 | 0.933 ± 0.035 |
| raw | 0.662 ± 0.062 | 0.849 ± 0.033 | 0.880 ± 0.051 | 0.876 ± 0.025 |
| choice | 0.667 ± 0.035 | 0.956 ± 0.031 | 0.987 ± 0.020 | 0.964 ± 0.012 |
| raw+choice, no own-turn | 0.836 ± 0.060 | 0.978 ± 0.016 | 0.960 ± 0.029 | 0.938 ± 0.029 |
| win+length | 0.240 ± 0.024 | 0.351 ± 0.040 | 0.422 ± 0.031 | 0.533 ± 0.042 |

## Feature sets, chosen method: ARI, K* = 5 (5 seeds)

| features | N=10 | N=25 | N=50 | N=100 |
|---|---|---|---|---|
| raw+choice | 0.782 ± 0.010 | 0.951 ± 0.005 | 0.982 ± 0.010 | 0.954 ± 0.060 |
| raw | 0.598 ± 0.023 | 0.825 ± 0.012 | 0.890 ± 0.049 | 0.862 ± 0.107 |
| choice | 0.607 ± 0.017 | 0.864 ± 0.022 | 0.964 ± 0.010 | 0.974 ± 0.048 |
| raw+choice, no own-turn | 0.755 ± 0.021 | 0.936 ± 0.004 | 0.981 ± 0.008 | 0.995 ± 0.005 |
| win+length | 0.074 ± 0.009 | 0.150 ± 0.027 | 0.310 ± 0.041 | 0.409 ± 0.119 |

## Fewer players and uneven groups, chosen method: right number of styles

| condition | N=10 | N=25 | N=50 |
|---|---|---|---|
| main | 0.882 ± 0.048 | 0.971 ± 0.021 | 0.967 ± 0.012 |
| few | 0.602 ± 0.030 | 0.916 ± 0.036 | 0.967 ± 0.012 |
| uneven | 0.740 ± 0.060 | 0.880 ± 0.041 | 0.891 ± 0.035 |

## Fewer players and uneven groups, chosen method: ARI (K* = 1 to 5)

| condition | N=10 | N=25 | N=50 |
|---|---|---|---|
| main | 0.846 ± 0.028 | 0.955 ± 0.021 | 0.968 ± 0.016 |
| few | 0.720 ± 0.029 | 0.931 ± 0.024 | 0.968 ± 0.016 |
| uneven | 0.795 ± 0.026 | 0.912 ± 0.026 | 0.912 ± 0.026 |

## One style never seen in training (transfer + noise_bic, K* = 5): right number of styles

| hidden_style | N=10 | N=25 | N=50 | N=100 |
|---|---|---|---|---|
| aggro | 0.867 ± 0.070 | 0.989 ± 0.035 | 0.989 ± 0.035 | 0.978 ± 0.047 |
| control | 0.689 ± 0.102 | 0.989 ± 0.035 | 0.944 ± 0.079 | 0.978 ± 0.047 |
| fatigue | 0.911 ± 0.047 | 0.989 ± 0.035 | 0.989 ± 0.035 | 0.978 ± 0.047 |
| midrange | 0.800 ± 0.126 | 0.900 ± 0.063 | 0.989 ± 0.035 | 0.967 ± 0.054 |
| ramp | 0.867 ± 0.070 | 0.989 ± 0.035 | 0.967 ± 0.054 | 1.000 ± 0.000 |

## One style never seen in training (transfer + noise_bic, K* = 5): ARI

| hidden_style | N=10 | N=25 | N=50 | N=100 |
|---|---|---|---|---|
| aggro | 0.733 ± 0.012 | 0.908 ± 0.009 | 0.973 ± 0.008 | 0.996 ± 0.003 |
| control | 0.688 ± 0.013 | 0.884 ± 0.008 | 0.960 ± 0.006 | 0.990 ± 0.009 |
| fatigue | 0.713 ± 0.011 | 0.911 ± 0.010 | 0.974 ± 0.008 | 0.996 ± 0.005 |
| midrange | 0.687 ± 0.009 | 0.876 ± 0.010 | 0.957 ± 0.011 | 0.984 ± 0.009 |
| ramp | 0.711 ± 0.011 | 0.897 ± 0.007 | 0.963 ± 0.007 | 0.995 ± 0.007 |
