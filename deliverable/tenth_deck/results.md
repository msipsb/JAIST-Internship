# The tenth deck: result

Anyfin Murloc Paladin, 4,499 games, played after the method was finished. Plan: `test-plan.md`. All tables: `results/summary.md`.

## In short

**The method works on the new deck without any change.** With 10 games per player it names 88% of the players correctly, against
80% with raw features only. The planned mark for success is met: better than raw, and not below the lowest old deck.

| Accuracy, main test (trained on 8 old decks, no combo deck) | N=1 | N=5 | N=10 | N=25 | N=50 |
|---|---|---|---|---|---|
| All features | 0.540 | 0.797 | **0.879** | 0.956 | 0.985 |
| Raw features | 0.434 | 0.686 | **0.798** | 0.900 | 0.947 |
| Nine old decks, all features: mean (lowest to highest) | 0.532 (0.459-0.585) | | 0.865 (0.744-0.921) | 0.944 (0.832-0.985) | 0.971 (0.857-0.999) |

The lead at N=10 is 0.081 (0.067 to 0.102 over the 10 random splits; the old decks have 0.103 on average). Trained on all nine old
decks: 0.891 against 0.793.

## Planned tests

**Engine check: passed, before the new deck was played.** 4,050 games of the nine old decks were played again on the rebuilt SabberStone.

| Rule | Value | Limit |
|---|---|---|
| A classifier tells old and new games apart (AUC, 0.50 = it cannot) | 0.495 | 0.55 |
| Largest mean shift of a feature | 0.042 SD | 0.10 SD |
| Main test on new against old games of the old decks | 0.866 and 0.856 | 0.03 apart |

**Uneven styles, N=10.** The same picture as on the old decks: uneven styles hurt, and the fixes have a price.

| | even mix | one style 40% | 60% | 80% | 4 styles | 3 | 2 | 1 |
|---|---|---|---|---|---|---|---|---|
| No fix | 0.878 | 0.832 | 0.692 | 0.574 | 0.802 | 0.673 | 0.470 | 0.195 |
| Strong fix | 0.839 | 0.839 | 0.843 | 0.852 | 0.827 | 0.805 | 0.798 | 0.646 |
| Careful fix | 0.865 | 0.840 | 0.739 | 0.625 | 0.812 | 0.720 | 0.553 | 0.259 |
| No scaling | 0.738 | 0.738 | 0.738 | 0.738 | 0.738 | 0.738 | 0.738 | 0.738 |

The strong fix costs 0.04 on the even mix. No scaling is still better when only one style is present. It is also better than the
careful fix at 80% and with 3 or fewer styles, and equal to it at 60%.

**No labels (noise scaling and gap statistic).**

| | N=10 | N=25 | N=50 |
|---|---|---|---|
| Right number of styles, all games | 98% | 100% | 98% |
| Right number of styles, 18 players per style | 88% | 96% | 98% |
| ARI with 5 styles, all games: grouping / trained classifier | 0.949 / 0.756 | 1.000 / 0.933 | 1.000 / 0.972 |
| ARI with 5 styles, 18 players per style: grouping / trained classifier | 0.738 / 0.781 | 1.000 / 0.920 | 1.000 / 0.972 |

With 18 players per style, 10 games and all five styles present, grouping is ahead of the trained classifier in 8 of 10 runs (median ARI 0.945
against 0.781). Its mean is lower only because it finds a single group in the other two runs, which gives an ARI of 0. The nine old decks
are different: there the classifier is ahead in 53 of 90 runs, and grouping never fell to a single group.

## Extra (not in the plan, no pass mark)

The code was written before the new deck was played. The scores were seen once and nothing was changed.

- **Aggro is always named correctly**, fatigue 96%, midrange 83%, control 82%, ramp 79%. The hard styles are the same as before, but the
  mistakes differ: 18% of ramp players are called control, and 12% of control players are called fatigue.
- **The attack target features matter most again**: without them accuracy falls by 0.043. Without attack and face features: 0.030. Without board
  and trade features: 0.023. Without mana and card cost features it rises by 0.015.
- **On one measure of stability, the choice features are not better than the raw ones.** The style pattern of this deck (the five style means of
  each feature, scaled by deck) agrees with the average old deck with correlation 0.74 for choice features and 0.86 for raw features. The raw ones
  are also ahead on 8 of the 9 old decks (all but Miracle Pirate Rogue). So the paper should not explain the gain by "choice features are more
  stable" alone. What the tests show is that both kinds together are better than raw alone.

## Limits

- **It is one deck.** It shows that the method does not fail on this new deck, not that it works on every deck.
- **Engine errors: 427 of 4,926 tries (8.7%) stopped with an error** and were played again, as in the first data. One ramp game failed five times and is
  missing. It is mostly one bug of SabberStone when minions are placed. The old decks had far fewer errors: 0.6% of the tries in
  the replay (23 of 4,073) and 0.8% in the first data (320 of 40,812). Murloc Druid was hit most there: 3.5% of the tries in the first data, by style
  0.3% (aggro), 3.5% (control), 3.3% (fatigue), 4.1% (midrange) and 6.0% (ramp). Source: the last output of `../log_v2/run_batch_v2.ipynb`,
  errors divided by games plus errors.
  On the new deck it is not even over styles: 4% of aggro tries and 15% of ramp tries. So games that would have run into this bug are missing
  from the test. The effect was not measured directly. A later, unplanned check removed up to twice as many more games of the same kind (the
  longest ones, for example): accuracy with all features moved by at most 0.02 and the lead over raw features did not shrink.
- **SabberStone is not fully unchanged**: Bear Trap was made to work (see the plan). This is a card of one of the nine opponents.
- **The setting of the careful fix is not stable.** With the same 8 training decks, the paper's run picked another setting (reweight, 20 rounds) because
  the random draw of training games was different. That setting gives 0.852 (even mix), 0.841 (60%) and 0.814 (80%) here.
- The styles are AI agents, not people.
