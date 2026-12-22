"""
Robustness experiments for the paper: repeated splits, simple baselines, ablation.

Reads out/features.csv only (no raw logs needed). Writes:
  out/cog_repeated.csv   every (protocol, feature set, N, seed, fold) score
  out/cog_ablation.csv   the same, with one feature group removed at a time
  out/cog_summary.md     the tables

Protocols
  mixed   50/50 split of games, decks mixed inside a fingerprint
  within  50/50 split inside one deck                    (9 folds)
  LODO    train on 8 decks, test on the unseen 9th       (9 folds)
  LOAO    hold out a whole deck family                   (4 folds)

A fingerprint is the mean of N games of one agent style. Except in `mixed`, all
N games also share one deck. TEST fingerprints never share a game. TRAIN
fingerprints are resampled from training games only, so LDA has enough points
at large N. The scaler, the NaN fill and the LDA see training games only.
`+deckz` z-scores each deck by its own unlabeled games. For an unseen deck these
are the test games, so in LODO/LOAO it is transductive.

LDA    supervised.
KMeans k=5. mixed/within: clusters the test fingerprints directly.
       LODO/LOAO: centroids fit on the training decks, applied to the unseen deck.

Each seed redraws the split (mixed, within) or an 80% subset of the training
games (LODO, LOAO), and all fingerprints. Chance: accuracy 0.20, ARI 0.

Usage:  python cog_experiments.py [n_seeds]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
DROP = ["ch_n_options", "ch_face_dilemma_rate", "ch_hero_attack_face_pref"]
TRAIN_FPS = 2000                       # training fingerprints per style
KM_FIT = 4000                          # most points a KMeans fit uses
NS = {"mixed": (1, 5, 10, 25, 50, 120), "within": (1, 5, 10, 25, 50),
      "LODO": (1, 5, 10, 25, 50), "LOAO": (1, 5, 10, 25, 50)}

GROUPS = {
    "attack / face": ["ch_face_pref", "ch_attack_engage", "raw_face_dmg_per_turn",
                      "raw_face_attack_ratio", "raw_attacks_per_turn"],
    "attack target": ["ch_target_atk_pct", "ch_target_hp_pct"],
    "hero power": ["ch_heropower_pref", "ch_hp_over_play", "raw_hero_power_per_turn"],
    "mana / card cost": ["ch_cost_pct", "ch_max_cost_pref", "ch_mana_commit", "raw_avg_card_cost",
                         "raw_max_card_cost", "raw_mana_spent", "raw_mana_spent_per_turn",
                         "raw_mana_floated_per_turn"],
    "card play": ["ch_play_pref", "ch_pass_with_play", "ch_minion_play_pref", "raw_cards_per_turn",
                  "raw_minion_frac", "raw_first_minion_turn"],
    "board / trades": ["raw_board_size_mean", "raw_opp_minions_killed_per_turn",
                       "raw_own_turn_minions_lost_per_turn"],
    "own-turn damage / heal": ["raw_own_turn_dmg_taken_per_turn", "raw_own_turn_heal_per_turn"],
    "game length": ["raw_n_turns", "raw_n_decisions", "raw_deck_count_end"],
}

# These see only the player's own turns: damage taken, minions lost and healing during the opponent's turn
# are not counted (v2_features.py reads P1's decision records only). A fix needs the raw logs.
OWN_TURN = ["raw_own_turn_dmg_taken_per_turn", "raw_own_turn_minions_lost_per_turn", "raw_own_turn_heal_per_turn"]
# Same limit: enemy minions that die during the opponent's turn are not counted.
KILLS = ["raw_opp_minions_killed_per_turn"]

df = pd.read_csv(os.path.join(OUT, "features.csv")).dropna(subset=["style", "deck"]).reset_index(drop=True)
RAW = [c for c in df.columns if c.startswith("raw_")]
CH = [c for c in df.columns if c.startswith("ch_") and c not in DROP]
Y = df["style"].astype("category").cat.codes.to_numpy()
DECK = df["deck"].astype("category").cat.codes.to_numpy()
FAM = df["deck_family"].astype("category").cat.codes.to_numpy()

SETS = {                               # name -> (columns, per-deck z-score?)
    "win only": (["won"], False),
    "length only": (["n_turns_total"], False),
    "win+length": (["won", "n_turns_total"], False),
    "win+length+deckz": (["won", "n_turns_total"], True),
    "raw": (RAW, False),
    "choice": (CH, False),
    "raw+choice": (RAW + CH, False),
    "raw+deckz": (RAW, True),
    "choice+deckz": (CH, True),
    "raw+choice+deckz": (RAW + CH, True),
    "raw+deckz, no own-turn": ([c for c in RAW if c not in OWN_TURN], True),
    "raw+choice+deckz, no own-turn": ([c for c in RAW + CH if c not in OWN_TURN], True),
}


def prep(cols, deckz, tr, te):
    A, B = df.loc[tr, cols].to_numpy(float, copy=True), df.loc[te, cols].to_numpy(float, copy=True)
    if deckz:
        A0 = A.copy()
        for d in np.unique(DECK[tr]):
            m = DECK[tr] == d
            sd = np.nanstd(A0[m], 0); sd[sd == 0] = np.nan
            A[m] = (A0[m] - np.nanmean(A0[m], 0)) / sd
        B0 = B.copy()
        for d in np.unique(DECK[te]):
            m = DECK[te] == d
            seen = DECK[tr] == d
            ref = A0[seen] if seen.any() else B0[m]
            sd = np.nanstd(ref, 0); sd[sd == 0] = np.nan
            B[m] = (B0[m] - np.nanmean(ref, 0)) / sd
    fill = np.nan_to_num(np.nanmean(A, 0))
    A, B = np.where(np.isnan(A), fill, A), np.where(np.isnan(B), fill, B)
    sc = StandardScaler().fit(A)
    return sc.transform(A), sc.transform(B)


def train_fps(X, y, g, N, rng):
    if N == 1:
        return X, y
    keys = np.unique(np.c_[y, g], axis=0)
    per = TRAIN_FPS // max(1, len(np.unique(g)))
    P, L = [], []
    for s, d in keys:
        i = np.flatnonzero((y == s) & (g == d))
        P.append(X[rng.choice(i, (per, N))].mean(1)); L.append(np.full(per, s))
    return np.vstack(P), np.concatenate(L)


def test_fps(X, y, g, N, rng):
    if N == 1:
        return X, y
    P, L = [], []
    for s, d in np.unique(np.c_[y, g], axis=0):
        i = rng.permutation(np.flatnonzero((y == s) & (g == d)))
        k = len(i) // N
        P.append(X[i[:k * N]].reshape(k, N, -1).mean(1)); L.append(np.full(k, s))
    return np.vstack(P), np.concatenate(L)


def folds(protocol, seed):
    rng = np.random.default_rng(1000 + seed)
    if protocol in ("mixed", "within"):
        half = np.zeros(len(df), bool)
        for s, d in np.unique(np.c_[Y, DECK], axis=0):
            i = rng.permutation(np.flatnonzero((Y == s) & (DECK == d)))
            half[i[:len(i) // 2]] = True
        if protocol == "mixed":
            yield "all", np.flatnonzero(half), np.flatnonzero(~half)
        else:
            for d, name in enumerate(df["deck"].astype("category").cat.categories):
                yield name, np.flatnonzero(half & (DECK == d)), np.flatnonzero(~half & (DECK == d))
    else:
        col, cats = ((DECK, df["deck"]) if protocol == "LODO" else (FAM, df["deck_family"]))
        keep = rng.random(len(df)) < 0.8
        for c, name in enumerate(cats.astype("category").cat.categories):
            yield name, np.flatnonzero(keep & (col != c)), np.flatnonzero(col == c)


def run(protocol, seed, name, cols, deckz, Ns, kmeans=True):
    rows = []
    for fold, tr, te in folds(protocol, seed):
        A, B = prep(cols, deckz, tr, te)
        gtr = np.zeros(len(tr), int) if protocol == "mixed" else DECK[tr]
        gte = np.zeros(len(te), int) if protocol == "mixed" else DECK[te]
        for N in Ns:
            rng = np.random.default_rng([seed, N])       # same games for every feature set
            Xa, ya = train_fps(A, Y[tr], gtr, N, rng)
            Xb, yb = test_fps(B, Y[te], gte, N, rng)
            p = LinearDiscriminantAnalysis().fit(Xa, ya).predict(Xb)
            km = np.nan
            if kmeans:
                k = KMeans(5, n_init=10, random_state=seed)
                Xk = Xa if protocol in ("LODO", "LOAO") else Xb
                if len(Xk) > KM_FIT:                     # speed only: fit on a random subset, label all
                    Xk = Xk[rng.choice(len(Xk), KM_FIT, replace=False)]
                q = k.fit(Xk).predict(Xb)
                km = adjusted_rand_score(yb, q)
            rows.append(dict(protocol=protocol, features=name, N=N, seed=seed, fold=fold, n_test=len(yb),
                             lda_acc=accuracy_score(yb, p), lda_ari=adjusted_rand_score(yb, p), kmeans_ari=km))
    return rows


def table(d, metric, protocol, order):
    """Mean over folds, then mean +- SD over seeds."""
    s = d[d.protocol == protocol].groupby(["features", "N", "seed"])[metric].mean()
    g = s.groupby(["features", "N"]).agg(["mean", "std"])
    t = g.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1).unstack("N").reindex(order)
    head = "| features | " + " | ".join(f"N={n}" for n in t.columns) + " |"
    return "\n".join([head, "|" + "---|" * (len(t.columns) + 1)] +
                     [f"| {i} | " + " | ".join(r) + " |" for i, r in zip(t.index, t.values)])


NOTES = """
## Main findings

- Best set (raw+choice+deckz), unseen deck family, N=10: LDA accuracy 0.858, against 0.761 for raw+deckz. It wins
  on every held-out family and every held-out deck, at every N tested.
- Win and length alone reach LDA ARI 0.68 at N=120 with decks mixed, so a high score at large N is weak evidence by itself.
- KMeans centroids do not transfer well to an unseen deck family (ARI 0.44 at N=50 for the best set).
- Ablation: on unseen families at N=10, attack target matters most (-0.042), then board/trades (-0.030) and
  attack/face (-0.027). Hero power adds nothing.
- Without the 3 own-turn features (see Limits), on unseen families at N=10, the best set gets 0.850 instead of 0.858 and
  raw+deckz gets 0.738 instead of 0.761. The best set without them still beats raw+deckz with them on every held-out
  family and deck, at every N tested. Also dropping minions killed gives 0.841.

## Limits

- SD over seeds shows sampling noise only. Differences between decks are larger: see the `fold` column in the CSVs.
- `deckz` on an unseen deck uses the test games of that deck (no labels), which here hold all 5 styles in equal number.
- A fingerprint assumes its N games are known to come from one player.
- Own damage taken, own minions lost and healing (`raw_own_turn_*`) count only what happens on the player's own turns,
  so damage taken on the opponent's turn is missing. `raw_opp_minions_killed_per_turn` has the same limit. The raw logs
  no longer exist, so this cannot be recomputed.

## Missing values

`v2_cross_deck.py` used to average N games before filling missing values, so one missing game made the whole averaged
feature missing. At N=10 this blanked about 76% of the attack-target values and 36% of `ch_face_pref`. It was fixed on
2026-12-22 (mean -> nanmean). This script fills first, then averages, so it never had the problem.
Leave-one-family-out accuracy of `v2_cross_deck.py` at N=10:

| features | before | after |
|---|---|---|
| raw | 0.517 | 0.509 |
| raw+deckz | 0.760 | 0.762 |
| choice | 0.527 | 0.671 |
| choice+deckz | 0.617 | 0.782 |
| raw+choice | 0.607 | 0.640 |
| raw+choice+deckz | 0.812 | 0.849 |
"""


def main():
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
    full = RAW + CH
    assert sorted(sum(GROUPS.values(), [])) == sorted(full), "feature groups must cover every feature once"

    jobs = [(p, s, n, c, z, NS[p]) for p in NS for s in seeds for n, (c, z) in SETS.items()]
    res = pd.DataFrame(sum(Parallel(-1)(delayed(run)(*j) for j in jobs), []))
    res.to_csv(os.path.join(OUT, "cog_repeated.csv"), index=False)

    abl = {"all features": full}
    abl.update({f"without {g}": [c for c in full if c not in cs] for g, cs in GROUPS.items()})
    abl["without the 3 own-turn features"] = [c for c in full if c not in OWN_TURN]
    abl["without the 3 own-turn features and minions killed"] = [c for c in full if c not in OWN_TURN + KILLS]
    jobs = [(p, s, n, c, True, (1, 10), False) for p in ("within", "LOAO") for s in seeds for n, c in abl.items()]
    ab = pd.DataFrame(sum(Parallel(-1)(delayed(run)(*j) for j in jobs), []))
    ab.to_csv(os.path.join(OUT, "cog_ablation.csv"), index=False)

    md = ["# Repeated splits, baselines and ablation", "",
          f"Made by `cog_experiments.py`. {len(seeds)} seeds. Values are mean ± SD over seeds, after averaging "
          "over folds. N = games averaged per fingerprint. Chance: accuracy 0.20, ARI 0.", ""]
    for p in NS:
        for m, t in (("lda_ari", "LDA ARI"), ("kmeans_ari", "KMeans ARI"), ("lda_acc", "LDA accuracy")):
            md += [f"## {p}: {t}", "", table(res, m, p, list(SETS)), ""]
    for p in ("within", "LOAO"):
        md += [f"## Ablation, {p}: LDA accuracy (raw+choice+deckz)", "", table(ab, "lda_acc", p, list(abl)), ""]
    md.append(NOTES.strip() + "\n")              # written by hand from the 10-seed run
    with open(os.path.join(OUT, "cog_summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
