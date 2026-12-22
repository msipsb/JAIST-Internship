"""
What if the new deck's players are not spread evenly over the 5 styles?

The main result (LOAO in cog_experiments.py: LDA, a deck family never seen in training) scales
every feature by the new deck's own unlabeled games. Those games held all 5 styles in equal
number. Here only that pool of games changes. The training decks, the trained LDA and the test
fingerprints stay the same in every condition, so any change comes from the scaling.

Pools (drawn separately for each new deck)
  all games         all games of the deck, about 900 per style: the main result
  equal, 900        900 games, 180 per style: shows the effect of a smaller pool alone
  one style 40/60/80%   900 games, one style has that share, the other 4 split the rest
                        (each of the 5 styles takes a turn)
  random mix        900 games, shares drawn at random, any mix equally likely (10 draws)
  4/3/2/1 styles    900 games in equal shares, the other styles are missing
                        (every possible choice of styles)

Scores. Recall is measured for each style on all of its test fingerprints. Then
  accuracy, styles equal    plain mean of the recalls of the styles in the pool
  accuracy, as mixed        the same recalls weighted by the pool's shares: the share of players
                            named correctly if the players come in that mix
Styles that are missing from the pool are not scored. The LDA is not told that they are missing;
the `told` columns show what happens if it is.

Reads out/features.csv. Writes out/uneven_styles.csv.gz (every score),
out/uneven_styles_summary.md and out/fig_uneven_styles.png.

Usage:  python uneven_styles.py [n_seeds]     default 10, about 20 seconds on 4 cores
        python uneven_styles.py summary       remake the tables only
"""
import itertools
import os
import sys

import cog_experiments as cog                    # first: it limits the threads per process
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

NS = (1, 10, 25, 50)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
POOL = 900                                       # games in every pool except `all games`
RANDOM_MIXES = 10
FAMS = list(cog.df["deck_family"].astype("category").cat.categories)
DECKS = list(cog.df["deck"].astype("category").cat.categories)
STYLES = list(cog.df["style"].astype("category").cat.categories)
FSETS = {"raw+choice+deckz": True, "raw+deckz": True, "raw+choice": False, "choice": False}  # -> uses the pool?


def mean_sd(X):
    sd = np.nanstd(X, 0)
    sd[sd == 0] = np.nan
    return np.nanmean(X, 0), sd


class Prep:
    """cog_experiments.prep in two steps, so that the new deck's mean and SD can come from any pool."""

    def __init__(self, cols, deckz, tr):
        A = cog.df.loc[tr, cols].to_numpy(float, copy=True)
        if deckz:
            for d in np.unique(cog.DECK[tr]):
                m = cog.DECK[tr] == d
                mu, sd = mean_sd(A[m])
                A[m] = (A[m] - mu) / sd
        self.fill = np.nan_to_num(np.nanmean(A, 0))
        self.sc = StandardScaler().fit(np.where(np.isnan(A), self.fill, A))
        self.A = self.sc.transform(np.where(np.isnan(A), self.fill, A))

    def new(self, X, pool=None):
        if pool is not None:
            mu, sd = mean_sd(pool)
            X = (X - mu) / sd
        return self.sc.transform(np.where(np.isnan(X), self.fill, X))


def test_sets(y, g, N, rng):
    """The games of each test fingerprint: same draws, same order as cog_experiments.test_fps."""
    if N == 1:
        return np.arange(len(y))[:, None]
    out = []
    for s, d in np.unique(np.c_[y, g], axis=0):
        i = rng.permutation(np.flatnonzero((y == s) & (g == d)))
        out.append(i[:len(i) // N * N].reshape(-1, N))
    return np.vstack(out)


def pools(rng):
    """-> (condition, which style(s), shares of the 5 styles)"""
    yield "equal, 900", "", np.full(5, 0.2)
    for p in (0.4, 0.6, 0.8):
        for s in range(5):
            w = np.full(5, (1 - p) / 4)
            w[s] = p
            yield f"one style {p:.0%}", STYLES[s], w
    for i in range(RANDOM_MIXES):
        yield "random mix", str(i), rng.dirichlet(np.ones(5))
    for k in (4, 3, 2, 1):
        for c in itertools.combinations(range(5), k):
            w = np.zeros(5)
            w[list(c)] = 1 / k
            yield f"{k} style{'s' * (k > 1)}", "+".join(STYLES[s] for s in c), w


def run(fset, seed, fam):
    cols, deckz = cog.SETS[fset]
    keep = np.random.default_rng(1000 + seed).random(len(cog.df)) < 0.8      # as cog.folds
    tr, te = np.flatnonzero(keep & (cog.FAM != fam)), np.flatnonzero(cog.FAM == fam)
    P = Prep(cols, deckz, tr)
    y, g = cog.Y[te], cog.DECK[te]
    models = {}
    for N in NS:
        rng = np.random.default_rng([seed, N])                               # as cog.run
        X, yy = cog.train_fps(P.A, cog.Y[tr], cog.DECK[tr], N, rng)
        models[N] = LinearDiscriminantAnalysis().fit(X, yy), test_sets(y, g, N, rng)
    rows = []
    for d in np.unique(g):
        mine = np.flatnonzero(g == d)
        R = cog.df.loc[te[mine], cols].to_numpy(float)
        rng = np.random.default_rng([seed, int(d), 3])
        todo = [("all games", "", np.bincount(y[mine], minlength=5) / len(mine), slice(None))]
        for cond, which, w in (pools(rng) if FSETS[fset] else ()):
            pick = [rng.permutation(np.flatnonzero(y[mine] == s))[:round(POOL * w[s])] for s in range(5)]
            i = np.concatenate(pick)
            todo.append((cond, which, np.array([len(q) for q in pick]) / len(i), i))
        Z = np.full((len(te), len(cols)), np.nan)
        for cond, which, w, i in todo:
            Z[mine] = P.new(R, R[i] if deckz else None)
            for N, (lda, sets) in models.items():
                own = sets[g[sets[:, 0]] == d]
                D, t = lda.decision_function(Z[own].mean(1)), y[own[:, 0]]
                hit = D.argmax(1) == t
                hit_told = np.where(w > 0, D, -np.inf).argmax(1) == t
                rows.append(dict(features=fset, N=N, seed=seed, family=FAMS[fam], deck=DECKS[d], pool=cond, which=which,
                                 **{f"share_{s}": w[k] for k, s in enumerate(STYLES)},
                                 **{f"recall_{s}": hit[t == k].mean() for k, s in enumerate(STYLES)},
                                 **{f"told_{s}": hit_told[t == k].mean() for k, s in enumerate(STYLES)}))
    return rows


# ---------------------------------------------------------------- tables and figure

ORDER = ["all games", "equal, 900", "one style 40%", "one style 60%", "one style 80%", "random mix",
         "4 styles", "3 styles", "2 styles", "1 style"]
NEW, OLD, PLAIN = "raw+choice+deckz", "raw+deckz", "raw+choice"


def load():
    """One row per pool, with the scores of the new features, the old ones, and no scaling side by side."""
    d = pd.read_csv(os.path.join(OUT, "uneven_styles.csv.gz"), keep_default_na=False)
    W = d[[f"share_{s}" for s in STYLES]].to_numpy()
    here = W > 0

    def both(R):
        R = np.where(here, R, 0)
        return R.sum(1) / here.sum(1), (R * W).sum(1)

    d["acc"], d["acc_mix"] = both(d[[f"recall_{s}" for s in STYLES]].to_numpy())
    d["told"], _ = both(d[[f"told_{s}" for s in STYLES]].to_numpy())
    key = ["N", "seed", "deck"]
    for f in (PLAIN, "choice"):                            # no scaling: the pool changes nothing but which styles count
        b = d[d.features == f].set_index(key)[[f"recall_{s}" for s in STYLES]]
        d[f"acc {f}"], d[f"acc_mix {f}"] = both(b.loc[pd.MultiIndex.from_frame(d[key])].to_numpy())
    d["biggest"] = W.max(1)
    return d[d.features.isin([NEW, OLD])].copy()


def mean(d, col, by=("pool",)):
    """Mean over the pools of a condition, then decks, then the 4 families. -> one value per seed"""
    by = list(by)
    m = d.groupby([*by, "seed", "family", "deck"])[col].mean()
    return m.groupby([*by, "seed", "family"]).mean().groupby([*by, "seed"]).mean()


def pm(s, by="pool"):
    g = s.groupby(by).agg(["mean", "std"])
    return g.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1)


def md_table(t, first):
    return "\n".join([f"| {first} | " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * (len(t.columns) + 1)] +
                     [f"| {i} | " + " | ".join(map(str, r)) + " |" for i, r in zip(t.index, t.values)])


NOTES = """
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
"""


def figure():
    import matplotlib.pyplot as plt
    d = load()
    d = d[d.N == 10]
    lines = [(NEW, "acc", "New features, scaled", "#0B5FA5", "o", "-", 2.0, -0.06),
             (OLD, "acc", "Old features, scaled", "#A65E1A", "^", ":", 1.6, 0.06),
             (NEW, f"acc {PLAIN}", "New features, not scaled", "#6B6B6B", "s", "--", 1.3, 0.0)]
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "legend.fontsize": 8,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained", sharey=True)
    for a, conds, ticks, xl, title in (
            (ax[0], ["equal, 900", "one style 40%", "one style 60%", "one style 80%"], ["20\n(equal)", 40, 60, 80],
             "Share of the most common style (%)", "Accuracy falls as one style dominates"),
            (ax[1], ["equal, 900", "4 styles", "3 styles", "2 styles", "1 style"], [5, 4, 3, 2, 1],
             "Styles present in the new deck's games", "It falls to chance as styles go missing")):
        for f, col, name, color, mk, ls, lw, dx in lines:
            s = d[d.features == f]
            m = mean(s, col).groupby("pool").mean()[conds]
            k = s.groupby(["pool", "deck"])[col].mean().groupby("pool").agg(["min", "max"]).loc[conds]
            if col != "acc":                               # does not depend on the pool: a band instead of bars
                a.fill_between([-0.3, len(conds) - 0.7], k["min"].iloc[0], k["max"].iloc[0], color="#EDEDED", lw=0, zorder=0)
                a.plot(range(len(conds)), m, color=color, marker=mk, ls=ls, lw=lw, ms=4, label=name)
                continue
            a.errorbar(np.arange(len(conds)) + dx, m, [m - k["min"], k["max"] - m], color=color, marker=mk, ls=ls, lw=lw, ms=4,
                       elinewidth=0.7, capsize=2, label=name)
        a.axhline(0.2, color="#9A9A9A", lw=0.8, zorder=0)
        a.set(xticks=range(len(conds)), xticklabels=ticks, xlabel=xl, ylim=(0, 1))
        a.set_title(title, loc="left")
    ax[1].text(-0.2, 0.185, "chance", va="top", fontsize=8, color="#6B6B6B")
    ax[0].set_ylabel("Accuracy, styles equal")
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, loc="outside upper center", ncols=3, handlelength=2.8)
    for a, k in zip(ax, "ab"):
        a.annotate(k, (0, 1), xycoords="axes fraction", xytext=(-20, 6), textcoords="offset points", fontweight="bold", fontsize=10)
    fig.savefig(os.path.join(OUT, "fig_uneven_styles.png"), dpi=300)
    return fig


def summarize():
    d = load()
    ten = d[d.N == 10]
    new, old = ten[ten.features == NEW], ten[ten.features == OLD]
    md = ["# A new deck whose styles are uneven", "",
          f"Made by `uneven_styles.py`. {d.seed.nunique()} seeds, 9 decks, LDA, held-out deck families. Values are mean ± SD over "
          "seeds, after averaging over the pools of a condition, the decks and the 4 families. N = games averaged per "
          "fingerprint. Chance: accuracy 0.20. Figure: `fig_uneven_styles.png` (N=10; bars and gray band = lowest to highest "
          "of the 9 decks).", "", NOTES.strip(), ""]

    t = pd.DataFrame({"new features, scaled": pm(mean(new, "acc")), "old features, scaled": pm(mean(old, "acc")),
                      "new features, not scaled": pm(mean(new, f"acc {PLAIN}")),
                      "choice only, not scaled": pm(mean(new, "acc choice"))}).reindex(ORDER)
    md += ["## N=10, accuracy with every present style counted equally", "", md_table(t, "pool"), ""]
    t = pd.DataFrame({"new features, scaled": pm(mean(new, "acc_mix")), "old features, scaled": pm(mean(old, "acc_mix")),
                      "new features, not scaled": pm(mean(new, f"acc_mix {PLAIN}")),
                      "always answer the most common style": pm(mean(new, "biggest"))}).reindex(ORDER)
    md += ["## N=10, accuracy with styles weighted as they are in the pool", "", md_table(t, "pool"), ""]

    k = pd.concat([new.set_index(["seed", "deck", "pool", "which"])[["family", "acc", f"acc {PLAIN}"]],
                   old.set_index(["seed", "deck", "pool", "which"])["acc"].rename("old")], axis=1).groupby(["pool", "deck"])[
        ["acc", f"acc {PLAIN}", "old"]].mean()
    t = pd.DataFrame({"new beats old": (k.acc > k.old).groupby("pool").sum().astype(str) + " of 9",
                      "new - old": pm(mean(new, "acc") - mean(old, "acc")),
                      "scaled beats not scaled": (k.acc > k[f"acc {PLAIN}"]).groupby("pool").sum().astype(str) + " of 9",
                      "worst deck": k.acc.groupby("pool").min().map("{:.3f}".format),
                      "best deck": k.acc.groupby("pool").max().map("{:.3f}".format)}).reindex(ORDER)
    md += ["## N=10, by deck (new features, scaled)", "", md_table(t, "pool"), ""]

    for f, name in ((NEW, "new features"), (OLD, "old features")):
        t = pm(mean(d[d.features == f], "acc", ("pool", "N")), ["pool", "N"]).unstack("N").reindex(ORDER)
        t.columns = [f"N={n}" for n in t.columns]
        md += [f"## Every N, {name}, scaled, present styles counted equally", "", md_table(t, "pool"), ""]

    one = new[new.pool.isin(["all games", "one style 40%", "one style 60%", "one style 80%", "1 style"])]
    rows = {}
    for s in STYLES:
        rows[s] = [f"{mean(one[(one.pool == p) & ((one.which == s) | (p == 'all games'))], f'recall_{s}').mean():.3f}"
                   for p in ("all games", "one style 40%", "one style 60%", "one style 80%", "1 style")]
    md += ["## N=10, how often the common style itself is recognized (new features, scaled)", "",
           md_table(pd.DataFrame(rows, index=["equal", "40%", "60%", "80%", "100%"]).T, "common style"), ""]
    t = mean(new[new.pool.isin(ORDER[2:5])], "acc", ("which", "pool")).groupby(["which", "pool"]).mean().unstack().map("{:.3f}".format)
    md += ["## N=10, accuracy over all 5 styles, by which style is common (new features, scaled)", "", md_table(t, "common style"), ""]

    m = new[new.pool.isin(ORDER[6:])]
    t = pd.DataFrame({"not told (main)": pm(mean(m, "acc")), "told which styles are present": pm(mean(m, "told"))}).reindex(ORDER[6:])
    md += ["## N=10, missing styles: what if the LDA is told which styles are present?", "",
           "With 1 style, being told gives the answer away.", "", md_table(t, "pool"), ""]
    t = mean(m, "acc", ("pool", "which")).groupby(["pool", "which"]).mean().rename("acc").map("{:.3f}".format).reset_index()
    t["n"] = t.pool.map(ORDER.index)
    t = t.sort_values(["n", "acc"]).set_index("which")[["pool", "acc"]]
    md += ["## N=10, missing styles: every choice of styles (new features, scaled)", "", md_table(t, "styles present"), ""]

    r = new[new.pool == "random mix"]
    b = pd.cut(r.biggest, [0, 0.3, 0.4, 0.5, 0.6, 0.7, 1], labels=["under 30%", "30-40%", "40-50%", "50-60%", "60-70%", "over 70%"])
    g = r.assign(b=b).groupby("b", observed=True)
    t = pd.DataFrame({"pools": g.size(), "new features, scaled": g.acc.mean().round(3),
                      "new features, not scaled": g[f"acc {PLAIN}"].mean().round(3),
                      "scaling helps in": g.apply(lambda x: f"{(x.acc > x[f'acc {PLAIN}']).mean():.0%}")})
    md += ["## N=10, random mixes, by the share of the most common style", "",
           "Unlike in the other tables, every pool counts once here, so families with more decks weigh more.", "", md_table(t, "most common style"), ""]
    with open(os.path.join(OUT, "uneven_styles_summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))


def main():
    if sys.argv[1:] == ["summary"]:                            # remake the tables from the saved scores
        summarize()
        return figure()
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
    jobs = [(f, s, a) for f in FSETS for s in seeds for a in range(len(FAMS))]
    res = pd.DataFrame(sum(Parallel(-1, verbose=1)(delayed(run)(*j) for j in jobs), []))
    res.round(5).to_csv(os.path.join(OUT, "uneven_styles.csv.gz"), index=False)
    summarize()
    figure()


if __name__ == "__main__":
    main()
