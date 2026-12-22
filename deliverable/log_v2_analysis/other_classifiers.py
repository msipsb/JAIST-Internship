"""
Is LDA the reason for the main result? The same test with six other classifiers.

Splits, features, per-deck z-score and fingerprints all come from cog_experiments.py
(LOAO: hold out a whole deck family), so the LDA row here is the LDA row there.
Every classifier gets the same training and test fingerprints.

Two scores for each fitted model
  unseen   the held-out deck family (the main result of the paper)
  seen     the training decks, but only the 20% of games that were left out of training
A model that learns the training decks too closely has a high `seen` and a low `unseen`.

Settings. LDA has none to set. For the others a small grid is tried, and the setting is
chosen without the held-out family: each of the 3 training families is held out in turn,
the model is trained on the other 2, and the setting with the best mean accuracy wins.
This is done for each held-out family, feature set and N (seed 0 only).

At N=1 the training games are cut to 10,000 (a random subset, the same for every
classifier), because the SVM is too slow on all of them. So LDA at N=1 can differ a
little from cog_summary.md.

Reads out/features.csv. Writes out/other_classifiers.csv (every score),
out/other_classifiers_settings.csv (the grid scores), out/other_classifiers_summary.md and
out/fig_other_classifiers.png.

Usage:  python other_classifiers.py [n_seeds]     default 10, about 30 minutes on 4 cores
        python other_classifiers.py summary       remake the tables only
        Set COG_CACHE to a folder to keep finished runs, so that a stopped run can go on.
"""
import os
import sys
import warnings

import cog_experiments as cog                    # first: it limits the threads per process
import numpy as np
import pandas as pd
from joblib import Memory, Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

NS = (1, 10, 25, 50)
CAP = 10000                                      # most training rows (only N=1 has more)
FSETS = ("raw+deckz", "raw+choice+deckz", "raw+choice")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
DECKS = list(cog.df["deck"].astype("category").cat.categories)
FAMS = list(cog.df["deck_family"].astype("category").cat.categories)


def _svm(X, C, g):
    return SVC(C=C, gamma=g / (X.shape[1] * X.var()))         # g=1 is scikit-learn's default


GRID = {                                         # name -> settings; build() makes the model
    "LDA": [()],
    "logistic regression": [(c,) for c in (0.001, 0.01, 0.1, 1, 10, 100)],
    "SVM (RBF)": [(c, g) for c in (0.1, 1, 10) for g in (0.03, 0.1, 0.3, 1)],
    "k nearest neighbors": [(k,) for k in (5, 15, 50, 150)],
    "random forest": [(leaf,) for leaf in (1, 5, 20)],
    "gradient boosting": [(0.1, 4), (0.1, 15), (0.03, 15)],
    "neural network": [(h, a) for h in ((32,), (64, 64)) for a in (0.01, 1, 10)],
}


def build(name, s, X, seed):
    if name == "LDA":
        return LinearDiscriminantAnalysis()
    if name == "logistic regression":
        return LogisticRegression(C=s[0], max_iter=2000)
    if name == "SVM (RBF)":
        return _svm(X, *s)
    if name == "k nearest neighbors":
        return KNeighborsClassifier(s[0])
    if name == "random forest":
        return RandomForestClassifier(300, min_samples_leaf=s[0], random_state=seed)
    if name == "gradient boosting":
        return HistGradientBoostingClassifier(learning_rate=s[0], max_leaf_nodes=s[1], max_iter=200,
                                              early_stopping=False, random_state=seed)
    return MLPClassifier(s[0], alpha=s[1], early_stopping=True, max_iter=200, random_state=seed)


def train_set(A, tr, N, seed):
    """Same games as cog_experiments.run, then at most CAP rows."""
    rng = np.random.default_rng([seed, N])
    X, y = cog.train_fps(A, cog.Y[tr], cog.DECK[tr], N, rng)
    if len(X) > CAP:
        i = np.random.default_rng([seed, N, 9]).choice(len(X), CAP, replace=False)
        X, y = X[i], y[i]
    return X, y, rng


def fit(name, s, X, y, seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", FutureWarning)         # scikit-learn 1.10 renames C to alpha
        return build(name, s, X, seed).fit(X, y)


def tune(fset, a, b, N, name):
    """Train without families a and b. -> accuracy on each of them, for every setting."""
    cols, deckz = cog.SETS[fset]
    keep = np.random.default_rng(1000).random(len(cog.df)) < 0.8
    tr = np.flatnonzero(keep & (cog.FAM != a) & (cog.FAM != b))
    out = []
    A, _ = cog.prep(cols, deckz, tr, tr[:1])
    X, y, _ = train_set(A, tr, N, 0)
    models = [(i, fit(name, s, X, y, 0)) for i, s in enumerate(GRID[name])]
    for held, kept_out in ((a, b), (b, a)):
        te = np.flatnonzero(cog.FAM == held)
        _, B = cog.prep(cols, deckz, tr, te)
        Xb, yb = cog.test_fps(B, cog.Y[te], cog.DECK[te], N, np.random.default_rng([0, N, 1]))
        out += [dict(features=fset, N=N, classifier=name, setting=i, tested_on=FAMS[held],
                     not_used=FAMS[kept_out], acc=float((m.predict(Xb) == yb).mean())) for i, m in models]
    return out


def choose(t):
    """For each held-out family, the setting that does best on the other three."""
    m = t.groupby(["features", "N", "classifier", "not_used", "setting"]).acc.mean()
    return m.groupby(level=[0, 1, 2, 3]).idxmax().map(lambda k: int(k[-1]))


def score(fset, seed, fam, N, name, setting):
    cols, deckz = cog.SETS[fset]
    keep = np.random.default_rng(1000 + seed).random(len(cog.df)) < 0.8      # as cog.folds
    tr, te = np.flatnonzero(keep & (cog.FAM != fam)), np.flatnonzero(cog.FAM == fam)
    left = np.flatnonzero(~keep & (cog.FAM != fam))
    A, B = cog.prep(cols, deckz, tr, te)
    X, y, rng = train_set(A, tr, N, seed)
    m = fit(name, GRID[name][setting], X, y, seed)
    _, S = cog.prep(cols, deckz, tr, left)
    base = dict(features=fset, N=N, seed=seed, family=FAMS[fam], classifier=name, setting=setting)
    rows = []
    for where, Z, i, r in (("unseen", B, te, rng), ("seen", S, left, np.random.default_rng([seed, N, 2]))):
        Xb, yb = cog.test_fps(Z, cog.Y[i], cog.DECK[i], N, r)
        # deck of each fingerprint: with the deck as the value to average, the mean of N games is the deck itself
        db, _ = cog.test_fps(cog.DECK[i][:, None].astype(float), cog.Y[i], cog.DECK[i], N, np.random.default_rng(0))
        ok = m.predict(Xb) == yb
        rows.append(dict(base, scored_on=where, deck="all", n_test=len(ok), acc=float(ok.mean())))
        if where == "unseen":
            for d in np.unique(cog.DECK[te]):
                sub = ok[np.round(db[:, 0]) == d]
                rows.append(dict(base, scored_on=where, deck=DECKS[d], n_test=len(sub), acc=float(sub.mean())))
    return rows


# ---------------------------------------------------------------- tables and figure

OLD, NEW, PLAIN = FSETS


def pm(d, by):
    """Mean over folds, then mean ± SD over seeds."""
    g = d.groupby([*by, "seed"]).acc.mean().groupby(by).agg(["mean", "std"])
    return g.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1)


def md_table(t, first):
    return "\n".join([f"| {first} | " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * (len(t.columns) + 1)] +
                     [f"| {i} | " + " | ".join(map(str, r)) + " |" for i, r in zip(t.index, t.values)])


NOTES = """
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
"""


def figure():
    import matplotlib.pyplot as plt
    d = pd.read_csv(os.path.join(OUT, "other_classifiers.csv"), keep_default_na=False)
    d = d[(d.N == 10) & (d.deck == "all")]
    m = d.groupby(["scored_on", "features", "classifier"]).acc.mean()
    names = list(m["unseen", NEW].sort_values().index)
    y = np.arange(len(names))
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.5, 3.0), layout="constrained")
    a, b = m["unseen", OLD][names], m["unseen", NEW][names]
    ax.hlines(y, a, b, color="#BDBDBD", lw=1.5, zorder=1)
    ax.plot(a, y, "^", color="#A65E1A", ms=5, label="Old features")
    ax.plot(b, y, "o", color="#0B5FA5", ms=5.5, label="New features")
    ax.plot(m["unseen", PLAIN][names], y, "s", mfc="white", mec="#6B6B6B", ms=4.5, label="New, not scaled")
    ax.set(yticks=y, yticklabels=[n[0].upper() + n[1:] for n in names], xlabel="Accuracy on an unseen deck family")
    ax.margins(x=0.06, y=0.08)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="outside upper center", ncols=3, handletextpad=0.1, columnspacing=0.9, fontsize=8)
    fig.savefig(os.path.join(OUT, "fig_other_classifiers.png"), dpi=300)
    return fig


def summarize():
    d = pd.read_csv(os.path.join(OUT, "other_classifiers.csv"), keep_default_na=False)
    t0 = pd.read_csv(os.path.join(OUT, "other_classifiers_settings.csv"))
    names = list(GRID)
    fold, deck = d[d.deck == "all"], d[d.deck != "all"]
    un = fold[fold.scored_on == "unseen"]
    md = ["# Other classifiers besides LDA", "",
          f"Made by `other_classifiers.py`. {d.seed.nunique()} seeds. Whole deck families held out (LOAO). Values are mean ± SD over "
          "seeds, after averaging over the 4 families. N = games averaged per fingerprint. Chance: accuracy 0.20. "
          "Figure: `fig_other_classifiers.png` (N=10).", "", NOTES.strip(), ""]
    for f, title in ((NEW, "New features (raw+choice+deckz)"), (OLD, "Old features (raw+deckz)")):
        t = pm(un[un.features == f], ["classifier", "N"]).unstack("N").reindex(names)
        t.columns = [f"N={n}" for n in t.columns]
        md += [f"## {title}: accuracy on the unseen family", "", md_table(t, "classifier"), ""]

    ten = un[un.N == 10]
    fam = ten.groupby(["features", "classifier", "family"]).acc.mean()
    dk = deck[deck.N == 10].groupby(["features", "classifier", "deck"]).acc.mean()
    seed = ten.groupby(["features", "classifier", "seed"]).acc.mean()
    rows = {}
    for c in names:
        g, v = seed[NEW, c] - seed[OLD, c], seed[NEW, c] - seed[NEW, "LDA"]
        rows[c] = {"old features": f"{seed[OLD, c].mean():.3f}", "new features": f"{seed[NEW, c].mean():.3f}",
                   "gain": f"{g.mean():+.3f} ± {g.std():.3f}",
                   "families / decks where new wins": f"{(fam[NEW, c] > fam[OLD, c]).sum()} of 4 / {(dk[NEW, c] > dk[OLD, c]).sum()} of 9",
                   "new, not scaled": f"{seed[PLAIN, c].mean():.3f}",
                   "against LDA (new features)": "" if c == "LDA" else f"{v.mean():+.3f} ± {v.std():.3f}",
                   "families / decks where it beats LDA": "" if c == "LDA" else
                   f"{(fam[NEW, c] > fam[NEW, 'LDA']).sum()} of 4 / {(dk[NEW, c] > dk[NEW, 'LDA']).sum()} of 9"}
    md += ["## N=10: new against old features, and each classifier against LDA", "", md_table(pd.DataFrame(rows).T, "classifier"), ""]

    for n in NS:
        w = fold[(fold.features == NEW) & (fold.N == n)].groupby(["classifier", "scored_on"]).acc.mean().unstack().reindex(names)
        o = fold[(fold.features == PLAIN) & (fold.N == n)].groupby(["classifier", "scored_on"]).acc.mean().unstack()
        t = pd.DataFrame({"training decks, new games": w.seen, "unseen family": w.unseen, "drop": w.seen - w.unseen})
        if len(o):
            o = o.reindex(names)
            t = t.assign(**{"not scaled: training decks": o.seen, "not scaled: unseen": o.unseen, "not scaled: drop": o.seen - o.unseen})
        md += [f"## N={n}: do stronger models learn the training decks too closely? (new features)", "", md_table(t.map("{:.3f}".format), "classifier"), ""]

    t = pm(ten[ten.features == NEW], ["classifier", "family"]).unstack("family").reindex(names)
    md += ["## N=10, new features, by unseen family", "", md_table(t, "classifier"), ""]

    best = choose(t0)
    rows = {}
    for c in names[1:]:
        rows[c] = {f"{f}, N={n}": ", ".join(str(GRID[c][best[f, n, c, h]]) for h in FAMS) for f in (NEW, OLD) for n in NS}
    md += ["## Settings chosen, in the order " + ", ".join(FAMS), "",
           "Meaning: logistic regression (C); SVM (C, gamma relative to the default); k nearest neighbors (k); random forest (smallest "
           "leaf); gradient boosting (learning rate, leaves per tree); neural network (layers, L2 penalty).", "",
           md_table(pd.DataFrame(rows), "features, N"), ""]
    with open(os.path.join(OUT, "other_classifiers_summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))


def main():
    if sys.argv[1:] == ["summary"]:                            # remake the tables from the saved scores
        summarize()
        return figure()
    sys.path.insert(0, HERE)
    import other_classifiers as me                           # by name, so that the cache can find the functions
    mem = Memory(os.environ.get("COG_CACHE"), verbose=0)
    tune, score = mem.cache(me.tune), mem.cache(me.score)
    todo = [(f, n) for f in FSETS for n in (NS if f != "raw+choice" else (10,))]
    k = len(FAMS)
    jobs = [(f, a, b, n, c) for c in GRID for f, n in todo for a in range(k) for b in range(a + 1, k)]
    t = pd.DataFrame(sum(Parallel(-1, verbose=1)(delayed(tune)(*j) for j in jobs), []))
    t.to_csv(os.path.join(OUT, "other_classifiers_settings.csv"), index=False)
    best = choose(t)
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
    jobs = [(f, s, a, n, c, best[f, n, c, FAMS[a]]) for c in GRID for f, n in todo for a in range(k) for s in seeds]
    res = pd.DataFrame(sum(Parallel(-1, verbose=1)(delayed(score)(*j) for j in jobs), []))
    res.to_csv(os.path.join(OUT, "other_classifiers.csv"), index=False)
    summarize()
    figure()


if __name__ == "__main__":
    main()
