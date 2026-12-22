"""
Step 4: a new deck, style labels hidden, number of styles unknown.

The method gets the games of one deck it has never seen. It is not told the
styles, and it is not told how many styles there are. It must
  1. estimate the number of styles, K
  2. group the players by style
The true labels are used only at the end, to score the answer.

ASSUMPTION. Games come in sets of N, and each set is known to come from one
player ("these N games are from the same account"). A fingerprint is the mean of
one set. Nothing else about the player is known.

If all 5 styles were always present, a method that always answers "5" would look
perfect. So the number of styles really present, K*, is varied from 1 to 5, with
a random choice of styles each time.

New deck    each of the 9 decks in turn. No deck of its family is used for
            training (same hold-out as LOAO in cog_experiments.py).
Deck-z      every feature is z-scored by the new deck's own unlabeled games, using
            only the games of the styles that are present.

Spaces (where the fingerprints are grouped)
  own       PCA (90% of variance) of the new deck's fingerprints. No training.
  noise     label-free. The spread of games INSIDE each set shows how much pure
            game-to-game noise a fingerprint has. Divide by that noise, then keep
            only the directions that vary more than noise can. No training.
  transfer  LDA axes learned from the labeled games of the OTHER decks, then
            applied to the new deck.

Ways to estimate K (tried for K = 1..10)
  silhouette   best mean silhouette (cannot answer 1)
  gap          gap statistic, Tibshirani's 1-standard-error rule
  gmm          Gaussian mixture, lowest BIC over 4 covariance shapes
  noise_bic    BIC with the noise level fixed to the measured one
               (noise and transfer spaces only)

Which pair to report is NOT chosen on the new deck. For each new deck, the pair
is chosen by the mean ARI on the other deck families, with each of those treated
as "new" in turn (nested hold-out). That is the row `chosen`.

For comparison
  fixed5      KMeans with K=5 always
  trueK       KMeans told the right K (upper reference, not a fair method)
  classifier  the usual LDA trained on the other decks; it knows the 5 style names

Conditions
  main      all games
  few       18 fingerprints per style at every N, so N is the only thing that changes
  uneven    each present style keeps a random 20-100% of its games (at least 6 fingerprints)
  unseen    all 5 styles present, but one of them was removed from the training
            decks, so the transfer space has never seen it

Reads out/features.csv only. Writes out/new_deck_runs.csv.gz (every score),
out/new_deck_summary.md (tables) and out/fig_new_deck.png. Chance ARI is 0.

Usage:  python new_deck_unknown_styles.py [n_seeds]     default 10, about 30 minutes on 4 cores
        python new_deck_unknown_styles.py summary       remake the tables and the figure only
        Set NEW_DECK_CACHE to a folder to keep finished runs, so that a stopped run can go on.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd
import sklearn
from joblib import Memory, Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
DROP = ["ch_n_options", "ch_face_dilemma_rate", "ch_hero_attack_face_pref"]   # as in cog_experiments.py
OWN_TURN = ("dmg_taken", "minions_lost", "heal")   # counted on the player's own turns only
NS = (10, 25, 50, 100)
KS = range(1, 11)
TRAIN_FPS = 2000            # training fingerprints per style
GAP_REFS = 10
FEW = 18
INNER_SEEDS = 3             # seeds used to choose the method (nested hold-out)

df = pd.read_csv(os.path.join(OUT, "features.csv")).dropna(subset=["style", "deck"]).reset_index(drop=True)
RAW = [c for c in df.columns if c.startswith("raw_")]
CH = [c for c in df.columns if c.startswith("ch_") and c not in DROP]
STYLES = sorted(df["style"].unique())
DECKS = sorted(df["deck"].unique())
FAMILY = df.groupby("deck")["deck_family"].first().to_dict()
FAMS = sorted(set(FAMILY.values()))
Y = df["style"].map({s: i for i, s in enumerate(STYLES)}).to_numpy()
DECK = df["deck"].to_numpy()
FAM = df["deck_family"].to_numpy()
SETS = {
    "raw+choice": RAW + CH,
    "raw": RAW,
    "choice": CH,
    "raw+choice, no own-turn": [c for c in RAW + CH if not any(t in c for t in OWN_TURN)],
    "win+length": ["won", "n_turns_total"],
}
CELL = {(s, d): np.flatnonzero((Y == s) & (DECK == d)) for s in range(len(STYLES)) for d in DECKS}


# ---------------------------------------------------------------- data

def deck_z(A):
    """z-score by these games themselves; an undefined value becomes the deck mean (0)."""
    sd = np.nanstd(A, 0)
    sd[sd == 0] = np.nan
    return np.nan_to_num((A - np.nanmean(A, 0)) / sd)


def new_deck(cols, deck, present, N, cond, rng):
    """-> games (F, N, p) of F fingerprints, and the hidden style of each."""
    sets, lab = [], []
    for s in present:
        i = rng.permutation(CELL[s, deck])
        if cond == "uneven":
            i = i[:max(6 * N, int(rng.uniform(0.2, 1.0) * len(i)))]
        k = len(i) // N
        if cond == "few":
            k = min(k, FEW)
        sets.append(i[:k * N].reshape(k, N))
        lab += [s] * k
    idx = np.vstack(sets)
    Z = deck_z(df.loc[idx.ravel(), cols].to_numpy(float))
    return Z.reshape(*idx.shape, -1), np.array(lab)


@lru_cache(maxsize=64)
def trained_lda(fset, excl, N, seed, no_style=None):
    """LDA from the labeled fingerprints of every deck outside the families in `excl`."""
    rng = np.random.default_rng([seed, N, 77])
    P, L = [], []
    decks = [d for d in DECKS if FAMILY[d] not in excl]
    styles = [s for s in range(len(STYLES)) if s != no_style]
    per = TRAIN_FPS // len(decks)
    for d in decks:
        i = np.concatenate([CELL[s, d] for s in styles])
        i = i[rng.random(len(i)) < 0.8]
        Z = deck_z(df.loc[i, SETS[fset]].to_numpy(float))
        for s in styles:
            j = np.flatnonzero(Y[i] == s)
            P.append(Z[rng.choice(j, (per, N))].mean(1))
            L += [s] * per
    return LinearDiscriminantAnalysis().fit(np.vstack(P), np.array(L))


# ---------------------------------------------------------------- spaces

@lru_cache(maxsize=None)
def noise_edge(F, p):
    """95th percentile of the largest eigenvalue when there is only noise."""
    rng = np.random.default_rng(0)
    return float(np.quantile([np.linalg.eigvalsh(np.cov(rng.normal(size=(F, p)), rowvar=False).reshape(p, p))[-1]
                              for _ in range(200)], 0.95))


def whiten(G):
    """Scale fingerprints so that game-to-game noise has variance 1 in every direction."""
    F, N, p = G.shape
    M = G.mean(1)
    R = (G - M[:, None]).reshape(-1, p)
    w, V = np.linalg.eigh(R.T @ R / (F * (N - 1)) / N)
    ok = w > 1e-8 * w[-1]
    return (M - M.mean(0)) @ V[:, ok] / np.sqrt(w[ok])


def space_own(G):
    M = G.mean(1)
    M = M - M.mean(0)
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    r = int(np.searchsorted(np.cumsum(S ** 2) / np.sum(S ** 2), 0.90)) + 1
    return U[:, :r] * S[:r]


def space_noise(G):
    """-> (X, only_noise). only_noise: nothing varies more than noise, which means one style."""
    Z = whiten(G)
    w, V = np.linalg.eigh(np.cov(Z, rowvar=False).reshape(Z.shape[1], -1))
    keep = w > noise_edge(*Z.shape)
    if not keep.any():
        return Z @ V[:, -1:], True
    return Z @ V[:, keep], False


def space_transfer(G, lda):
    F, N, p = G.shape
    return whiten(lda.transform(G.reshape(-1, p)).reshape(F, N, -1))


# ---------------------------------------------------------------- number of styles

def km(X, k, seed, n_init=5):
    return KMeans(k, n_init=n_init, random_state=seed).fit(X)


def estimate(X, seed, known_noise):
    """-> {estimator: (K, labels)} plus the KMeans labels at every K."""
    n, d = X.shape
    ks = [k for k in KS if k < n]
    fits = {k: km(X, k, seed) for k in ks}
    lab = {k: f.labels_ for k, f in fits.items()}
    W = np.array([max(fits[k].inertia_, 1e-12) for k in ks])
    out = {}

    sil = [silhouette_score(X, lab[k]) for k in ks[1:]]
    k = ks[1:][int(np.argmax(sil))]
    out["silhouette"] = (k, lab[k])

    rng = np.random.default_rng([seed, 5])
    _, _, V = np.linalg.svd(X - X.mean(0), full_matrices=False)
    T = X @ V.T
    ref = np.array([[np.log(max(km(U, k, seed, 2).inertia_, 1e-12)) for k in ks]
                    for U in (rng.uniform(T.min(0), T.max(0), T.shape) for _ in range(GAP_REFS))])
    gap, se = ref.mean(0) - np.log(W), ref.std(0) * np.sqrt(1 + 1 / GAP_REFS)
    k = next((ks[i] for i in range(len(ks) - 1) if gap[i] >= gap[i + 1] - se[i + 1]), ks[-1])
    out["gap"] = (k, lab[k])

    best = (np.inf, None, None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for k in ks:
            for cov in ("spherical", "diag", "tied", "full"):
                if cov == "full" and n / k < 2 * (d + 1):      # too few points per group
                    continue
                g = GaussianMixture(k, covariance_type=cov, random_state=seed, reg_covar=1e-3).fit(X)
                b = g.bic(X)
                if b < best[0]:
                    best = (b, k, g)
    out["gmm"] = (best[1], best[2].predict(X))

    if known_noise:                                            # noise variance is 1 by construction
        bic = []
        for k in ks:
            q = np.bincount(lab[k], minlength=k) / n
            D = ((X[:, None] - fits[k].cluster_centers_[None]) ** 2).sum(-1)
            ll = np.logaddexp.reduce(np.log(np.maximum(q, 1e-12)) - D / 2, axis=1).sum()
            bic.append(-2 * ll + (k * d + k - 1) * np.log(n))
        k = ks[int(np.argmin(bic))]
        out["noise_bic"] = (k, lab[k])
    return out, lab


def rows_for(X, y, seed, known_noise, base, only_noise=False):
    Kt = len(np.unique(y))
    est, lab = estimate(X, seed, known_noise)
    if only_noise:
        est = {e: (1, np.zeros(len(y), int)) for e in est}
    est["fixed5"] = (5, lab[5])
    est["trueK"] = (Kt, lab[Kt])
    return [dict(base, estimator=e, K_hat=k, ari=adjusted_rand_score(y, l)) for e, (k, l) in est.items()]


# ---------------------------------------------------------------- runs

def run(fset, cond, deck, seed, Ns, inner):
    sklearn.set_config(assume_finite=True, skip_parameter_validation=True)     # speed only
    cols, fam, rows = SETS[fset], FAMILY[deck], []
    for N in Ns:
        for Kt in ((5,) if cond == "unseen" else range(1, 6)):
            rng = np.random.default_rng([seed, N, Kt, DECKS.index(deck)])
            present = np.sort(rng.choice(5, Kt, replace=False))
            G, y = new_deck(cols, deck, present, N, "main" if cond == "unseen" else cond, rng)
            base = dict(features=fset, condition=cond, deck=deck, family=fam, seed=seed, N=N, K_true=Kt,
                        n_fingerprints=len(y), also_held_out="", hidden_style="")
            if cond == "unseen":
                for s in range(5):
                    X = space_transfer(G, trained_lda(fset, (fam,), N, seed, s))
                    b = dict(base, space="transfer", hidden_style=STYLES[s])
                    rows += rows_for(X, y, seed, True, b)
                continue
            rows += rows_for(space_own(G), y, seed, False, dict(base, space="own"))
            X, only_noise = space_noise(G)
            rows += rows_for(X, y, seed, True, dict(base, space="noise"), only_noise)
            lda = trained_lda(fset, (fam,), N, seed)
            rows += rows_for(space_transfer(G, lda), y, seed, True, dict(base, space="transfer"))
            p = lda.predict(G.mean(1))                         # knows the 5 style names
            share = np.bincount(p, minlength=5) / len(p)
            rows.append(dict(base, space="transfer", estimator="classifier", K_hat=int((share >= 0.05).sum()),
                             ari=adjusted_rand_score(y, p)))
            if inner and seed < INNER_SEEDS:                   # this deck as a stand-in "new" deck
                for f in FAMS:
                    if f != fam:
                        X = space_transfer(G, trained_lda(fset, tuple(sorted((fam, f))), N, seed))
                        rows += rows_for(X, y, seed, True, dict(base, space="transfer", also_held_out=f))
    return rows


FAIR = ("silhouette", "gap", "gmm", "noise_bic")
POOLS = {"chosen": ("own", "noise", "transfer"), "chosen, no training decks": ("own", "noise"),
         "chosen, plain clustering": ("own",)}


def choose(res):
    """For each held-out family and pool of spaces, the pair with the best ARI on the other families."""
    m = res[(res.features == "raw+choice") & (res.condition == "main") & (res.seed < INNER_SEEDS)
            & res.estimator.isin(FAIR)]
    pick = {}
    for f in FAMS:
        inner = m[(m.family != f) & np.where(m.space == "transfer", m.also_held_out == f, m.also_held_out == "")]
        s = inner.groupby(["family", "space", "estimator"]).ari.mean().groupby(["space", "estimator"]).mean()
        for name, spaces in POOLS.items():
            pick[name, f] = s[s.index.get_level_values(0).isin(spaces)].idxmax()
    return pick


def load():
    d = pd.read_csv(os.path.join(OUT, "new_deck_runs.csv.gz"), keep_default_na=False)
    pick = choose(d)
    d = d[d.also_held_out == ""].copy()                        # drop the runs used only for choosing
    d["hit"] = d.K_hat == d.K_true
    parts = [d.assign(method=d.space + " + " + d.estimator)]
    for name in POOLS:                                         # the chosen pairs, as methods of their own
        parts.append(d[[(a, b) == pick[name, f] for a, b, f in zip(d.space, d.estimator, d.family)]].assign(method=name))
    return pd.concat(parts, ignore_index=True), pick


def table(d, by, col, metric, order=None):
    """Mean over decks (and K*), then mean ± SD over seeds."""
    s = d.groupby([by, col, "seed"])[metric].mean().groupby([by, col]).agg(["mean", "std"])
    t = s.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1).unstack(col)
    t = t.reindex(order) if order else t
    head = "| " + by + " | " + " | ".join(f"{col}={c}" for c in t.columns) + " |"
    return "\n".join([head, "|" + "---|" * (len(t.columns) + 1)] +
                     [f"| {i} | " + " | ".join(map(str, r)) + " |" for i, r in zip(t.index, t.values)])


SHOW = ["chosen", "chosen, no training decks", "chosen, plain clustering",
        "transfer + classifier", "transfer + fixed5", "transfer + trueK"]


NOTES = """
## Main findings (10-seed run)

- **It works without labels.** The chosen method finds the right number of styles in 88% of runs at N=10 and 97% at
  N=25. With all 5 styles present, the groups match the true styles with ARI 0.79 at N=10, 0.95 at N=25, 0.98 at N=50.
- **The grouping itself needs no training decks.** For 3 of the 4 families the chosen pair is `noise + gap`, which groups
  the players with only the new deck's own unlabeled games. Used on every deck it does as well (ARI 0.82 / 0.97 / 1.00 at
  N=10 / 25 / 50). But style labels were still used once: to pick `noise + gap` over the other pairs, on the other families.
- **It beats the usual classifier when there are many players.** With all 5 styles present and all games used (90 / 36 /
  18 players per style at N=10 / 25 / 50), the LDA trained on the other decks gets ARI 0.71 / 0.87 / 0.94, and is lower
  on all 9 decks. At N=100 the two are about equal.
- **It loses to the classifier when players and games are both few.** With 18 players per style and N=10, it gets ARI 0.66
  and the classifier 0.72. The classifier is ahead in all 10 seeds and on 7 of 9 decks. With uneven groups the two are
  about equal at N=50 (0.87 and 0.88).
- **The classifier gets worse when some styles are missing** (ARI 0.48 averaged over K* at N=10). There are two causes. The
  deck z-score then comes from only the styles that are present, which shifts every feature. The classifier also still
  gives out the names of missing styles. In a side check (3 seeds, not in the saved runs) with K*=2 and N=10, ARI rises
  from 0.47 to 0.63 with z-scores from all 5 styles, and to 0.76 if it is also told which styles are present.
- **The noise step is what helps.** Plain clustering of the same games gets ARI 0.50 at N=10. The step is not new: it is
  close to within-class covariance normalization (WCCN) in speaker recognition (Hatch, Kajarekar and Stolcke,
  Interspeech 2006).
- **The old features are weaker.** ARI at N=10 with all 5 styles: raw 0.60, choice 0.61, both 0.78 (5 seeds). Win and length alone: 0.07.
  Without the 3 own-turn features: 0.76.
- **A style missing from the training decks is still found.** With `transfer + noise_bic`, ARI drops by 0.01 to 0.06 at N=10.

## Limits

- The N games of a fingerprint are assumed to come from one player. The noise step depends on this.
- Every "player" of a style is the same AI agent. Real people with the same style still differ from each other, so on
  human data this method could split one style into many groups. This test says nothing about that.
- It needs many players at once: 90 per style at N=10 in the main test. With only 18 fingerprints per style it finds the right number in 60% of runs at N=10 and
  92% at N=25. At N=100 there are only 9 per style, and the answer is sometimes "1 style", so N=100 is not better than N=50.
  With 18 per style and N=10 the usual classifier groups the players better (ARI 0.72 against 0.66).
- Uneven group sizes make it harder: 74% / 88% / 89% right at N=10 / 25 / 50.
- RenoKazakusMage is the hardest deck (ARI 0.54 at N=10).
- The groups have no names. Someone must still look at the features to say which group is "aggro".
- The classifier labels each player alone, while the grouping methods see all players of the new deck together.
  That is about half of the lead at N=10: KMeans with K=5 on the classifier's own axes already gets 0.75 (classifier 0.71,
  chosen method 0.79).
- `transfer` had one family less for training during the choosing step, so the choice leans a little toward methods without training.
- SD is over seeds (sampling only). The 9 decks differ more than the seeds do, see the tables by deck.
"""


def figure():
    import matplotlib.pyplot as plt
    d, _ = load()
    m = d[(d.condition == "main") & (d.features == "raw+choice")]
    lines = [("chosen", "This method", "#0B5FA5", "o", "-", 2.0),
             ("transfer + classifier", "Classifier trained\non other decks", "#6B6B6B", "s", "--", 1.3),
             ("chosen, plain clustering", "Plain clustering", "#A65E1A", "^", ":", 1.5)]
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.75), layout="constrained", width_ratios=(1, 1, 1.05))

    c = m[(m.method == "chosen") & (m.N == 10)]
    t = (pd.crosstab(c.K_true, c.K_hat, normalize="index") * 100).reindex(columns=range(1, 7), fill_value=0)
    ax[0].imshow(t, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.iat[i, j]
            ax[0].text(j, i, f"{v:.0f}", ha="center", va="center", color="white" if v > 55 else "black")
    ax[0].set(xticks=range(6), xticklabels=range(1, 7), yticks=range(5), yticklabels=range(1, 6),
              xlabel="Number of styles answered", ylabel="Styles really present",
              title="Answers with 10 games\nper player (% of runs)")
    ax[0].tick_params(length=0)
    ax[0].spines[:].set_visible(False)

    x = np.arange(len(NS))
    for a, sub, col, title, lab in (
            (ax[1], m, "hit", "How often the number\nof styles is right", "Share of runs"),
            (ax[2], m[m.K_true == 5], "ari", "How well the groups match\nthe 5 true styles", "ARI (0 = chance, 1 = perfect)")):
        for meth, name, color, mk, ls, lw in lines:
            s = sub[sub.method == meth].groupby(["N", "seed"])[col].mean().groupby("N").agg(["mean", "std"])
            a.errorbar(x, s["mean"], s["std"], color=color, marker=mk, ls=ls, lw=lw, ms=4, capsize=2, label=name)
        a.set(xticks=x, xticklabels=NS, xlabel="Games per player (N)", ylabel=lab, title=title, ylim=(0, 1.06), xlim=(-0.2, 3.2))
    ax[2].legend(frameon=False, loc="lower right", fontsize=8, handlelength=2.6)
    for a, k in zip(ax, "abc"):
        a.set_title(a.get_title(), loc="left"); a.set_title("")
        a.annotate(k, (0, 1), xycoords="axes fraction", xytext=(-24, 20), textcoords="offset points", fontweight="bold", fontsize=10)
    fig.savefig(os.path.join(OUT, "fig_new_deck.png"), dpi=300)
    return fig


def summarize():
    d, pick = load()
    n_seeds = d.seed.nunique()
    m = d[(d.condition == "main") & (d.features == "raw+choice")]
    c = m[m.method == "chosen"]
    md = ["# Step 4: a new deck, style labels hidden, number of styles unknown", "",
          f"Made by `new_deck_unknown_styles.py`. {n_seeds} seeds, 9 decks. N = games known to come from one player. "
          "K* = styles really present. Values are mean ± SD over seeds, after averaging over decks. Chance ARI is 0.", "",
          NOTES.strip(), "", "## Pair chosen for each new deck family (from the other families only)", "",
          "| new deck family | " + " | ".join(POOLS) + " |", "|" + "---|" * (len(POOLS) + 1)]
    md += [f"| {f} | " + " | ".join(" + ".join(pick[p, f]) for p in POOLS) + " |" for f in FAMS]

    def add(title, *a, **k):
        md.extend(["", f"## {title}", "", table(*a, **k)])

    add("Right number of styles, share of runs (K* = 1 to 5)", m[m.method.isin(SHOW[:4])], "method", "N", "hit", SHOW[:4])
    add("ARI, all 5 styles present (K* = 5)", m[m.K_true == 5], "method", "N", "ari", SHOW)
    add("ARI, averaged over K* = 1 to 5", m, "method", "N", "ari", SHOW)
    add("Chosen method: right number of styles, by K*", c, "K_true", "N", "hit")
    add("Chosen method: ARI, by K*", c, "K_true", "N", "ari")
    md += ["", "## Chosen method: answers given, by K* (% of runs)"]
    for N in sorted(c.N.unique()):
        t = (pd.crosstab(c[c.N == N].K_true, c[c.N == N].K_hat, normalize="index") * 100).round(1)
        md += ["", f"N = {N}", "", "| K* | " + " | ".join(f"answer {k}" for k in t.columns) + " |",
               "|" + "---|" * (len(t.columns) + 1)] + [f"| {i} | " + " | ".join(map(str, r)) + " |" for i, r in zip(t.index, t.values)]
    add("Chosen method: right number of styles, by deck (K* = 1 to 5)", c, "deck", "N", "hit")
    add("Chosen method: ARI by deck, all 5 styles present", c[c.K_true == 5], "deck", "N", "ari")
    every = [f"{s} + {e}" for s in ("own", "noise", "transfer") for e in FAIR if (s, e) != ("own", "noise_bic")]
    add("Every pair: right number of styles (K* = 1 to 5)", m, "method", "N", "hit", every)
    add("Every pair: ARI (K* = 1 to 5)", m, "method", "N", "ari", every)

    half = d[d.seed < d[d.features != "raw+choice"].seed.max() + 1]
    f = half[(half.condition == "main") & (half.method == "chosen")]
    add(f"Feature sets, chosen method: right number of styles ({f.seed.nunique()} seeds)", f, "features", "N", "hit", list(SETS))
    add(f"Feature sets, chosen method: ARI, K* = 5 ({f.seed.nunique()} seeds)", f[f.K_true == 5], "features", "N", "ari", list(SETS))

    g = d[(d.features == "raw+choice") & (d.method == "chosen") & (d.N <= 50) & d.condition.isin(["main", "few", "uneven"])]
    add("Fewer players and uneven groups, chosen method: right number of styles", g, "condition", "N", "hit", ["main", "few", "uneven"])
    add("Fewer players and uneven groups, chosen method: ARI (K* = 1 to 5)", g, "condition", "N", "ari", ["main", "few", "uneven"])

    for cond in ("few", "uneven"):
        g = d[(d.features == "raw+choice") & (d.condition == cond) & (d.K_true == 5)]
        add(f"Condition `{cond}`, all 5 styles present (K* = 5): ARI", g, "method", "N", "ari", SHOW)

    u = d[(d.condition == "unseen") & (d.method == "transfer + noise_bic")]
    add("One style never seen in training (transfer + noise_bic, K* = 5): right number of styles", u, "hidden_style", "N", "hit")
    add("One style never seen in training (transfer + noise_bic, K* = 5): ARI", u, "hidden_style", "N", "ari")
    with open(os.path.join(OUT, "new_deck_summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    if sys.argv[1:] == ["summary"]:                            # remake the tables from the saved runs
        summarize()
        return figure()
    sys.path.insert(0, HERE)
    from new_deck_unknown_styles import run                    # import by name, so each worker keeps its cache
    run = Memory(os.environ.get("NEW_DECK_CACHE"), verbose=0).cache(run)
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
    fewer = seeds[:max(1, len(seeds) // 2)]                    # the other feature sets use half the seeds
    jobs = [("raw+choice", "main", d, s, NS, True) for d in DECKS for s in seeds]
    jobs += [(f, "main", d, s, NS, False) for f in SETS if f != "raw+choice" for d in DECKS for s in fewer]
    jobs += [("raw+choice", "few", d, s, (10, 25, 50), False) for d in DECKS for s in seeds]
    jobs += [("raw+choice", "uneven", d, s, (10, 25, 50), False) for d in DECKS for s in seeds]
    jobs += [("raw+choice", "unseen", d, s, NS, False) for d in DECKS for s in seeds]
    res = pd.DataFrame(sum(Parallel(-1, verbose=1)(delayed(run)(*j) for j in jobs), []))
    res["ari"] = res["ari"].round(5)
    res.to_csv(os.path.join(OUT, "new_deck_runs.csv.gz"), index=False)
    summarize()
    figure()


if __name__ == "__main__":
    main()
