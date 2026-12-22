"""
Can the drop with uneven styles be repaired without labels?

uneven_styles.py shows that the per-deck z-score needs an even mix of styles in the new deck. This
script tries to repair it. The setting is the same: one unseen deck family, 900 unlabeled games of the
new deck, and the LDA trained on the other families. A fix may use the training decks (with labels) and
the new deck's games (which N games belong to one player, no style labels). It never sees the true styles or the true mix.

Fixes
  blend     mean and SD = w * (new deck's games) + (1 - w) * (average of the training decks)
  feature blend  the same, with its own w for each feature: near 1 if the feature's level differs a lot
            between training decks, near 0 if it differs a lot between styles (an uneven mix moves it).
            w = decks / (decks + a * styles), both variances from the training decks
  reweight  name the players, count every named style equally, take the mean and SD again, repeat
  shift     the training decks tell where the 5 styles lie in the LDA space, relative to an even deck.
            An uneven mix moves all players of the new deck by one common shift. Find the shift and the mix
            that fit the players best (EM, 31 starts: one for each set of styles that may be present).
            Two soft limits, both from the training decks or fixed: the deck mean stays near those of the
            training decks (weight `prior`), and the mix stays near even (weight `even`).
            `use mix`: also use the estimated mix as class weights when naming the players.
  none      the scaling as it is

Settings are chosen without the held-out family, as in other_classifiers.py: each training family is
held out in turn (seed 0), and the setting with the best score wins. Score = accuracy with present
styles counted equally, averaged over 9 conditions (even, 40%, 60%, 80%, random, 4, 3, 2, 1 styles).
`chosen` picks among all fixes and `none` in the same way. `chosen, even mix kept` does too, but only among settings that
lose at most 0.01 on the even mix in that same training-only test.

Pools, test fingerprints and scores are those of uneven_styles.py. N=1 is left out: `shift` and
`reweight` need players that can be told apart.

Reads out/features.csv. Writes out/fix_uneven_styles.csv.gz, out/fix_uneven_styles_settings.csv.gz,
out/fix_uneven_styles_summary.md and out/fig_fix_uneven_styles.png.

Usage:  python fix_uneven_styles.py [n_seeds]     default 10, about 10 minutes on 4 cores
        python fix_uneven_styles.py summary       remake the tables only
"""
import itertools
import os
import sys

import uneven_styles as un                       # first: it limits the threads per process
import cog_experiments as cog
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

OUT, STYLES, DECKS, FAMS = un.OUT, un.STYLES, un.DECKS, un.FAMS
NS = (10, 25, 50)
FSETS = ("raw+choice+deckz", "raw+deckz")
SETTINGS = ([("none",)] + [("blend", w) for w in (0, 0.1, 0.25, 0.35, 0.5, 0.65, 0.75, 0.9)]
            + [("feature blend", a) for a in (0.03, 0.1, 0.3, 1, 3, 10)]
            + [("reweight", k) for k in (1, 3, 20)]
            + [("shift", prior, even, use) for prior in (0.3, 1, 3, 10) for even in (0.3, 1, 3) for use in (False, True)])
SUBSETS = np.array([[(b >> s) & 1 for s in range(5)] for b in range(1, 32)], float)
SUBSETS /= SUBSETS.sum(1, keepdims=True)


class Model:
    """Everything learned from the training decks, for one N."""

    def __init__(self, P, cols, tr, N, rng):
        self.P = P
        X, y = cog.train_fps(P.A, cog.Y[tr], cog.DECK[tr], N, rng)
        self.lda = LinearDiscriminantAnalysis().fit(X, y)
        self.W = self.lda.scalings_[:, :4] / P.sc.scale_[:, None]      # scaled features -> LDA space, for a difference
        self.C = self.lda.transform(self.lda.means_)                   # the 5 style centers; noise there has variance 1
        T = [un.mean_sd(cog.df.loc[tr[cog.DECK[tr] == d], cols].to_numpy(float)) for d in np.unique(cog.DECK[tr])]
        self.mu, self.sd = np.mean([m for m, _ in T], 0), np.nanmean([s for _, s in T], 0)
        self.decks = np.var([(k - self.mu) / self.sd for k, _ in T], axis=0, ddof=1)
        by = [np.array([np.nanmean(cog.df.loc[tr[(cog.DECK[tr] == d) & (cog.Y[tr] == s)], cols].to_numpy(float), 0) for s in range(5)])
              for d in np.unique(cog.DECK[tr])]
        self.styles = np.mean([np.var(b / self.sd, axis=0) for b in by], 0)
        D = np.array([self.project((m - self.mu) / s) for m, s in T])  # how far deck means are from their average
        V = D.T @ D / (len(D) - 1)
        self.Tinv = np.linalg.inv((V + np.diag(np.diag(V))) / 2)

    def project(self, z):
        return np.nan_to_num(z) @ self.W

    def place(self, R, mu, sd):
        """Games -> LDA space, scaled by this mean and SD."""
        X = (R - mu) / sd
        return self.lda.transform(self.P.sc.transform(np.where(np.isnan(X), self.P.fill, X)))


def log_dens(Y, C, shift):
    """(..., 4) shifts -> (..., n, 5): log density of every player under every style."""
    return -((Y[:, None] - C - shift[..., None, None, :]) ** 2).sum(-1) / 2


def fit_shift(Y, m, d0, prior, even):
    """EM from 31 starts, for a list of settings at once; after 8 steps only the 6 best starts go on.
    -> shift (settings, 4), mix (settings, 5)"""
    n, S = len(Y), len(prior)
    q = np.broadcast_to(SUBSETS, (S, 31, 5)).copy()
    d = -q @ m.C + Y.mean(0)                                           # the shift that this mix would cause
    q = 0.9 * q + 0.02
    K = prior[:, None, None] * m.Tinv
    A = np.linalg.inv(n * np.eye(4) + K)
    e = even[:, None, None]

    def post(q, d):
        L = log_dens(Y, m.C, d) + np.log(np.maximum(q, 1e-12))[..., None, :]
        return L, np.logaddexp.reduce(L, -1)

    def best(q, d, k):
        g = d - d0
        obj = (post(q, d)[1].sum(-1) - np.einsum("ski,sij,skj->sk", g, K, g) / 2
               + (e[..., 0] * n / 5) * np.log(np.maximum(q, 1e-12)).sum(-1))
        i = np.argsort(-obj, axis=1)[:, :k, None]
        return np.take_along_axis(q, i, 1), np.take_along_axis(d, i, 1)

    for step in range(60):
        L, t = post(q, d)
        r = np.exp(L - t[..., None])
        nk = r.sum(-2)
        q = (nk + e * n / 5) / (n * (1 + e))
        d = np.einsum("sij,skj->ski", A, Y.sum(0) - nk @ m.C + np.einsum("sij,j->si", K, d0)[:, None])
        if step == 7:
            q, d = best(q, d, 6)
    q, d = best(q, d, 1)
    return d[:, 0], q[:, 0]


def reweight(R, sets, m, mu, sd, k):
    """sets: the games of each player in the pool, as rows of R."""
    for _ in range(k):
        Y = m.place(R, mu, sd)[sets].mean(1)
        name = log_dens(Y, m.C, np.zeros(4)).argmax(1)
        share = np.bincount(name, minlength=5) / len(name)
        w = np.repeat(1 / share[name], sets.shape[1])
        X = R[sets.ravel()]
        ok = ~np.isnan(X)
        W = w[:, None] * ok
        mu = np.nansum(W * np.nan_to_num(X), 0) / np.maximum(W.sum(0), 1e-12)
        sd = np.sqrt((W * np.nan_to_num(X - mu) ** 2).sum(0) / np.maximum(W.sum(0), 1e-12))
        sd[sd == 0] = np.nan
    return mu, sd


def predict(R, i, sets, test, m, settings):
    """R: all games of the new deck. i: the pool. sets: players in the pool (rows of R). test: fingerprints to name."""
    mu, sd = un.mean_sd(R[i])
    base = m.place(R, mu, sd)
    T = base[test].mean(1)
    sh = [s for s in settings if s[0] == "shift"]
    if sh:
        pe = sorted({s[1:3] for s in sh})
        D, Q = fit_shift(base[sets].mean(1), m, m.project((m.mu - mu) / sd), *np.array(pe, float).T)
        found = {k: (a, b) for k, a, b in zip(pe, D, Q)}
    out = {}
    for s in settings:
        if s[0] == "none":
            L = log_dens(T, m.C, np.zeros(4))
        elif s[0] in ("blend", "feature blend"):
            w = s[1] if s[0] == "blend" else m.decks / (m.decks + s[1] * m.styles)
            L = log_dens(m.place(R, w * mu + (1 - w) * m.mu, w * sd + (1 - w) * m.sd)[test].mean(1), m.C, np.zeros(4))
        elif s[0] == "reweight":
            L = log_dens(m.place(R, *reweight(R, sets, m, mu, sd, *s[1:]))[test].mean(1), m.C, np.zeros(4))
        else:
            d, q = found[s[1:3]]
            L = log_dens(T, m.C, d) + (np.log(np.maximum(q, 1e-12)) if s[3] else 0)
        out[s] = L.argmax(1)
    return out


def run(fset, seed, train_without, test_fams, Ns, settings_of, few_random=False):
    """settings_of: (N, family) -> settings to try there"""
    cols, _ = cog.SETS[fset]
    keep = np.random.default_rng(1000 + seed).random(len(cog.df)) < 0.8      # as cog.folds
    tr = np.flatnonzero(keep & ~np.isin(cog.FAM, train_without))
    P = un.Prep(cols, True, tr)
    rows = []
    for fam in test_fams:
        te = np.flatnonzero(cog.FAM == fam)
        y, g = cog.Y[te], cog.DECK[te]
        ms = {}
        for N in Ns:
            rng = np.random.default_rng([seed, N])                           # as uneven_styles.run
            m = Model(P, cols, tr, N, rng)
            ms[N] = m, un.test_sets(y, g, N, rng)
        for d in np.unique(g):
            mine = np.flatnonzero(g == d)
            R, yd = cog.df.loc[te[mine], cols].to_numpy(float), y[mine]
            back = np.full(len(te), -1)
            back[mine] = np.arange(len(mine))
            rng = np.random.default_rng([seed, int(d), 3])                   # the same pools as uneven_styles.py
            for cond, which, w in un.pools(rng):
                pick = [rng.permutation(np.flatnonzero(yd == s))[:round(un.POOL * w[s])] for s in range(5)]
                if few_random and cond == "random mix" and int(which) >= 5:
                    continue
                i = np.concatenate(pick)
                share = np.array([len(q) for q in pick]) / len(i)
                for N in Ns:
                    m, sets = ms[N]
                    test = back[sets[g[sets[:, 0]] == d]]
                    ty = yd[test[:, 0]]
                    players = np.vstack([q[:len(q) // N * N].reshape(-1, N) for q in pick])
                    for s, p in predict(R, i, players, test, m, settings_of(N, fam)).items():
                        rows.append(dict(features=fset, N=N, seed=seed, family=FAMS[fam], deck=DECKS[d], pool=cond, which=which,
                                         setting=repr(s), **{f"share_{x}": share[k] for k, x in enumerate(STYLES)},
                                         **{f"recall_{x}": (p[ty == k] == k).mean() for k, x in enumerate(STYLES)}))
    return rows


# ---------------------------------------------------------------- choosing, tables and figure

ORDER = [p for p in un.ORDER if p != "all games"]
KINDS = ["blend", "feature blend", "reweight", "shift"]
BEST, SAFE = "chosen", "chosen, even mix kept"
NEW, OLD = FSETS


def add_scores(d):
    W = d[[f"share_{s}" for s in STYLES]].to_numpy()
    R = np.where(W > 0, d[[f"recall_{s}" for s in STYLES]].to_numpy(), 0)
    return d.assign(acc=R.sum(1) / (W > 0).sum(1), acc_mix=(R * W).sum(1))


def choose(t):
    """t: accuracy per setting and pool from the training-only test. -> {(features, N, new family, name): setting}"""
    pick = {}
    for key, g in t.groupby(["features", "N", "not_used"]):
        a = g.groupby(["setting", "pool", "family"]).acc.mean().groupby(["setting", "pool"]).mean().unstack()[ORDER]
        score, kind = a.mean(axis=1), np.array([eval(s)[0] for s in a.index])
        for k in KINDS:
            pick[(*key, k)] = score[kind == k].idxmax()
        pick[(*key, BEST)] = score.idxmax()
        even = a["equal, 900"]
        pick[(*key, SAFE)] = score[even >= even[repr(("none",))] - 0.01].idxmax()
    return pick


def load():
    """One row per method name and pool."""
    d = add_scores(pd.read_csv(os.path.join(OUT, "fix_uneven_styles.csv.gz"), keep_default_na=False))
    pick = choose(pd.read_csv(os.path.join(OUT, "fix_uneven_styles_settings.csv.gz"), keep_default_na=False))
    parts = [d.assign(method=d.setting)]
    for name in [*KINDS, BEST, SAFE]:
        want = [pick[f, n, a, name] for f, n, a in zip(d.features, d.N, d.family)]
        parts.append(d[d.setting == want].assign(method=name))
    out = pd.concat(parts, ignore_index=True)
    out.loc[out.method == repr(("none",)), "method"] = "no fix"
    return out, pick


NOTES = """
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
"""


def table(d, col="acc"):
    """rows: method. columns: pool. Mean ± SD over seeds."""
    s = un.mean(d, col, ("method", "pool"))
    t = un.pm(s, ["method", "pool"]).unstack("pool")[ORDER]
    a = s.groupby(["method", "seed"]).mean()
    t.insert(0, "average of the 9", un.pm(a, "method"))
    return t


def figure():
    import matplotlib.pyplot as plt
    d, _ = load()
    d = d[(d.features == NEW) & (d.N == 10)]
    lines = [("no fix", "No fix", "#6B6B6B", "s", "--", 1.3, 0), (BEST, "Fix, best average", "#0B5FA5", "o", "-", 2.0, -0.06),
             (SAFE, "Fix, even mix kept", "#A65E1A", "^", ":", 1.6, 0.06)]
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "legend.fontsize": 8,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained", sharey=True)
    for a, conds, ticks, xl, title in (
            (ax[0], ["equal, 900", "one style 40%", "one style 60%", "one style 80%"], ["20\n(equal)", 40, 60, 80],
             "Share of the most common style (%)", "One style is more common"),
            (ax[1], ["equal, 900", "4 styles", "3 styles", "2 styles", "1 style"], [5, 4, 3, 2, 1],
             "Styles present in the new deck's games", "Some styles are missing")):
        for name, label, color, mk, ls, lw, dx in lines:
            s = d[d.method == name]
            m = un.mean(s, "acc").groupby("pool").mean()[conds]
            k = s.groupby(["pool", "deck"]).acc.mean().groupby("pool").agg(["min", "max"]).loc[conds]
            a.errorbar(np.arange(len(conds)) + dx, m, [m - k["min"], k["max"] - m], color=color, marker=mk, ls=ls, lw=lw, ms=4,
                       elinewidth=0.7, capsize=2, label=label)
        a.axhline(0.2, color="#9A9A9A", lw=0.8, zorder=0)
        a.set(xticks=range(len(conds)), xticklabels=ticks, xlabel=xl, ylim=(0, 1))
        a.set_title(title, loc="left")
    ax[0].text(-0.2, 0.185, "chance", va="top", fontsize=8, color="#6B6B6B")
    ax[0].set_ylabel("Accuracy, styles equal")
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, loc="outside upper center", ncols=3, handlelength=2.8)
    for a, k in zip(ax, "ab"):
        a.annotate(k, (0, 1), xycoords="axes fraction", xytext=(-20, 6), textcoords="offset points", fontweight="bold", fontsize=10)
    fig.savefig(os.path.join(OUT, "fig_fix_uneven_styles.png"), dpi=300)
    return fig


def summarize():
    d, pick = load()
    names = ["no fix", BEST, SAFE, *KINDS]
    new = d[(d.features == NEW) & (d.N == 10)]
    md = ["# Repairing the drop with uneven styles", "",
          f"Made by `fix_uneven_styles.py`. {d.seed.nunique()} seeds, 9 decks, LDA, held-out deck families. Values are mean ± SD over seeds, "
          "after averaging over pools, decks and the 4 families. N = games per player. Accuracy counts the present styles equally "
          "unless stated. Chance: 0.20. Figure: `fig_fix_uneven_styles.png` (N=10; bars = lowest to highest of the 9 decks).", "", NOTES.strip(), "",
          "## N=10, new features", "", un.md_table(table(new).reindex(names), "method"), "",
          "## N=10, new features, styles weighted as they are in the pool", "", un.md_table(table(new, "acc_mix").reindex(names), "method"), ""]
    w = [repr(s) for s in SETTINGS if s[0] == "blend"]
    t = table(new).reindex(w + ["no fix"])
    t.index = [f"{eval(i)[1]}" for i in w] + ["1 (no fix)"]
    md += ["## N=10, blend with one fixed weight for all decks", "",
           "Weight of the new deck's own mean and SD; the rest is the average of the training decks. For reading the trade-off only: "
           "no weight was chosen from this table.", "", un.md_table(t, "weight"), ""]
    for n in NS[1:]:
        md += [f"## N={n}, new features", "", un.md_table(table(d[(d.features == NEW) & (d.N == n)]).reindex(names), "method"), ""]
    md += ["## N=10, old features", "", un.md_table(table(d[(d.features == OLD) & (d.N == 10)]).reindex(names[:3]), "method"), ""]
    k = new.groupby(["method", "pool", "deck"]).acc.mean()
    rows = {}
    for m in names[1:]:
        g = (k[m] - k["no fix"]).unstack("deck").loc[ORDER]
        rows[m] = {p: f"{(g.loc[p] > 0).sum()} of 9 ({g.loc[p].min():+.2f} to {g.loc[p].max():+.2f})" for p in ORDER}
    md += ["## N=10, decks where the fix beats no fix (and the change on the worst and best deck)", "", un.md_table(pd.DataFrame(rows).T, "method"), ""]
    f = new[new.method.isin(["no fix", BEST, SAFE])].copy()
    f["method"] = f.method + " | " + f.family
    s = f.groupby(["method", "pool", "seed", "deck"]).acc.mean().groupby(["method", "pool"]).mean().unstack()[ORDER].map("{:.3f}".format)
    s.index = [i.replace(" | ", ": ") for i in s.index]
    md += ["## N=10, by unseen family", "", un.md_table(s, "method: family"), ""]
    rows = {(f"{fs}, N={n}"): {m: "; ".join(str(eval(pick[fs, n, a, m])) for a in FAMS) for m in names[1:]} for fs in FSETS for n in NS}
    md += ["## Settings chosen, for the new deck family in the order " + ", ".join(FAMS), "",
           "Meaning: blend (w); feature blend (a); reweight (rounds); shift (prior, even, use mix).", "", un.md_table(pd.DataFrame(rows).T, "features"), ""]
    with open(os.path.join(OUT, "fix_uneven_styles_summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))


def tune(fset, a, b, N):
    """Train without families a and b, test on each."""
    d = pd.DataFrame(run(fset, 0, [a, b], [a, b], (N,), lambda n, f: SETTINGS, few_random=True))
    d["not_used"] = np.where(d.family == FAMS[a], FAMS[b], FAMS[a])
    return add_scores(d).groupby(["features", "N", "not_used", "family", "deck", "setting", "pool"], as_index=False).acc.mean()


def final(fset, seed, fam, wanted):
    return run(fset, seed, [fam], [fam], NS, lambda n, f: wanted[n])


def main():
    if sys.argv[1:] == ["summary"]:                            # remake the tables from the saved scores
        summarize()
        return figure()
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
    t = pd.concat(Parallel(-1, verbose=1)(delayed(tune)(f, a, b, n) for f in FSETS for n in NS for a, b in itertools.combinations(range(4), 2)))
    t.round(6).to_csv(os.path.join(OUT, "fix_uneven_styles_settings.csv.gz"), index=False)
    pick = choose(pd.read_csv(os.path.join(OUT, "fix_uneven_styles_settings.csv.gz"), keep_default_na=False))
    always = {repr(s) for s in SETTINGS if s[0] in ("none", "blend")}
    jobs = []
    for f in FSETS:
        for a in range(4):
            want = {n: sorted((eval(s) for s in always | {pick[f, n, FAMS[a], k] for k in [*KINDS, BEST, SAFE]}), key=repr) for n in NS}
            jobs += [(f, s, a, want) for s in seeds]
    res = pd.DataFrame(sum(Parallel(-1, verbose=1)(delayed(final)(*j) for j in jobs), []))
    res.round(5).to_csv(os.path.join(OUT, "fix_uneven_styles.csv.gz"), index=False)
    summarize()
    figure()


if __name__ == "__main__":
    main()
