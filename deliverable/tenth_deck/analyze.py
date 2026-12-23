"""
Tests for the tenth deck, as written down in test-plan.md before the deck was played.

    python analyze.py features LOGS OUT.csv.gz     raw logs -> one row of features per game (v2_features.py)
    python analyze.py check NEW.csv.gz             engine check: old decks played again, against the stored games
    python analyze.py tests NEW.csv.gz             T1 (main), T2 (uneven styles), T3 (no labels) on the new deck
    python analyze.py tests9 NEW.csv.gz            the same, trained on all nine old decks
    python analyze.py extra NEW.csv.gz             not in the plan: errors by style, ablation, how alike the style patterns are
    python analyze.py summary                      results/summary.md: the new deck next to the nine old decks
    python analyze.py standin                      the same code with MiraclePirateRogue in place of the new deck:
                                                   must give the stored scores of that deck again

The method is not changed. The scripts of log_v2_analysis read one table, out/features.csv, when they start. So this
script copies them into a work folder with another table: the stored games of the training decks, plus the new deck with
its own family name, `tenth`. Holding out that family is then the test.

    tests    training on the 8 old decks outside the combo family (the main test)
    tests9   training on all nine old decks

Writes to results/ in this folder.
"""
import glob
import os
import shutil
import sys
import tempfile
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "log_v2_analysis")
RESULTS = os.path.join(HERE, "results")
TENTH, STANDIN = "AnyfinPaladin", "MiraclePirateRogue"
SEEDS = 10
CELL = ["style", "opp_style", "opp_deck"]


# ---------------------------------------------------------------- features

def features(logs, out):
    sys.path.insert(0, CODE)
    import v2_features as v
    v.DECK_FAMILY.setdefault(TENTH, "tenth")
    files = sorted(glob.glob(os.path.join(logs, "*", "*.jsonl")))
    with Pool() as pool:
        rows = pool.map(v.extract_game, files, chunksize=20)
    bad = [r["_error"] for r in rows if "_error" in r]
    if bad:
        raise SystemExit(f"{len(bad)} logs could not be read: {bad[:3]}")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} games -> {out}")


def stored():
    return pd.read_csv(os.path.join(CODE, "out", "features.csv"))


# ---------------------------------------------------------------- the scripts, on another table

def workspace(table):
    d = tempfile.mkdtemp(prefix="tenth_")
    os.mkdir(os.path.join(d, "out"))
    for f in glob.glob(os.path.join(CODE, "*.py")):
        shutil.copy(f, d)
    table.to_csv(os.path.join(d, "out", "features.csv"), index=False)
    return d


def scripts(ws):
    """-> the modules, imported once per process from this work folder. Use one work folder per pool of processes."""
    if ws not in sys.path:
        sys.path.insert(0, ws)
    import uneven_styles as un
    import cog_experiments as cog
    import fix_uneven_styles as fix
    import new_deck_unknown_styles as nd
    assert cog.OUT.startswith(ws), "scripts of another work folder are loaded"
    return un, cog, fix, nd


def job(ws, what, *a):
    un, cog, fix, nd = scripts(ws)
    new = un.FAMS.index("tenth") if "tenth" in un.FAMS else None
    if what == "t1":                                             # one seed, one feature set
        seed, fset = a
        all_folds = cog.folds
        cog.folds = lambda p, s: (f for f in all_folds(p, s) if f[0] == "tenth")
        rows = cog.run("LOAO", seed, fset, *cog.SETS[fset], cog.NS["LOAO"], kmeans=False)
        cog.folds = all_folds
        return pd.DataFrame(rows)
    if what == "t2 tune":                                        # both `family` and the new deck are left out of training
        fset, family, N = a
        d = pd.DataFrame(fix.run(fset, 0, [family, new], [family], (N,), lambda n, f: fix.SETTINGS, few_random=True))
        d["not_used"] = "tenth"
        return fix.add_scores(d).groupby(["features", "N", "not_used", "family", "deck", "setting", "pool"], as_index=False).acc.mean()
    if what == "t2":
        fset, seed, wanted = a
        return fix.add_scores(pd.DataFrame(fix.run(fset, seed, [new], [new], fix.NS, lambda n, f: wanted[n])))
    if what == "t2 unscaled":
        d = fix.add_scores(pd.DataFrame(un.run("raw+choice", a[0], new)))
        return d
    if what == "confusion":                                      # as T1 at N=10, all features. -> counts, true x named
        seed = a[0]
        cols = cog.SETS["raw+choice+deckz"][0]
        tr, te = next((x, y) for f, x, y in cog.folds("LOAO", seed) if f == "tenth")
        A, B = cog.prep(cols, True, tr, te)
        rng = np.random.default_rng([seed, 10])
        m = un.LinearDiscriminantAnalysis().fit(*cog.train_fps(A, cog.Y[tr], cog.DECK[tr], 10, rng))
        X, y = cog.test_fps(B, cog.Y[te], cog.DECK[te], 10, rng)
        c = pd.crosstab(pd.Categorical.from_codes(y, un.STYLES), pd.Categorical.from_codes(m.predict(X), un.STYLES), dropna=False)
        return c.rename_axis("true").reset_index().assign(seed=seed)
    if what == "ablation":                                       # as cog_experiments.main, N=10
        seed, group = a
        cols = [c for c in cog.RAW + cog.CH if c not in cog.GROUPS.get(group, [])]
        folds = [f for f in cog.folds("LOAO", seed) if f[0] == "tenth"]
        all_folds, cog.folds = cog.folds, lambda p, s: folds
        rows = cog.run("LOAO", seed, group, cols, True, (10,), kmeans=False)
        cog.folds = all_folds
        return pd.DataFrame(rows)
    if what == "t3":
        cond, seed, deck = a
        return pd.DataFrame(nd.run("raw+choice", cond, deck, seed, (10, 25, 50), False))
    raise ValueError(what)


def many(ws, jobs):
    return pd.concat(Parallel(4)(delayed(job)(ws, *j) for j in jobs), ignore_index=True)


def tests(table, deck, name):
    """T1 to T3 for the family `tenth` of this table. -> three tables of scores"""
    ws = workspace(table)
    un, cog, fix, nd = scripts(ws)
    os.makedirs(RESULTS, exist_ok=True)

    t1 = many(ws, [("t1", s, f) for s in range(SEEDS) for f in cog.SETS])
    t1.to_csv(os.path.join(RESULTS, f"{name}_t1.csv"), index=False)

    others = [i for i, f in enumerate(un.FAMS) if f != "tenth"]
    tune = many(ws, [("t2 tune", f, i, n) for f in fix.FSETS for i in others for n in fix.NS])
    pick = fix.choose(tune)
    names = [*fix.KINDS, fix.BEST, fix.SAFE]
    jobs = []
    for f in fix.FSETS:
        want = {n: sorted({("none",)} | {eval(pick[f, n, "tenth", k]) for k in names}, key=repr) for n in fix.NS}
        jobs += [("t2", f, s, want) for s in range(SEEDS)]
    d = many(ws, jobs)
    parts = [d[d.setting == repr(("none",))].assign(method="no fix")]
    for k in names:
        parts.append(d[d.setting == [pick[f, n, "tenth", k] for f, n in zip(d.features, d.N)]].assign(method=k))
    t2 = pd.concat(parts, ignore_index=True)
    plain = many(ws, [("t2 unscaled", s) for s in range(SEEDS)])            # no scaling: the pool changes only which styles count
    base = plain[plain.pool == "all games"].set_index(["N", "seed"])[[f"recall_{s}" for s in un.STYLES]]
    x = t2[(t2.features == fix.NEW) & (t2.method == "no fix")].copy()
    x[base.columns] = base.loc[pd.MultiIndex.from_frame(x[["N", "seed"]])].to_numpy()
    t2 = pd.concat([t2, fix.add_scores(x).assign(method="no scaling", setting="")], ignore_index=True)
    t2.round(5).to_csv(os.path.join(RESULTS, f"{name}_t2.csv.gz"), index=False)

    t3 = many(ws, [("t3", c, s, deck) for c in ("main", "few") for s in range(SEEDS)])
    t3["hit"] = t3.K_hat == t3.K_true
    t3.round(5).to_csv(os.path.join(RESULTS, f"{name}_t3.csv.gz"), index=False)
    shutil.rmtree(ws)
    show(t1, t2, t3)
    print("\nT2 settings:", {k[1:]: v for k, v in pick.items() if k[0] == fix.NEW and k[3] in (fix.BEST, fix.SAFE)})
    return t1, t2, t3


def show(t1, t2, t3):
    pd.set_option("display.width", 200)
    print("\nT1 accuracy\n", t1.groupby(["features", "N"]).lda_acc.mean().unstack().round(3))
    m = t2[t2.features == "raw+choice+deckz"].groupby(["N", "method", "pool", "seed"]).acc.mean().groupby(["N", "method", "pool"]).mean()
    print("\nT2 accuracy, present styles counted equally\n", m.unstack().round(3).to_string())
    m = t3[(t3.space + " + " + t3.estimator).isin(["noise + gap", "transfer + classifier"])]
    print("\nT3 share with the right number of styles\n", m.groupby(["condition", "space", "N"]).hit.mean().unstack().round(3))
    print("\nT3 ARI, all 5 styles\n", m[m.K_true == 5].groupby(["condition", "space", "N"]).ari.mean().unstack().round(3))
    print("\nT3 ARI, 1 to 5 styles\n", m.groupby(["condition", "space", "N"]).ari.mean().unstack().round(3))


def standin():
    d = stored()
    d.loc[d.deck == STANDIN, "deck_family"] = "tenth"            # the only combo deck, so this is the combo fold of the paper
    t1, t2, t3 = tests(d, STANDIN, "standin")
    out, bad = os.path.join(CODE, "out"), 0

    def same(what, a, b):
        nonlocal bad
        k = a.index.intersection(b.index)
        ok = len(k) == len(a) and np.allclose(a.loc[k].to_numpy(float), b.loc[k].to_numpy(float), atol=2e-5)
        bad += not ok
        print(f"{what}: {'same' if ok else 'DIFFERENT'} ({len(k)} of {len(a)} scores compared)")

    key = ["features", "N", "seed"]
    b = pd.read_csv(os.path.join(out, "cog_repeated.csv"))
    b = b[(b.protocol == "LOAO") & (b.fold == "combo_tempo")]
    same("T1", t1.set_index(key).lda_acc, b.set_index(key).lda_acc)
    key = ["features", "N", "seed", "pool", "which", "setting"]
    rec = [c for c in t2 if c.startswith("recall_")]
    b = pd.read_csv(os.path.join(out, "fix_uneven_styles.csv.gz"), keep_default_na=False)
    a = t2[t2.setting != ""].drop_duplicates(key)
    same("T2", a.set_index(key)[rec], b[b.deck == STANDIN].set_index(key)[rec])
    key = ["condition", "N", "seed", "K_true", "space", "estimator"]
    b = pd.read_csv(os.path.join(out, "new_deck_runs.csv.gz"), keep_default_na=False)
    b = b[(b.deck == STANDIN) & (b.features == "raw+choice") & (b.also_held_out == "") & (b.hidden_style == "")]
    same("T3", t3.set_index(key).ari, b.set_index(key).ari)
    return bad


# ---------------------------------------------------------------- engine check

def check(new):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    old = stored()
    ws = workspace(old)
    un, cog, fix, nd = scripts(ws)
    F = cog.RAW + cog.CH
    assert len(F) == 32
    cell = ["deck", *CELL]
    print(f"new games: {len(new)}, old games: {len(old)}")

    def like_new(seed):                                          # old games with the same decks, styles and opponents
        want = new.groupby(cell).size()
        r = np.random.default_rng(seed)
        idx = old.groupby(cell).indices
        return old.iloc[np.concatenate([r.permutation(idx[k])[:n] for k, n in want.items()])]

    # 1. can old and new games be told apart?
    g = old.groupby(["style", "deck"])[F]
    mu, sd = g.mean(), g.std().replace(0, np.nan)

    def scaled(d):
        k = pd.MultiIndex.from_frame(d[["style", "deck"]])
        return (d[F].to_numpy(float) - mu.loc[k].to_numpy()) / sd.loc[k].to_numpy()

    def auc(a, b, seed):
        X, y = np.vstack([scaled(a), scaled(b)]), np.r_[np.zeros(len(a)), np.ones(len(b))]
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        m = HistGradientBoostingClassifier(random_state=seed)
        return roc_auc_score(y, cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1])

    aucs = [auc(like_new(s), new, s) for s in range(5)]
    print(f"1. AUC old against new: {np.mean(aucs):.3f} (5 samples: {min(aucs):.3f} to {max(aucs):.3f}). Limit 0.55")

    # 2. did a feature move?
    # the old mean of every cell is 0 after scaling, so the new mean is the difference
    Z = new.assign(**dict(zip(F, scaled(new).T))).groupby(["style", "deck"])[F].mean()
    move = Z.mean()
    se = (1 / new.groupby(["style", "deck"]).size()).pow(0.5).mean() / np.sqrt(len(Z))
    t = pd.DataFrame({"mean difference (SD)": move, "largest cell": Z.abs().max()}).sort_values(
        "mean difference (SD)", key=abs, ascending=False)
    print(f"2. Largest mean difference over the {len(Z)} cells: {move.abs().max():.3f} SD ({move.abs().idxmax()}). Limit 0.10. "
          f"Chance alone moves a feature by about {se:.3f}")
    print(t.head(8).round(3).to_string())

    # 3. does the method read the new games as well as the old ones?
    rows = []
    for seed in range(SEEDS):
        keep = np.random.default_rng(1000 + seed).random(len(cog.df)) < 0.8
        for f, fam in enumerate(un.FAMS):
            tr = np.flatnonzero(keep & (cog.FAM != f))
            for fset in ("raw+choice+deckz", "raw+deckz"):
                cols = cog.SETS[fset][0]
                P = un.Prep(cols, True, tr)
                rng = np.random.default_rng([seed, 10])
                m = un.LinearDiscriminantAnalysis().fit(*cog.train_fps(P.A, cog.Y[tr], cog.DECK[tr], 10, rng))
                for who, d in (("new", new), ("old", like_new(100 + seed))):
                    for deck in np.unique(d.deck[d.deck_family == fam]):
                        e = d[d.deck == deck].reset_index(drop=True)
                        R, y = e[cols].to_numpy(float), pd.Categorical(e["style"], categories=un.STYLES).codes
                        r = np.random.default_rng([seed, 11])
                        hits = []
                        for _ in range(20):                      # few players per draw, so many draws
                            s = un.test_sets(y, np.zeros(len(y), int), 10, r)
                            hits.append((m.predict(P.new(R, R)[s].mean(1)) == y[s[:, 0]]).mean())
                        rows.append((who, fset, seed, fam, deck, np.mean(hits)))
    a = pd.DataFrame(rows, columns=["games", "features", "seed", "family", "deck", "acc"])
    s = a.groupby(["features", "games", "family", "deck"]).acc.mean().groupby(["features", "games", "family"]).mean()
    s = s.groupby(["features", "games"]).mean().unstack()
    gap = abs(s.loc["raw+choice+deckz", "new"] - s.loc["raw+choice+deckz", "old"])
    print(f"3. Main test, N=10: new games {s.loc['raw+choice+deckz', 'new']:.3f}, old games {s.loc['raw+choice+deckz', 'old']:.3f}, "
          f"difference {gap:.3f}. Limit 0.03")
    print(s.round(3).to_string())
    print(a[a.features == "raw+choice+deckz"].groupby(["deck", "games"]).acc.mean().unstack().round(3).to_string())
    ok = np.mean(aucs) <= 0.55, move.abs().max() <= 0.10, gap <= 0.03
    print("PASS" if all(ok) else "FAIL", ok)
    os.makedirs(RESULTS, exist_ok=True)
    t.round(4).to_csv(os.path.join(RESULTS, "check_features.csv"))
    a.round(5).to_csv(os.path.join(RESULTS, "check_accuracy.csv"), index=False)
    pd.DataFrame({"rule": ["AUC", "largest mean difference", "accuracy difference"], "value": [np.mean(aucs), move.abs().max(), gap],
                  "limit": [0.55, 0.10, 0.03], "pass": ok}).round(4).to_csv(os.path.join(RESULTS, "check_rules.csv"), index=False)
    shutil.rmtree(ws)


def extra(path):
    """Not in the plan. Written before the new deck was played, but it has no pass mark and changes nothing."""
    new, old = pd.read_csv(path).assign(deck_family="tenth"), stored()
    ws = workspace(pd.concat([old[old.deck_family != "combo_tempo"], new], ignore_index=True))
    un, cog, fix, nd = scripts(ws)
    c = many(ws, [("confusion", s) for s in range(SEEDS)]).groupby("true")[un.STYLES].sum()
    c = c.div(c.sum(axis=1), axis=0)
    c.round(4).to_csv(os.path.join(RESULTS, "extra_confusion.csv"))
    print("Named as (share of the players of each true style), N=10\n", c.round(3).to_string())
    a = many(ws, [("ablation", s, g) for s in range(SEEDS) for g in ["nothing", *cog.GROUPS]]).groupby("features").lda_acc.mean()
    a = (a - a["nothing"]).drop("nothing").sort_values()
    a.round(4).to_csv(os.path.join(RESULTS, "extra_ablation.csv"))
    print("\nChange in accuracy without a feature group, N=10\n", a.round(3).to_string())
    # style pattern of a deck: the five style means of each feature, scaled by deck
    d = pd.concat([old, new], ignore_index=True)
    F = cog.RAW + cog.CH
    z = d.groupby("deck")[F].transform(lambda x: (x - x.mean()) / (x.std() or np.nan))
    m = z.groupby([d.deck, d["style"]]).mean()
    rows = []
    for k in sorted(d.deck.unique()):
        ref = m.drop({k, TENTH}, level=0).groupby(level=1).mean()
        for name, cols in (("raw", cog.RAW), ("choice", cog.CH)):
            x, y = m.loc[k][cols].to_numpy().ravel(), ref[cols].to_numpy().ravel()
            ok = ~np.isnan(x) & ~np.isnan(y)
            rows.append((k, name, np.corrcoef(x[ok], y[ok])[0, 1]))
    r = pd.DataFrame(rows, columns=["deck", "features", "correlation"])
    r.round(4).to_csv(os.path.join(RESULTS, "extra_style_pattern.csv"), index=False)
    print("\nCorrelation of a deck's style pattern with the average of the other old decks\n",
          r.pivot(index="deck", columns="features", values="correlation").round(3).to_string())
    shutil.rmtree(ws)


def summary():
    """The new deck next to the nine old decks, each with its own family held out (stored scores)."""
    out, md = os.path.join(CODE, "out"), ["# The tenth deck: scores", "",
          "Made by `analyze.py summary`. Mean of 10 seeds. Old decks: stored scores of the paper, each with its family left out of "
          "training. `8 decks` = main test, trained on the 8 old decks outside the combo family. `9 decks` = trained on all nine.", ""]
    names = {"train8": "new deck (8 decks)", "train9": "new deck (9 decks)"}

    def block(title, new, old, order=None):
        """new: {column name: scores by row}. old: scores by row x deck"""
        t = pd.DataFrame({**new, "old decks, mean": old.mean(axis=1), "lowest": old.min(axis=1), "highest": old.max(axis=1),
                          "new deck's place": pd.Series({i: f"{1 + (old.loc[i] > new[names['train8']][i]).sum()} of 10" for i in old.index})})
        t = t.reindex(order or list(next(iter(new.values())).index))
        f = lambda v: v if isinstance(v, str) else "" if np.isnan(v) else f"{v:.3f}"
        md.extend([f"## {title}", "", "| | " + " | ".join(t.columns) + " |", "|" + "---|" * (len(t.columns) + 1)] +
                  [f"| {i} | " + " | ".join(map(f, r)) + " |" for i, r in zip(t.index, t.values)] + [""])

    # T1: the stored file of scores has whole families, so the old decks come from uneven_styles.py (same players, same model)
    u = pd.read_csv(os.path.join(out, "uneven_styles.csv.gz"), keep_default_na=False)
    u = u[(u.pool == "all games") & u.features.isin(["raw+choice+deckz", "raw+deckz"])]
    u["acc"] = u[[c for c in u if c.startswith("recall_")]].mean(axis=1)
    t1 = {n: pd.read_csv(os.path.join(RESULTS, f"{k}_t1.csv")) for k, n in names.items()}
    for f, label in (("raw+choice+deckz", "all features"), ("raw+deckz", "raw features")):
        rows = lambda s: s.rename(index=lambda n: f"N={n}")
        block(f"T1, main test: accuracy, {label}, scaled by deck",
              {n: rows(d[d.features == f].groupby("N").lda_acc.mean()) for n, d in t1.items()},
              rows(u[u.features == f].groupby(["N", "deck"]).acc.mean().unstack()))
    md.append("N=5 has no stored score by deck.\n")

    t2 = {n: pd.read_csv(os.path.join(RESULTS, f"{k}_t2.csv.gz"), keep_default_na=False) for k, n in names.items()}
    ws = workspace(stored())
    un, cog, fix, nd = scripts(ws)
    fix.OUT = un.OUT = nd.OUT = out
    o, _ = fix.load()
    v = pd.read_csv(os.path.join(out, "uneven_styles.csv.gz"), keep_default_na=False)
    v = v[(v.features == "raw+choice") & (v.pool == "all games") & (v.N == 10)]
    v = v.assign(acc=v[[c for c in v if c.startswith("recall_")]].mean(axis=1)).groupby("deck").acc.mean()
    for m, label in (("no fix", "no fix"), (fix.BEST, "strong fix"), (fix.SAFE, "careful fix"), ("no scaling", "no scaling")):
        pick = lambda d: d[(d.features == fix.NEW) & (d.N == 10) & (d.method == m)]
        old = pick(o).groupby(["pool", "deck"]).acc.mean().unstack() if m != "no scaling" else pd.DataFrame({p: v for p in fix.ORDER}).T
        mean = lambda d: pick(d).groupby(["pool", "seed"]).acc.mean().groupby("pool").mean()
        block(f"T2, uneven styles, N=10: {label}", {n: mean(d) for n, d in t2.items()}, old, fix.ORDER)

    t3 = {n: pd.read_csv(os.path.join(RESULTS, f"{k}_t3.csv.gz")) for k, n in names.items()}
    r = pd.read_csv(os.path.join(out, "new_deck_runs.csv.gz"), keep_default_na=False)
    r = r[(r.features == "raw+choice") & (r.also_held_out == "") & (r.hidden_style == "") & (r.N <= 50)]
    r["hit"] = r.K_hat == r.K_true
    for col, k5, label in (("hit", False, "share of runs with the right number of styles"), ("ari", True, "ARI, all 5 styles present")):
        for sp, es, who in (("noise", "gap", "grouping, no labels"), ("transfer", "classifier", "trained classifier")):
            if col == "hit" and es == "classifier":
                continue
            pick = lambda d: d[(d.space == sp) & (d.estimator == es) & (~np.bool_(k5) | (d.K_true == 5)) & d.condition.isin(["main", "few"])]
            rows = lambda s: s.rename(index={"main": "all games", "few": "18 players per style"}, level=0)
            flat = lambda s: s.set_axis([f"{a}, N={b}" for a, b in s.index])
            block(f"T3, {label}: {who}", {n: flat(rows(pick(d).groupby(["condition", "N"])[col].mean())) for n, d in t3.items()},
                  flat(rows(pick(r).groupby(["condition", "N", "deck"])[col].mean().unstack())))
    shutil.rmtree(ws)
    with open(os.path.join(RESULTS, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))


def tenth(path):
    new, old = pd.read_csv(path).assign(deck_family="tenth"), stored()
    assert set(new.deck) == {TENTH}
    print("==== train8: the 8 old decks outside the combo family (main test)")
    tests(pd.concat([old[old.deck_family != "combo_tempo"], new], ignore_index=True), TENTH, "train8")


def tenth9(path):
    new, old = pd.read_csv(path).assign(deck_family="tenth"), stored()
    print("==== train9: all nine old decks")
    tests(pd.concat([old, new], ignore_index=True), TENTH, "train9")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "features":
        features(*sys.argv[2:4])
    elif what == "check":
        check(pd.read_csv(sys.argv[2]))
    elif what in ("tests", "tests9"):                            # two commands, because each needs its own copy of the scripts
        (tenth if what == "tests" else tenth9)(sys.argv[2])
    elif what == "extra":
        extra(sys.argv[2])
    elif what == "summary":
        summary()
    elif what == "standin":
        sys.exit(standin())
    else:
        sys.exit(__doc__)
