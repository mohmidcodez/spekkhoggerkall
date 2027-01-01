"""Sammenligner modellene på samme klipp, med stadig strengere tester.

Bruk: python evaluer.py --ut resultater
Leser lydmaal.npz (grunnmodell.py) og perch.npz (perch_embeddings.py, valgfri).

Tester:
  hele_filer  nye filer, men ofte fra samme dag og sted som treningen
  hele_dager  dager modellen ikke har trent på, fra et sted den kjenner
  nytt_sted   et sted modellen aldri har hørt
Tallene regnes per sted. Snittet over stedene er uvektet.
"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0


def logistisk():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))


def boosting():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                          class_weight="balanced", random_state=SEED)


def lytteandel(y, p, maal=0.95):
    """Andel av klippene et menneske må høre, sortert etter score, for å finne `maal` av kallene."""
    funnet = np.cumsum(y[np.argsort(-p, kind="stable")]) / y.sum()
    return (np.searchsorted(funnet, maal) + 1) / len(y)


def maal(y, p, filer, n=200):
    """AUC, AP og lytteandel med 95 % intervall. Trekker hele filer, fordi klipp i samme fil ligner."""
    def m(i):
        return [roc_auc_score(y[i], p[i]), average_precision_score(y[i], p[i]), lytteandel(y[i], p[i])]
    rng, unike = np.random.default_rng(SEED), np.unique(filer)
    idx = {f: np.flatnonzero(filer == f) for f in unike}
    boot = []
    for _ in range(n):
        i = np.concatenate([idx[f] for f in rng.choice(unike, len(unike))])
        if 0 < y[i].sum() < len(i):
            boot.append(m(i))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return {k: [round(float(v), 3) for v in t]
            for k, *t in zip(["auc", "ap", "lytteandel_95"], m(np.arange(len(y))), lo, hi)}


def per_sted_skala(X, s):
    """Nullstiller nivå og spredning per sted. Bruker lyd fra det nye stedet, men ingen etiketter."""
    X = X.copy()
    for t in np.unique(s):
        m = s == t
        X[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-6)
    return X


def delinger(y, s, g, d):
    kf = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    return {"hele_filer": list(kf.split(s, y, g)), "hele_dager": list(kf.split(s, y, d)),
            "nytt_sted": [(np.flatnonzero(s != t), np.flatnonzero(s == t)) for t in np.unique(s)]}


def kjor(oppgave):
    navn, lag, X, y, s, g, d, test = oppgave
    p = np.zeros(len(y))
    for tr, te in delinger(y, s, g, d)[test]:
        p[te] = lag().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    r = {t: maal(y[s == t], p[s == t], g[s == t]) for t in np.unique(s)}
    r["snitt"] = {k: round(float(np.mean([r[t][k][0] for t in np.unique(s)])), 3)
                  for k in ["auc", "ap", "lytteandel_95"]}
    return test, navn, r


def kurvepunkt(oppgave):
    X, y, s, andel, fro = oppgave
    rng, ut = np.random.default_rng(fro), []
    for t in np.unique(s):
        tr = np.flatnonzero(s != t)
        tr = np.concatenate([rng.choice(tr[y[tr] == k], max(2, int(andel * (y[tr] == k).sum())), replace=False)
                             for k in (0, 1)])
        p = logistisk().fit(X[tr], y[tr]).predict_proba(X[s == t])[:, 1]
        ut.append(roc_auc_score(y[s == t], p))
    return andel, float(np.mean(ut))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ut", type=Path, default=Path("resultater"))
    a = a.parse_args()
    f = np.load(a.ut / "lydmaal.npz")
    X, y, s, g, d, k = (f[n] for n in ["X", "y", "s", "g", "d", "k"])
    sett = {"lydmål + logistisk": (logistisk, X), "lydmål + boosting": (boosting, X)}
    if (a.ut / "perch.npz").exists():
        e = np.load(a.ut / "perch.npz")
        sted = {(b, int(c)): i for i, (b, c) in enumerate(zip(e["g"], e["k"]))}
        E = e["X"][[sted[(b, int(c))] for b, c in zip(g, k)]]
        sett["Perch + logistisk"] = (logistisk, E)
        sett["Perch + logistisk, skalert per sted"] = (logistisk, per_sted_skala(E, s))
    res = {"klipp": {t: {"kall": int(y[s == t].sum()), "uten": int((y[s == t] == 0).sum()),
                         "filer": len(set(g[s == t])), "dager": len(set(d[s == t])),
                         "dager_med_kall": len(set(d[(s == t) & (y == 1)]))} for t in np.unique(s)}}
    oppg = [(n, m, Z, y, s, g, d, t) for n, (m, Z) in sett.items() for t in ["hele_filer", "hele_dager", "nytt_sted"]]
    with ProcessPoolExecutor() as ex:
        for test, navn, r in ex.map(kjor, oppg):
            res.setdefault(test, {})[navn] = r
        kurver = {n: Z for n, (m, Z) in sett.items() if m is logistisk}
        for n, Z in kurver.items():
            punkt = ex.map(kurvepunkt, [(Z, y, s, q, i) for q in (0.01, 0.05, 0.25, 1.0) for i in range(3 if q < 1 else 1)])
            samlet = {}
            for q, v in punkt:
                samlet.setdefault(str(q), []).append(v)
            res.setdefault("laeringskurve_nytt_sted_auc", {})[n] = {q: round(float(np.mean(v)), 3) for q, v in samlet.items()}
    (a.ut / "resultater.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res["klipp"], ensure_ascii=False))
    for test in ["hele_filer", "hele_dager", "nytt_sted"]:
        for n, r in res[test].items():
            print(f"{test:11} {n:36}", *(f"{t}={r[t]['auc'][0]:.2f}/{r[t]['lytteandel_95'][0]:.2f}" for t in np.unique(s)), r["snitt"])
    print(res["laeringskurve_nytt_sted_auc"])


if __name__ == "__main__":
    main()
