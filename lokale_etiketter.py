"""Hvor mange merkede klipp fra det nye stedet trengs? (Utforskende, kjørt etter hovedtesten.)

Bruk: python lokale_etiketter.py --ut resultater
Halvparten av dagene på stedet gir merkede klipp, resten er test. Gjentas med fem delinger.
Regulariseringen velges med kryssvalidering over dager i den merkede halvdelen.
"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from evaluer import per_sted_skala
from test_modell import hopp_over
from velg_modell import tren

ANTALL = [0, 25, 50, 100, 200, 400]


def scor(E, y, s, T, yt, C, N, te):
    """Trener på utviklingsstedene pluss de merkede klippene N, og scorer te."""
    return tren(np.r_[E, T[N]], np.r_[y, yt[N]], np.r_[s, np.full(len(N), "nytt")], C).decision_function(T[te])


def en(oppgave):
    E, y, s, T, yt, dag, sted, n, fro = oppgave
    rng = np.random.default_rng(fro)
    dager = rng.permutation(np.unique(dag))
    merk = np.isin(dag, dager[: len(dager) // 2])
    pool, te = np.flatnonzero(merk), np.flatnonzero(~merk)
    N = np.array([], int)
    C = 1e-5
    if n:
        N = np.concatenate([rng.permutation(pool[yt[pool] == e])[: n // 2] for e in (0, 1)])
        def cv(C):
            deling = StratifiedGroupKFold(3, shuffle=True, random_state=0).split(N, yt[N], dag[N])
            return np.mean([roc_auc_score(yt[N[b]], scor(E, y, s, T, yt, C, N[a], N[b]))
                            for a, b in deling if 0 < yt[N[b]].sum() < len(b)])
        C = max((1e-5, 1e-4, 1e-3, 1e-2), key=cv)
    p = scor(E, y, s, T, yt, C, N, te)
    # I praksis er fasiten ukjent: grensen må settes på de merkede klippene, ikke på testklippene.
    oppnadd = hoppet = np.nan
    if n >= 50:
        ut = np.full(len(N), np.nan)
        for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(N, yt[N], dag[N]):
            ut[b] = scor(E, y, s, T, yt, C, N[a], N[b])
        grense = np.quantile(ut[yt[N] == 1], 0.05)
        oppnadd, hoppet = np.mean(p[yt[te] == 1] >= grense), np.mean(p[yt[te] == 0] < grense)
    return sted, n, [oppnadd, hoppet, roc_auc_score(yt[te], p), hopp_over(yt[te], p), hopp_over(yt[te], p, 0.9), hopp_over(yt[te], p, 0.8)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ut", type=Path, default=Path("resultater"))
    ut = a.parse_args().ut
    f, e, t = (np.load(ut / n) for n in ["lydmaal.npz", "perch.npz", "perch_test.npz"])
    rad = {(b, int(c)): i for i, (b, c) in enumerate(zip(e["g"], e["k"]))}
    E = per_sted_skala(e["X"][[rad[(b, int(c))] for b, c in zip(f["g"], f["k"])]], f["s"])
    y, s = f["y"], f["s"]
    rng = np.random.default_rng(0)  # høyst 300 klipp per sted og etikett holder, siden alle steder veies likt
    i = np.concatenate([rng.permutation(np.flatnonzero((s == q) & (y == v)))[:300] for q in np.unique(s) for v in (0, 1)])
    T = per_sted_skala(t["X"], t["s"])
    oppg = []
    for q in ("NorthBc", "WVanIsl"):  # de to stedene med mange dager
        m = t["s"] == q
        oppg += [(E[i], y[i], s[i], T[m], t["y"][m], t["d"][m], q, n, fro) for n in ANTALL for fro in range(5)]
    res = {}
    with ProcessPoolExecutor() as ex:
        for q, n, v in ex.map(en, oppg):
            res.setdefault(q, {}).setdefault(str(n), []).append(v)
    navn = ["fant_med_grense_fra_merkede", "hoppet_over_med_grense_fra_merkede", "auc", "hopp_over_ved_95", "hopp_over_ved_90", "hopp_over_ved_80"]
    res = {q: {n: dict(zip(navn, [None if np.isnan(q) else round(float(q), 3) for q in np.mean(v, 0)])) for n, v in r.items()} for q, r in res.items()}
    (ut / "lokale_etiketter.json").write_text(json.dumps(res, indent=1))
    for q, r in res.items():
        for n, v in r.items():
            print(q, n, v)


if __name__ == "__main__":
    main()
