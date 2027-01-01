"""Velger innstillinger for Perch-modellen bare på de fem utviklingsstedene.

Bruk: python velg_modell.py --ut resultater
Hvert sted holdes utenfor etter tur. Innstillingen med høyest snitt-AUC skrives til valg.json.
Teststedene leses aldri her.
"""
import argparse, json, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from evaluer import lytteandel, per_sted_skala


def tren(X, y, s, C):
    """Hvert sted og hver etikett teller like mye, uansett antall klipp."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    w = np.zeros(len(y))
    for t in np.unique(s):
        for e in (0, 1):
            m = (s == t) & (y == e)
            w[m] = 1 / max(1, m.sum())
    return LogisticRegression(C=C, max_iter=1000).fit(X, y, sample_weight=w * len(y) / w.sum())


def prov(oppgave):
    X, y, s, C, skala = oppgave
    X = per_sted_skala(X, s) if skala else (X - X.mean(0)) / (X.std(0) + 1e-6)
    r = []
    for t in np.unique(s):
        p = tren(X[s != t], y[s != t], s[s != t], C).decision_function(X[s == t])
        r.append((roc_auc_score(y[s == t], p), lytteandel(y[s == t], p)))
    return dict(C=C, skala_per_sted=skala, auc=round(float(np.mean([a for a, _ in r])), 3),
                lytteandel_95=round(float(np.mean([b for _, b in r])), 3), auc_per_sted=[round(float(a), 3) for a, _ in r])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ut", type=Path, default=Path("resultater"))
    ut = a.parse_args().ut
    f, e = np.load(ut / "lydmaal.npz"), np.load(ut / "perch.npz")
    rad = {(b, int(c)): i for i, (b, c) in enumerate(zip(e["g"], e["k"]))}
    X = e["X"][[rad[(b, int(c))] for b, c in zip(f["g"], f["k"])]]
    oppg = [(X, f["y"], f["s"], C, skala) for skala in (False, True) for C in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)]
    with ProcessPoolExecutor(2) as ex:
        r = list(ex.map(prov, oppg))
    valgt = max(r, key=lambda q: q["auc"])
    (ut / "valg.json").write_text(json.dumps({"valgt": valgt, "alle": r}, indent=1))
    for q in r:
        print(q)
    print("Valgt:", valgt)


if __name__ == "__main__":
    main()
