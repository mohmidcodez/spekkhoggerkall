"""Tester den låste modellen på fire steder som ikke er brukt i utviklingen.

Bruk: python test_modell.py --data MAPPE --ut resultater
Leser valg.json, perch.npz, lydmaal.npz og perch_test.npz.
`andel_uten_kall_som_kan_hoppes_over` er målt der modellen finner 95 % av kallene.
Den avhenger ikke av hvor mange klipp med kall som er trukket ut.
"""
import argparse, json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score

from evaluer import boosting, per_sted_skala
from grunnmodell import KLIPP, SR, features
from velg_modell import tren


def lydmaal(oppgave):
    sti, nr = oppgave
    ut = []
    with sf.SoundFile(sti) as fil:
        sr = fil.samplerate
        g = np.gcd(SR, sr)
        for k in nr:
            fil.seek(int(k * KLIPP * sr))
            x = fil.read(int(KLIPP * sr), always_2d=True).mean(1)
            ut.append(features(resample_poly(x, SR // g, sr // g)))
    return ut


def hopp_over(y, p, maal=0.95):
    grense = np.quantile(p[y == 1], 1 - maal)
    return float((p[y == 0] < grense).mean())


def tall(y, p, filer, n=500):
    """Punktanslag og 95 % intervall. Trekker hele filer."""
    m = lambda i: (roc_auc_score(y[i], p[i]), hopp_over(y[i], p[i]))
    rng, unike = np.random.default_rng(0), np.unique(filer)
    idx = {f: np.flatnonzero(filer == f) for f in unike}
    b = []
    for _ in range(n):
        i = np.concatenate([idx[f] for f in rng.choice(unike, len(unike))])
        if 0 < y[i].sum() < len(i):
            b.append(m(i))
    lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    return {k: [round(float(v), 3) for v in t] for k, *t in
            zip(["auc", "andel_uten_kall_som_kan_hoppes_over"], m(np.arange(len(y))), lo, hi)}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--ut", type=Path, default=Path("resultater"))
    a = a.parse_args()
    valg = json.loads((a.ut / "valg.json").read_text())["valgt"]
    f, e, t = (np.load(a.ut / n) for n in ["lydmaal.npz", "perch.npz", "perch_test.npz"])
    rad = {(b, int(c)): i for i, (b, c) in enumerate(zip(e["g"], e["k"]))}
    E = e["X"][[rad[(b, int(c))] for b, c in zip(f["g"], f["k"])]]
    y, s, T, yt, st, gt, kt = f["y"], f["s"], t["X"], t["y"], t["s"], t["g"], t["k"]

    if valg["skala_per_sted"]:
        A, B = per_sted_skala(E, s), per_sted_skala(T, st)
    else:
        A, B = (E - E.mean(0)) / (E.std(0) + 1e-6), (T - E.mean(0)) / (E.std(0) + 1e-6)
    score = {"Perch, låst valg": tren(A, y, s, valg["C"]).decision_function(B)}

    stier = {p.name: str(p) for p in a.data.glob("*/audio/**/*") if p.suffix in (".wav", ".flac")}
    per_fil = defaultdict(list)
    for g, k in zip(gt, kt):  # klippene ligger samlet per fil
        per_fil[g].append(int(k))
    with ProcessPoolExecutor() as ex:
        L = np.array([x for r in ex.map(lydmaal, [(stier[g], n) for g, n in per_fil.items()], chunksize=8) for x in r])
    assert [g for g, n in per_fil.items() for _ in n] == list(gt)
    score["Enkle lydmål + boosting"] = boosting().fit(f["X"], y).predict_proba(L)[:, 1]

    res = {"klipp": {q: {"kall": int(yt[st == q].sum()), "uten": int((yt[st == q] == 0).sum()),
                         "filer": len(set(gt[st == q])), "dager": len(set(t["d"][st == q])),
                         "dager_med_kall": len(set(t["d"][(st == q) & (yt == 1)]))} for q in np.unique(st)}, "valg": valg}
    for navn, p in score.items():
        res[navn] = {q: tall(yt[st == q], p[st == q], gt[st == q]) for q in np.unique(st)}
        res[navn]["snitt"] = {m: round(float(np.mean([res[navn][q][m][0] for q in np.unique(st)])), 3)
                              for m in ["auc", "andel_uten_kall_som_kan_hoppes_over"]}
    (a.ut / "test.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    np.savez_compressed(a.ut / "test_score.npz", y=yt, s=st, g=gt, k=kt, p=score["Perch, låst valg"])
    for k, v in res.items():
        print(k, json.dumps(v, ensure_ascii=False))


if __name__ == "__main__":
    main()
