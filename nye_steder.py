"""Gjentar forsøket med 100 merkede klipp på fem nye steder, med en oppskrift låst på forhånd.

Bruk: python nye_steder.py --data MAPPE --modell PERCHMAPPE --ut resultater
MAPPE inneholder Annotations.csv. Bare klippene hentes, ikke hele opptakene. De lagres i MAPPE/nye_steder/.

Oppskrift, skrevet før noen av disse stedene var hentet eller testet:
  Steder    HaroStraitNorth, BarkleyCanyon, SwanChan, StrGeoN og StrGeoS. HaroStraitSouth er utelatt,
            fordi den ble tatt opp samtidig og like ved HaroStraitNorth.
  Klipp     Tilfeldig, høyst 5 av hver etikett per fil og høyst 400 av hver etikett per sted.
  Etikett   Som i grunnmodell.py. BarkleyCanyon oppgir ikke sikkerhet, så alle kall der regnes som sikre.
  Modell    Låst i velg_modell.py og trent på de fem utviklingsstedene.
  Deling    Halvparten av dagene gir merkede klipp, resten er test. 20 tilfeldige delinger. En deling
            hoppes over hvis en av halvdelene har under 20 klipp av en etikett.
  Merking   100 klipp trekkes tilfeldig, uten å se på etiketten først.
  Grense    Settes på de 100 klippene med kryssvalidering over dager, slik at 95 % av kallene der er med.
  Bekreftet hvis snittet over stedene er minst 90 % av kallene funnet og minst 40 % av resten hoppet over.
Eneste endring etterpå: Ni filer som ikke finnes i lageret, hoppes over.
"""
import argparse, csv, io, json, os, urllib.parse, urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from evaluer import per_sted_skala
from grunnmodell import KLIPP, etiketter
from hent_testsett import LAGER, liste
from lokale_etiketter import scor
from test_modell import hopp_over

STEDER = {"HaroStraitNorth": ("HaroStraitNorth", "vfpa"), "BarkleyCanyon": ("BarkleyCanyon", "onc"),
          "SwanChan": ("SwanChan", "dfo_wdlp"), "StrGeoN1": ("StrGeoN", "dfo_wdlp"), "StrGeoN2": ("StrGeoN", "dfo_wdlp"),
          "StrGeoS1": ("StrGeoS", "dfo_wdlp"), "StrGeoS2": ("StrGeoS", "dfo_wdlp")}
PER_FIL, PER_STED, ANTALL, DELINGER, FUNN = 5, 400, 100, 20, 0.95


class Fjernfil(io.RawIOBase):
    """Leser en fil i lageret bit for bit, slik at bare klippene lastes ned."""

    def __init__(self, navn, storrelse, bit=1 << 19):
        self.url = f"https://storage.googleapis.com/{LAGER}/" + urllib.parse.quote(navn)
        self.n, self.pos, self.bit, self.biter = storrelse, 0, bit, {}

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, p, hvor=0):
        self.pos = p + (0, self.pos, self.n)[hvor]
        return self.pos

    def hent(self, i):
        if i not in self.biter:
            a, b = i * self.bit, min(self.n, (i + 1) * self.bit)
            for forsok in range(4):
                try:
                    q = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b - 1}"})
                    with urllib.request.urlopen(q, timeout=60) as r:
                        d = r.read()
                    if len(d) == b - a:
                        self.biter[i] = d
                        break
                except OSError as feil:
                    print(self.url[-60:], feil)
            else:
                raise RuntimeError(f"Fikk ikke hentet {self.url}")
        return self.biter[i]

    def readinto(self, buf):
        n = max(0, min(len(buf), self.n - self.pos))
        ut = b"".join(self.hent(i) for i in range(self.pos // self.bit, (self.pos + n - 1) // self.bit + 1)) if n else b""
        a = self.pos % self.bit
        buf[:n] = ut[a:a + n]
        self.pos += n
        return n


def velg_klipp(data):
    """Trekker klippene ut fra annoteringene. Klipp som går utenfor filen, faller bort ved henting."""
    ann = defaultdict(list)
    with open(data / "Annotations.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["Dataset"] in STEDER:
                if r["Provider"] == "ONC" and r["KW_certain"] == "NA":
                    r["KW_certain"] = "1"
                ann[r["Soundfile"]].append(r)
    rng, kand = np.random.default_rng(0), defaultdict(list)
    for f in sorted(ann):
        rader = ann[f]
        sted, _ = STEDER[rader[0]["Dataset"]]
        par = etiketter(rader, max(float(r["FileEndSec"]) for r in rader) + KLIPP)
        for e in (0, 1):
            mine = [k for k, q in par if q == e]
            for k in rng.permutation(mine)[:PER_FIL]:
                kand[sted, e].append((rader[0]["Dataset"], f, int(k), e, sted, f"{sted} {min(r['UTC'] for r in rader)[:10]}"))
    return [v[i] for _, v in sorted(kand.items()) for i in rng.permutation(len(v))[:PER_STED]]


def hent_klipp(data, valgt):
    lager = {m: liste(m) for m in {m for _, m in STEDER.values()}}
    ut = data / "nye_steder"
    ut.mkdir(exist_ok=True)
    per_fil = defaultdict(list)
    for v in valgt:
        per_fil[v[0], v[1]].append(v)

    def en(oppgave):
        (datasett, f), klipp = oppgave
        mangler = [v for v in klipp if not (ut / f"{Path(f).stem}__{v[2]}.flac").exists()]
        if not mangler:
            return
        if f not in lager[STEDER[datasett][1]]:
            print("Finnes ikke i lageret:", f, flush=True)
            return
        with sf.SoundFile(Fjernfil(*lager[STEDER[datasett][1]][f])) as fil:
            sr = fil.samplerate
            for v in mangler:
                a, n = int(v[2] * KLIPP * sr), int(KLIPP * sr)
                if a + n > fil.frames:
                    continue
                fil.seek(a)
                x = fil.read(n, always_2d=True).mean(1)
                mal = ut / f"{Path(f).stem}__{v[2]}.flac"
                sf.write(mal.with_suffix(".tmp"), x, sr, format="FLAC", subtype="PCM_24")
                os.replace(mal.with_suffix(".tmp"), mal)

    with ThreadPoolExecutor(24) as ex:
        list(ex.map(en, per_fil.items()))
    return ut


def embeddings(mappe, valgt, modell):
    import tensorflow as tf
    from perch_embeddings import les_klipp
    kjor = tf.saved_model.load(str(modell)).signatures["serving_default"]
    finnes = [v for v in valgt if (mappe / f"{Path(v[1]).stem}__{v[2]}.flac").exists()]
    with ThreadPoolExecutor(4) as ex:
        lest = list(ex.map(lambda v: les_klipp(mappe / f"{Path(v[1]).stem}__{v[2]}.flac", [(0, v[3])])[0], finnes))
    rader = [v for v, x in zip(finnes, lest) if x]
    X = [x[0] for x in lest if x]
    E = []
    for i in range(0, len(X), 32):
        E.append(kjor(inputs=tf.constant(np.stack(X[i:i + 32])))["embedding"].numpy())
        print(f"{i + len(E[-1])}/{len(X)}", flush=True)
    return dict(X=np.concatenate(E), y=np.array([v[3] for v in rader]), s=np.array([v[4] for v in rader]),
                g=np.array([v[1] for v in rader]), k=np.array([v[2] for v in rader]), d=np.array([v[5] for v in rader]))


def en_deling(oppgave):
    E, y, s, T, yt, dag, sted, fro = oppgave
    rng = np.random.default_rng(fro)
    dager = rng.permutation(np.unique(dag))
    merk = np.isin(dag, dager[: len(dager) // 2])
    pool, te = np.flatnonzero(merk), np.flatnonzero(~merk)
    if min(np.bincount(yt[pool], minlength=2).min(), np.bincount(yt[te], minlength=2).min()) < 20:
        return sted, None
    p0 = scor(E, y, s, T, yt, 1e-5, np.array([], int), te)
    N = rng.permutation(pool)[:ANTALL]
    folder = list(StratifiedGroupKFold(min(3, len(np.unique(dag[N]))), shuffle=True, random_state=0).split(N, yt[N], dag[N]))

    def cv(C):
        return np.nanmean([roc_auc_score(yt[N[b]], scor(E, y, s, T, yt, C, N[a], N[b]))
                           if 0 < yt[N[b]].sum() < len(b) else np.nan for a, b in folder] + [0.0])
    C = max((1e-5, 1e-4, 1e-3, 1e-2), key=cv)
    ut = np.zeros(len(N))
    for a, b in folder:
        ut[b] = scor(E, y, s, T, yt, C, N[a], N[b])
    grense = np.quantile(ut[yt[N] == 1], 1 - FUNN)
    p = scor(E, y, s, T, yt, C, N, te)
    pos, neg = yt[te] == 1, yt[te] == 0
    return sted, dict(auc_uten=roc_auc_score(yt[te], p0), hopp_over_uten_ved_95=hopp_over(yt[te], p0),
                      auc_med=roc_auc_score(yt[te], p), hopp_over_med_ved_95=hopp_over(yt[te], p),
                      kall_funnet=np.mean(p[pos] >= grense), hoppet_over=np.mean(p[neg] < grense),
                      kall_blant_merkede=int(yt[N].sum()))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--modell", type=Path, required=True)
    a.add_argument("--ut", type=Path, default=Path("resultater"))
    a = a.parse_args()
    fil = a.ut / "perch_nye.npz"
    if not fil.exists():
        valgt = velg_klipp(a.data)
        print(len(valgt), "klipp valgt", flush=True)
        mappe = hent_klipp(a.data, valgt)
        print("hentet", flush=True)
        np.savez_compressed(fil, **embeddings(mappe, valgt, a.modell))
    f, e, t = np.load(a.ut / "lydmaal.npz"), np.load(a.ut / "perch.npz"), dict(np.load(fil))
    rad = {(b, int(c)): i for i, (b, c) in enumerate(zip(e["g"], e["k"]))}
    E = per_sted_skala(e["X"][[rad[(b, int(c))] for b, c in zip(f["g"], f["k"])]], f["s"])
    y, s = f["y"], f["s"]
    rng = np.random.default_rng(0)  # samme utvalg som i lokale_etiketter.py
    i = np.concatenate([rng.permutation(np.flatnonzero((s == q) & (y == v)))[:300] for q in np.unique(s) for v in (0, 1)])
    T = per_sted_skala(t["X"], t["s"])
    oppg = []
    for q in np.unique(t["s"]):
        m = t["s"] == q
        oppg += [(E[i], y[i], s[i], T[m], t["y"][m], t["d"][m], q, fro) for fro in range(DELINGER)]
    alle = defaultdict(list)
    with ProcessPoolExecutor() as ex:
        for q, r in ex.map(en_deling, oppg):
            alle[str(q)] += [r] if r else []
    res = {}
    for q, r in alle.items():
        m = t["s"] == q
        res[q] = dict(klipp_med=int(t["y"][m].sum()), klipp_uten=int((t["y"][m] == 0).sum()), dager=len(np.unique(t["d"][m])),
                      delinger=len(r), **{n: round(float(np.mean([v[n] for v in r])), 3) for n in (r[0] if r else {})},
                      **{f"{n}_10_90": [round(float(v), 3) for v in np.percentile([v[n] for v in r], [10, 90])]
                         for n in ("kall_funnet", "hoppet_over") if r})
    med = [r for r in res.values() if r["delinger"]]
    snitt = {n: round(float(np.mean([r[n] for r in med])), 3) for n in
             ("auc_uten", "hopp_over_uten_ved_95", "auc_med", "hopp_over_med_ved_95", "kall_funnet", "hoppet_over")}
    ok = snitt["kall_funnet"] >= 0.9 and snitt["hoppet_over"] >= 0.4
    (a.ut / "nye_steder.json").write_text(json.dumps({"steder": res, "snitt": snitt, "bekreftet": ok}, indent=1))
    for q, r in {**res, "snitt": snitt}.items():
        print(q, r)
    print("Bekreftet:", ok)


if __name__ == "__main__":
    main()
