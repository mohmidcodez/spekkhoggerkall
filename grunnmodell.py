"""Etiketter og enkle lydmål for spekkhoggerkall i 3-sekunders klipp (DCLDE 2027).

Bruk: python grunnmodell.py --data MAPPE --ut resultater
MAPPE inneholder Annotations.csv og lydmappene orcasound/, simres/ og smru/.
Skriver resultater/lydmaal.npz. Kjør deretter evaluer.py.

Etiketter:
  1 = klippet overlapper minst 0,3 s (eller halve kallet) med et sikkert spekkhoggerkall
  0 = hele filen er merket uten spekkhogger, eller klippet overlapper bare merkede andre lyder
  Klipp uten merking, og klipp med usikre spekkhoggerkall, brukes ikke.
"""
import argparse, csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft

SR, KLIPP, NFFT, HOPP, BAAND = 20000, 3.0, 1024, 512, 40
STEDER = ["LimeKiln", "Tekteksen", "bush_point", "orcasound_lab", "port_townsend"]


def etiketter(annoteringer, varighet):
    """Gir (klippnummer, etikett) for klippene som har en brukbar etikett."""
    har_kall = any(r["ClassSpecies"] == "KW" for r in annoteringer)
    ut = []
    for k in range(int(varighet // KLIPP)):
        a, b = k * KLIPP, (k + 1) * KLIPP
        sikker = usikker = annet = False
        for r in annoteringer:
            t0, t1 = float(r["FileBeginSec"]), float(r["FileEndSec"])
            if r["AnnotationLevel"] == "File" and t0 == t1 == 0:
                # Gjelder hele filen, men motsier seg selv hvis filen også har kall.
                annet |= not har_kall
                continue
            overlapp = min(b, t1) - max(a, t0)
            if overlapp <= 0:
                continue
            if r["ClassSpecies"] != "KW":
                annet = True
            elif r["KW_certain"] == "1" and overlapp >= min(0.3, (t1 - t0) / 2):
                sikker = True
            else:
                usikker = True
        if sikker:
            ut.append((k, 1))
        elif annet and not usikker:
            ut.append((k, 0))
    return ut


def features(x):
    """Statistikk per frekvensbånd (300-9500 Hz), uten det konstante støynivået."""
    f, _, Z = stft(x, SR, nperseg=NFFT, noverlap=NFFT - HOPP, boundary=None)
    P = np.abs(Z) ** 2
    kanter = np.geomspace(300, 9500, BAAND + 1)
    db = np.stack([10 * np.log10(P[(f >= lo) & (f < max(hi, lo + 20))].mean(0) + 1e-12)
                   for lo, hi in zip(kanter[:-1], kanter[1:])])
    db -= np.median(db, axis=1, keepdims=True)
    return np.concatenate([db.std(1), np.percentile(db, 95, axis=1),
                           np.abs(np.diff(db, axis=1)).mean(1)])


def les_fil(oppgave):
    sti, sted, ann = oppgave
    info = sf.info(sti)
    dag = f"{sted} {min(r['UTC'] for r in ann)[:10]}"
    X, rader = [], []
    g = np.gcd(SR, info.samplerate)
    with sf.SoundFile(sti) as fil:
        for k, e in etiketter(ann, info.duration):
            fil.seek(int(k * KLIPP * info.samplerate))
            x = fil.read(int(KLIPP * info.samplerate), always_2d=True).mean(1)
            if len(x) < KLIPP * info.samplerate * 0.99 or x.std() == 0:
                continue
            X.append(features(resample_poly(x, SR // g, info.samplerate // g)))
            rader.append((e, sted, Path(sti).name, k, dag))
    return X, rader


def last(data):
    ann = defaultdict(list)
    with open(data / "Annotations.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["Dataset"] in STEDER:
                ann[r["Soundfile"]].append(r)
    filer = [p for p in sorted(data.glob("*/audio/**/*"))
             if p.suffix in (".wav", ".flac") and p.name in ann]
    oppg = [(str(p), ann[p.name][0]["Dataset"], ann[p.name]) for p in filer]
    X, rader = [], []
    with ProcessPoolExecutor() as ex:
        for a, b in ex.map(les_fil, oppg, chunksize=4):
            X += a; rader += b
    y, s, g, k, d = map(np.array, zip(*rader))
    return dict(X=np.array(X, np.float32), y=y, s=s, g=g, k=k, d=d)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--ut", type=Path, default=Path("resultater"))
    a = a.parse_args()
    a.ut.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.ut / "lydmaal.npz", **last(a.data))


if __name__ == "__main__":
    main()
