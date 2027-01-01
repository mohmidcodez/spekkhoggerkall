"""Lager Perch 2.0-embeddings (1536 tall) for hvert merkede 3-sekunders klipp.

Bruk: python perch_embeddings.py --data MAPPE --modell PERCHMAPPE --ut resultater [--test]
Kan stoppes og startes igjen. Hver ferdige bolk lagres i resultater/perch/.

All lyd går innom 20 kHz, slik at alle stedene får samme båndbredde.
"""
import argparse, csv, os, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Modellen er eksportert for GPU. Dette lar den også kjøre på CPU.
os.environ.setdefault("TF_XLA_FLAGS", "--tf_xla_call_module_disabled_checks=platform")
import numpy as np
import soundfile as sf
import tensorflow as tf
from scipy.signal import resample_poly

from grunnmodell import KLIPP, SR, STEDER, etiketter
from hent_testsett import TESTSTEDER

SR_PERCH, LENGDE = 32000, 160000
START = (LENGDE - int(KLIPP * SR_PERCH)) // 2  # klippet midt i et vindu på 5 s


def oversikt(data, steder, maks):
    """Merkede klipp per fil. Med `maks` trekkes høyst så mange av hver etikett per fil."""
    rng = np.random.default_rng(0)
    ann = defaultdict(list)
    with open(data / "Annotations.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["Dataset"] in steder:
                ann[r["Soundfile"]].append(r)
    for p in sorted(data.glob("*/audio/**/*")):
        if p.suffix in (".wav", ".flac") and p.name in ann:
            par = etiketter(ann[p.name], sf.info(p).duration)
            if maks:
                par = [par[i] for e in (0, 1) for i in rng.permutation([i for i, q in enumerate(par) if q[1] == e])[:maks]]
            yield p, ann[p.name], sorted(par)


def les_klipp(sti, par):
    ut, brukt = [], []
    with sf.SoundFile(sti) as fil:
        sr = fil.samplerate
        g = np.gcd(SR, sr)
        for k, e in par:
            fil.seek(int(k * KLIPP * sr))
            x = fil.read(int(KLIPP * sr), always_2d=True).mean(1)
            if len(x) < KLIPP * sr * 0.99 or x.std() == 0:
                continue
            x = resample_poly(resample_poly(x, SR // g, sr // g), 8, 5)
            x = (x - x.mean())[: LENGDE - START]
            v = np.zeros(LENGDE, np.float32)
            v[START:START + len(x)] = 0.25 * x / np.abs(x).max()
            ut.append(v); brukt.append((k, e))
    return ut, brukt


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--modell", type=Path, required=True)
    a.add_argument("--ut", type=Path, default=Path("resultater"))
    a.add_argument("--test", action="store_true", help="bruk de låste teststedene, høyst 5 klipp av hver etikett per fil")
    a = a.parse_args()
    navn = "perch_test" if a.test else "perch"
    lager = a.ut / navn
    lager.mkdir(parents=True, exist_ok=True)
    kjor = tf.saved_model.load(str(a.modell)).signatures["serving_default"]
    filer = list(oversikt(a.data, TESTSTEDER if a.test else STEDER, 5 if a.test else None))
    bolker = [filer[i:i + 25] for i in range(0, len(filer), 25)]
    for n, bolk in enumerate(bolker):
        mal = lager / f"{n:03d}.npz"
        if mal.exists():
            continue
        with ThreadPoolExecutor(4) as ex:
            lest = list(ex.map(lambda f: les_klipp(f[0], f[2]), bolk))
        X, y, s, g, k, d = [], [], [], [], [], []
        for (p, ann, _), (x, brukt) in zip(bolk, lest):
            X += x
            sted = ann[0]["Dataset"]
            for nr, e in brukt:
                y.append(e); s.append(sted); g.append(p.name); k.append(nr)
                d.append(f"{sted} {min(r['UTC'] for r in ann)[:10]}")
        E = [kjor(inputs=tf.constant(np.stack(X[i:i + 32])))["embedding"].numpy() for i in range(0, len(X), 32)]
        E = np.concatenate(E) if E else np.zeros((0, 1536), np.float32)
        with open(mal.with_suffix(".tmp"), "wb") as fh:
            np.savez_compressed(fh, X=E, y=np.array(y, int), s=np.array(s, "U20"), g=np.array(g, "U80"), k=np.array(k, int), d=np.array(d, "U40"))
        os.replace(mal.with_suffix(".tmp"), mal)
        print(f"{n + 1}/{len(bolker)}", len(E), flush=True)
    deler = [np.load(p) for p in sorted(lager.glob("*.npz"))]
    np.savez_compressed(a.ut / f"{navn}.npz", **{n: np.concatenate([q[n] for q in deler]) for n in "Xysgkd"})


if __name__ == "__main__":
    main()
