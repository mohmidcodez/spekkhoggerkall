"""Henter Annotations.csv og lyden fra de fem utviklingsstedene, omtrent 16 GB.

Bruk: python hent_data.py --data MAPPE [--maks N]
Med --maks hentes høyst N tilfeldige filer per sted med kall og N uten, for en rask prøve.
Filer som alt er hentet, hoppes over.
"""
import argparse, csv, random, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from grunnmodell import STEDER
from hent_testsett import LAGER, PREFIKS, hent, liste


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--maks", type=int)
    a = a.parse_args()
    a.data.mkdir(parents=True, exist_ok=True)
    fasit = a.data / "Annotations.csv"
    if not fasit.exists():
        urllib.request.urlretrieve(f"https://storage.googleapis.com/{LAGER}/{PREFIKS}Annotations.csv", fasit)
    sted, kall = {}, set()
    with open(fasit, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["Dataset"] in STEDER:
                sted[r["Soundfile"]] = r["Dataset"]
                if r["ClassSpecies"] == "KW":
                    kall.add(r["Soundfile"])
    grupper = defaultdict(list)
    for mappe in ("orcasound", "simres", "smru"):
        for navn, fil in sorted(liste(mappe).items()):
            if navn in sted:
                grupper[sted[navn], navn in kall].append(fil)
    rng = random.Random(0)
    valgt = [f for g in grupper.values() for f in (rng.sample(g, min(a.maks, len(g))) if a.maks else g)]
    print(len(valgt), "filer,", round(sum(s for _, s in valgt) / 1e9, 1), "GB", flush=True)
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(hent, [(f, a.data) for f in valgt]))


if __name__ == "__main__":
    main()
