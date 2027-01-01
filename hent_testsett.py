"""Henter et tilfeldig utvalg filer fra fire steder som ikke er brukt i utviklingen.

Bruk: python hent_testsett.py --data MAPPE
Krever at Annotations.csv ligger i MAPPE. Utvalget er låst med en fast seed.
"""
import argparse, csv, json, os, random, urllib.parse, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LAGER, PREFIKS = "noaa-passive-bioacoustic", "dclde/2027/dclde_2027_killer_whales/"
TESTSTEDER = {"NorthBc": ("dfo_crp", 250), "WVanIsl": ("dfo_crp", 250),
              "CarmanahPt": ("dfo_wdlp", 50), "StraitofGeorgia": ("vfpa", 50)}


def liste(mappe):
    filer, side = {}, None
    while True:
        q = {"prefix": f"{PREFIKS}{mappe}/audio/", "maxResults": 1000, "fields": "nextPageToken,items(name,size)"}
        if side:
            q["pageToken"] = side
        url = f"https://storage.googleapis.com/storage/v1/b/{LAGER}/o?" + urllib.parse.urlencode(q)
        with urllib.request.urlopen(url, timeout=60) as r:
            svar = json.load(r)
        filer |= {i["name"].split("/")[-1]: (i["name"], int(i["size"])) for i in svar.get("items", [])}
        side = svar.get("nextPageToken")
        if not side:
            return filer


def hent(oppgave):
    (navn, storrelse), data = oppgave
    mal = data / navn[len(PREFIKS):]
    if mal.exists() and mal.stat().st_size == storrelse:
        return
    mal.parent.mkdir(parents=True, exist_ok=True)
    midl = mal.with_name(mal.name + ".part")
    for forsok in range(4):
        try:
            urllib.request.urlretrieve(f"https://storage.googleapis.com/{LAGER}/" + urllib.parse.quote(navn), midl)
            if midl.stat().st_size == storrelse:
                os.replace(midl, mal)
                return
        except OSError as feil:
            print(mal.name, feil)
    raise RuntimeError(f"Fikk ikke hentet {navn}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    data = a.parse_args().data
    kall, andre = defaultdict(set), defaultdict(set)
    with open(data / "Annotations.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["Dataset"] in TESTSTEDER:
                (kall if r["ClassSpecies"] == "KW" else andre)[r["Dataset"]].add(r["Soundfile"])
    lager = {m: liste(m) for m in {m for m, _ in TESTSTEDER.values()}}
    rng, valgt = random.Random(0), []
    for sted, (mappe, n) in TESTSTEDER.items():
        for gruppe in (kall[sted], andre[sted] - kall[sted]):
            finnes = sorted(f for f in gruppe if f in lager[mappe])
            valgt += [lager[mappe][f] for f in rng.sample(finnes, min(n, len(finnes)))]
    print(len(valgt), "filer,", round(sum(s for _, s in valgt) / 1e9, 1), "GB")
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(hent, [(f, data) for f in valgt]))


if __name__ == "__main__":
    main()
