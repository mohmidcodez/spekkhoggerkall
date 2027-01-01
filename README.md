# Spekkhoggerkall i undervannsopptak

Hvor mye lyttearbeid kan en modell spare, og holder det på et sted den aldri har hørt?

Prosjektet bruker Python, scikit-learn og lydmodellen Perch 2.0 fra Google. Opptakene er merkede 3-sekunders klipp fra NOAA.

**Resultat:** Med 100 merkede klipp fra hvert av fem nye steder fant modellen i snitt 93 % av klippene med spekkhogger, og 77 % av resten kunne hoppes over.

## Slik virker det

1. Perch gjør hvert klipp om til 1 536 tall.
2. Tallene skaleres for hvert opptakssted, slik at forskjeller i utstyr og bakgrunnsstøy betyr mindre.
3. En logistisk regresjon skiller klipp med kall fra klipp uten.
4. 100 merkede klipp fra det nye stedet tilpasser modellen og setter grensen for hva som kan hoppes over.

## Bekreftet på fem nye steder

Oppskriften var låst før lyden ble hentet. Tallene er snitt over 20 tilfeldige delinger. AUC måler hvor godt modellen skiller klippene: 1,0 er perfekt og 0,5 er ren gjetting.

| Sted | AUC uten merkede klipp | AUC med 100 | Kall funnet | Hoppet over |
| --- | --- | --- | --- | --- |
| BarkleyCanyon | 0,81 | 0,91 | 91 % | 67 % |
| HaroStraitNorth | 0,95 | 0,97 | 92 % | 90 % |
| StrGeoN | 0,95 | 0,97 | 95 % | 81 % |
| StrGeoS | 0,86 | 0,92 | 94 % | 67 % |
| SwanChan | 0,91 | 0,95 | 91 % | 79 % |
| **Snitt** | **0,89** | **0,94** | **93 %** | **77 %** |

## Uten merkede klipp holder det ikke

Den samme modellen ble først testet på fire andre steder, uten noen merkede klipp derfra. Da kunne bare 18 % av klippene uten kall hoppes over når 95 % av kallene skulle finnes. Derfor ble de 100 merkede klippene en del av oppskriften.

| Sted | AUC, Perch | AUC, enkle lydmål | Hoppet over, Perch |
| --- | --- | --- | --- |
| NorthBc | 0,78 | 0,59 | 26 % |
| WVanIsl | 0,78 | 0,54 | 23 % |
| CarmanahPt | 0,85 | 0,78 | 3 % |
| StraitofGeorgia | 0,82 | 0,69 | 19 % |
| **Snitt** | **0,81** | **0,65** | **18 %** |

## Testen må være streng nok

AUC på de fem stedene modellen ble utviklet på:

| Modell | Nye filer | Nye dager | Nytt sted |
| --- | --- | --- | --- |
| Enkle lydmål + boosting | 0,88 | 0,70 | 0,68 |
| Perch + logistisk regresjon | 0,94 | 0,79 | 0,79 |
| Perch, skalert per sted | 0,92 | 0,87 | 0,85 |

En test på nye filer gir for gode tall, fordi filene ofte er fra samme dag som treningen.

## Begrensninger

- Alle stedene ligger i samme havområde.
- Bare merkede klipp er med. Modellen er ikke testet på et sammenhengende døgnopptak, der kall er sjeldne.
- Fasiten er ikke perfekt. I en egen lyttetest på 40 klipp var vurderingen sikker for 31, og 26 av dem stemte med fasiten.
- Skaleringen per sted ble prøvd etter at de første resultatene på utviklingsstedene var sett.

## Kjør det selv

```
pip install -r requirements.txt
python hent_data.py --data data --maks 6
python grunnmodell.py --data data --ut prove
python evaluer.py --ut prove
```

Dette er en rask prøve med rundt 1 GB lyd og bare de enkle lydmålene. Tallene blir derfor ikke de samme som over. Uten `--maks` hentes alt, omtrent 16 GB.

Går `evaluer.py` tregt, så sett miljøvariabelen `OMP_NUM_THREADS=1` først. Da slipper prosessene å konkurrere om kjernene.

Hele forsøket, helst med GPU:

```
mkdir perch
curl -sS https://storage.googleapis.com/chirp-public-bucket/models/perch_v2/perch_v2.tar.gz | tar xz -C perch
python hent_data.py --data data
python grunnmodell.py --data data
python perch_embeddings.py --data data --modell perch
python evaluer.py
python velg_modell.py
mkdir data_test data_nye
cp data/Annotations.csv data_test/
cp data/Annotations.csv data_nye/
python hent_testsett.py --data data_test
python perch_embeddings.py --data data_test --modell perch --test
python test_modell.py --data data_test
python lokale_etiketter.py
python nye_steder.py --data data_nye --modell perch
```

Skriptene skriver til `resultater/`, der tallene fra forsøket alt ligger.

## Filer

| Fil | Hva den gjør |
| --- | --- |
| `hent_data.py`, `hent_testsett.py` | Henter lyd fra NOAAs åpne lager |
| `grunnmodell.py` | Etiketter og enkle lydmål for hvert klipp |
| `perch_embeddings.py` | Gjør hvert klipp om til 1 536 tall med Perch |
| `evaluer.py` | Sammenligner modellene på tre stadig strengere tester |
| `velg_modell.py` | Velger innstillinger på de fem utviklingsstedene |
| `test_modell.py` | Tester den låste modellen på fire nye steder |
| `lokale_etiketter.py` | Måler hvor mye noen merkede klipp hjelper |
| `nye_steder.py` | Bekrefter oppskriften på fem andre steder |

## Data

[DCLDE 2027 Killer Whale Annotations](https://doi.org/10.25921/15ey-mh50), NOAA National Centers for Environmental Information. Lyden og annoteringene er ikke kopiert hit. Skriptene henter dem fra NOAA, og vilkårene står ved datasettet.
