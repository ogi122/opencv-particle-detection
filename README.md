# Detekcija feromagnetnih čestica na mikroskopskim slikama

Domaći zadatak iz OpenCV-a: na mikroskopskim snimcima poprečnog presjeka magnetnog prstena
treba pronaći svaku pojedinačnu feromagnetnu česticu i za nju upisati orijentisani
bounding box (centar, dužine stranica, ugao) i površinu u CSV fajl.

Rješenje koristi **isključivo klasične OpenCV operacije** (prag, morfologija, povezane
komponente, `cv2.minAreaRect`). Modeli mašinskog učenja se ne koriste.

## Rezultat

Mjereno zvaničnim ocjenjivačem `grade.py` nad priloženim referentnim anotacijama
(area-weighted mean F1 preko IoU pragova 0.50 – 0.95):

| slika | detektovano | referentno | mean F1 |
|-------|------------:|-----------:|--------:|
| V1    | 749 | 737 | 0.7962 |
| V2    | 961 | 913 | 0.8182 |
| V3    | 507 | 463 | 0.4194 |
| V4    | 871 | 858 | 0.7260 |
| V5    | 329 | 399 | 0.4632 |
| V6    | 556 | 558 | 0.7480 |
| **ukupno** | | | **0.6619** |

Primjer detekcije na slici V2 (crveno su detektovani okviri):

![V2](visualizations/V2.jpg)

## Kako radi

Čestice su svijetle (bakarno-crvenkaste), a izolacija između njih je tamna. Algoritam
za svaku sliku radi sljedeće:

1. **Zagladi sliku** Gaussovim blurom i uzme jedan kanal u kojem su čestice svijetle
   (V iz HSV-a, crveni kanal ili sivu sliku).
2. **Otsu prag** na tom kanalu odvaja čestice od izolacije. Prag se sam prilagodi
   svakoj slici, pa ne zavisi od toga koliko je snimak osvijetljen.
3. **Black-hat transformacija** pronalazi tanke tamne pukotine između čestica koje se
   dodiruju. Ti pikseli se brišu iz maske i time se susjedne čestice razdvajaju.
4. **Opening** uklanja sitan šum i tanke veze.
5. **Povezane komponente**: svaka komponenta je jedna čestica.
6. *(opciono, po slici)* **Obrezivanje repova**: kernel srazmjeran veličini čestice
   odsiječe tanke mostove prema susjedu, pa okvir pokriva samo kompaktno jezgro.
7. **Vraćanje obrisa**: brisanje pukotina je čestice malo „skupilo“, pa im se obris
   vraća dilatacijom, ali samo na pikselima koji su bili svijetli.
8. Za svaku česticu se `cv2.minAreaRect` računa orijentisani okvir, a `area_px` je
   stvaran broj piksela čestice.

## Struktura projekta

```text
opencv-detekcija-cestica/
├── detekcija_cestica.py   # detektor (glavni program)
├── grade.py               # ocjenjivač (dobijen uz zadatak)
├── requirements.txt       # potrebne biblioteke
├── images/                # ulazne mikroskopske slike V1..V6
├── gt/                    # referentne anotacije, koristi ih samo grade.py
├── predictions/           # CSV fajlovi koje proizvodi detektor
└── visualizations/        # slike sa nacrtanim okvirima
```

Detektor čita samo `images/`. Referentni fajlovi iz `gt/` koriste se isključivo za
provjeru rezultata pomoću `grade.py`.

## Instalacija

Testirano sa Python 3.12.

**Windows (PowerShell):**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Pokretanje

Detekcija nad svim slikama iz `images/`:

```bash
python detekcija_cestica.py
```

Program pravi `predictions/V1.csv` ... `predictions/V6.csv` i slike sa okvirima u
`visualizations/`. Dostupne opcije:

| opcija | značenje |
|--------|----------|
| `--images PUTANJA` | folder sa ulaznim slikama (podrazumijevano `images/`) |
| `--output PUTANJA` | folder za CSV rezultate (podrazumijevano `predictions/`) |
| `--visualizations PUTANJA` | folder za slike sa okvirima |
| `--no-visualizations` | ne čuva slike sa okvirima |

Provjera rezultata ocjenjivačem:

```bash
python grade.py gt predictions
```

Očekivani ispis završava sa `mean_f1 = 0.6619`.

## Format izlaznih CSV fajlova

Jedan red je jedna čestica. Zaglavlje je obavezno.

| kolona | značenje |
|--------|----------|
| `centroid_x`, `centroid_y` | centar čestice u pikselima (x je kolona, y je vrsta) |
| `area_px` | površina čestice, tj. broj piksela koji joj pripadaju |
| `major_axis_px` | dužina duže strane okvira |
| `minor_axis_px` | dužina kraće strane okvira |
| `orientation_deg` | ugao duže strane u opsegu [0, 180) |

## Parametri po slici

Boja i osvijetljenost bakra se razlikuju od snimka do snimka, pa svaka slika ima svoj
skup parametara u rječniku `CONFIGS` u fajlu `detekcija_cestica.py`:

| parametar | značenje |
|-----------|----------|
| `channel` | kanal na kojem se radi prag: `"V"`, `"R"` ili `"gray"` |
| `blur_size` | veličina Gaussovog blura |
| `threshold_offset` | pomjeranje Otsu praga |
| `crack_kernel`, `crack_threshold` | veličina kernela i osjetljivost black-hat detekcije pukotina |
| `opening_size` | veličina opening kernela (0 = isključeno) |
| `grow_size` | veličina kernela za vraćanje obrisa (0 = isključeno) |
| `min_area` | komponente manje od ovoga se odbacuju |
| `trim_factor`, `trim_core_fraction` | obrezivanje repova (0 = isključeno) |

Za sliku koja nije V1–V6 koristi se `DEFAULT_CONFIG`.

## Napomene i ograničenja

- Slike **V3** i **V5** su najteže: na njima su čestice izbrazdane ogrebotinama od
  poliranja koje liče na pukotine, pa se velike čestice često podijele na trake ili
  spoje sa susjedima. Zato je njihov F1 (oko 0.42 i 0.46) niži nego na ostalim slikama.
- Parametri u `CONFIGS` su podešavani uz pomoć `grade.py` na ovih šest slika, što
  zadatak dozvoljava. Detektor ne čita referentne anotacije, a `area_px` je stvaran
  broj piksela.
- Rezultat je provjeren sa OpenCV 5.0 i 4.10 i oba daju isti `mean_f1`. U CSV fajlovima se
  kod nekoliko kvadratnih okvira (gdje je „duža“ strana nejasna) ugao razlikuje za 90°, što
  ne mijenja okvir ni ocjenu.
