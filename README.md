# churn-predictor

Program do przewidywania prawdopodobieństwa odejścia klienta firmy telekomunikacyjnej.

> Status: zakończony (wersja 1.0.0).

## Wymagania

- Python 3.12 lub nowszy

## Instalacja

```bash
python -m venv .venv
# Windows (cmd):
.venv\Scripts\activate.bat
# Windows (PowerShell):
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements-dev.txt
pip install -e .
```

Do samego uruchamiania programu wystarczy `pip install -r requirements.txt`; plik
`requirements-dev.txt` dodatkowo instaluje narzędzia do testów (`pytest`, `ruff`).

## Dane

Zbiór danych **Telco Customer Churn** (IBM, udostępniony na Kaggle):
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Pobrany plik `WA_Fn-UseC_-Telco-Customer-Churn.csv` należy umieścić w katalogu `data/raw/`.
Plik nie jest przechowywany w repozytorium.

## Uruchomienie

Analiza eksploracyjna danych (wykresy w `reports/figures/`, podsumowanie w
`reports/eda_summary.json`):

```bash
python -m churn eda
```

Opcje: `--data` – ścieżka do pliku CSV, `--output` – katalog raportów.

Porównanie modeli walidacją krzyżową na zbiorze treningowym (zbiór testowy nie jest
używany; wyniki w `reports/cv_comparison.json`):

```bash
python -m churn compare
python -m churn compare --models baseline logistic_regression
```

Opcje: `--data`, `--output` (jak wyżej) oraz `--models` – lista porównywanych modeli
(domyślnie wszystkie). Dostępne modele: `baseline`, `logistic_regression`, `random_forest`,
`gradient_boosting`.

Trening modelu: strojenie hiperparametrów (walidacja krzyżowa), wybór modelu regułą jednego
odchylenia standardowego, dobór progu decyzyjnego i zapis modelu do `models/churn_model.joblib`
(podsumowanie w `reports/training_summary.json`; trwa ok. 1–2 minut):

```bash
python -m churn train
python -m churn train --models logistic_regression gradient_boosting
```

Opcje: `--data`, `--output`, `--model` – ścieżka zapisu modelu, `--models` – strojone modele
(`logistic_regression`, `random_forest`, `gradient_boosting`; domyślnie wszystkie).

Ocena wytrenowanego modelu na zbiorze testowym wraz ze sprawdzeniem kryteriów akceptacji
(wyniki w `reports/evaluation.json`, wykresy w `reports/figures/`):

```bash
python -m churn evaluate
```

Opcje: `--data`, `--output`, `--model` – ścieżka do pliku modelu.

Segmentacja klientów metodą k-średnich (uczenie nienadzorowane) na podstawie stażu i opłaty
miesięcznej; liczba segmentów wybierana współczynnikiem silhouette. Segmentacja zapisywana jest
do `models/segmentation.joblib`, opis segmentów do `reports/segmentation.json`:

```bash
python -m churn segment
```

Opcje: `--data`, `--output`, `--segmentation` – ścieżka zapisu segmentacji.

Ocena nowych klientów: plik CSV w formacie zbioru danych – te same 21 kolumn, kolumna `Churn`
nie jest wymagana (może to być np. sam zbiór danych lub jego fragment).
Wynik – plik CSV posortowany od najwyższego prawdopodobieństwa odejścia, z kolumnami
`customerID`, `churn_probability`, `risk` (`high` – prawdopodobieństwo co najmniej równe progowi
decyzyjnemu modelu, `low` – poniżej) oraz, jeśli istnieje zapisana segmentacja, `segment`
i `segment_name`:

```bash
python -m churn predict --input nowi_klienci.csv
python -m churn predict --input nowi_klienci.csv --output wyniki.csv
```

Opcje: `--input` – plik z klientami (wymagany), `--output` – plik wyników (domyślnie
`reports/predictions.csv`), `--model`, `--segmentation` – pliki modelu i segmentacji.

Kolejność pierwszego uruchomienia: `eda` → `train` → `evaluate` → `segment` → `predict`.
Opis wszystkich poleceń i opcji: `python -m churn --help` oraz `python -m churn <polecenie> --help`.

## Testy

```bash
pytest
ruff check .
```

## Struktura projektu

```
churn-predictor/
├── data/raw/            # surowe dane (tylko do odczytu, poza repozytorium)
├── docs/                # specyfikacja i dokumentacja
├── models/              # wytrenowany model i segmentacja (generowane)
├── reports/             # raporty JSON i wykresy w figures/ (generowane)
├── src/churn/           # kod źródłowy
│   ├── cli.py           # interfejs wiersza poleceń (python -m churn)
│   ├── workflows.py     # przebieg treningu, oceny modelu i segmentacji
│   ├── prediction.py    # ocena nowych klientów
│   ├── config.py        # konfiguracja: ścieżki, kolumny, ustawienia
│   ├── exceptions.py    # hierarchia wyjątków
│   ├── io/              # strumienie: pliki CSV i JSON
│   ├── data/            # walidacja schematu, czyszczenie, podział na zbiory
│   ├── features/        # przetwarzanie cech
│   ├── models/          # klasyfikatory: wspólny interfejs, zapis i odczyt modeli
│   ├── evaluation/      # walidacja krzyżowa, strojenie, próg, metryki, interpretacja
│   ├── segmentation/    # segmentacja klientów (uczenie nienadzorowane)
│   └── visualization/   # wykresy analizy eksploracyjnej, oceny modelu i segmentacji
└── tests/               # testy jednostkowe (pytest)
```
