# churn-predictor

Program do przewidywania prawdopodobieństwa odejścia klienta firmy telekomunikacyjnej.

> Status: w trakcie realizacji.

## Wymagania

- Python 3.12 lub nowszy

## Instalacja

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements-dev.txt
pip install -e .
```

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

Dostępne modele: `baseline`, `logistic_regression`, `random_forest`, `gradient_boosting`.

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
├── models/              # zapisane modele (generowane)
├── reports/figures/     # wykresy (generowane)
├── src/churn/           # kod źródłowy
│   ├── io/              # strumienie: CSV, JSON, pliki binarne modeli
│   ├── data/            # walidacja schematu i czyszczenie danych
│   ├── features/        # przetwarzanie cech
│   ├── models/          # klasyfikatory
│   ├── evaluation/      # ewaluacja i strojenie modeli
│   ├── segmentation/    # segmentacja klientów (uczenie nienadzorowane)
│   └── visualization/   # wykresy
└── tests/               # testy jednostkowe (pytest)
```
