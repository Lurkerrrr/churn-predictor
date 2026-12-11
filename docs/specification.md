# Specyfikacja projektu

**Projekt:** churn-predictor — program do przewidywania prawdopodobieństwa odejścia klienta
firmy telekomunikacyjnej

---

## 1. Cel projektu

Celem projektu jest zbudowanie programu, który na podstawie danych demograficznych klienta,
wykupionych usług, rodzaju umowy i opłat przewiduje **prawdopodobieństwo rezygnacji klienta
z usług** firmy telekomunikacyjnej (ang. *churn*).

Wynik programu ma znaczenie praktyczne: wskazuje klientów, do których firma powinna w pierwszej
kolejności skierować działania utrzymaniowe (np. ofertę retencyjną), zanim zrezygnują z usług.

Cele szczegółowe:

1. Zbudowanie i porównanie kilku modeli klasyfikacyjnych (uczenie nadzorowane) oraz wybór
   najlepszego na podstawie metryk adekwatnych do niezbalansowanego zbioru danych.
2. Wskazanie czynników najsilniej wpływających na odejście klienta.
3. Podział klientów na segmenty (uczenie nienadzorowane) i porównanie odsetka odejść
   w poszczególnych segmentach.
4. Udostępnienie wytrenowanego modelu w postaci programu konsolowego, który ocenia nowych klientów.

## 2. Zakres

### 2.1. W zakresie projektu

- wczytanie i walidacja zbioru danych z pliku CSV,
- eksploracyjna analiza danych z wizualizacją,
- przygotowanie danych (czyszczenie, kodowanie, skalowanie) w sposób wykluczający wyciek danych,
- trening, strojenie i ewaluacja modeli klasyfikacyjnych,
- segmentacja klientów metodą K-średnich,
- zapis i odczyt wytrenowanego modelu,
- interfejs wiersza poleceń (CLI),
- testy jednostkowe,
- dokumentacja projektowa i instrukcja obsługi.

### 2.2. Poza zakresem

- graficzny interfejs użytkownika i aplikacja webowa,
- REST API i wdrożenie na serwerze,
- przetwarzanie danych w czasie rzeczywistym,
- sieci neuronowe głębokie,
- własne (od podstaw) implementacje algorytmów uczenia maszynowego — wykorzystywana jest
  biblioteka scikit-learn, opakowana we własne klasy.

## 3. Dane

| Cecha | Wartość |
|---|---|
| Nazwa | Telco Customer Churn |
| Źródło | https://www.kaggle.com/datasets/blastchar/telco-customer-churn |
| Pierwotne źródło | IBM — przykładowe zbiory danych |
| Plik | `WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| Rozmiar | 7043 rekordy, 21 kolumn |
| Zmienna celu | `Churn` (Yes / No), ok. 26,5% klientów odeszło |

Znane problemy jakości danych:

- kolumna `TotalCharges` zapisana jako tekst, 11 pustych wartości (klienci z `tenure = 0`),
- zmienna celu niezbalansowana (ok. 3 : 1), co wyklucza dokładność (*accuracy*) jako jedyną miarę,
- kolumna `customerID` jest identyfikatorem i nie niesie informacji predykcyjnej.

## 4. Użytkownicy

| Użytkownik | Potrzeba |
|---|---|
| Analityk danych | trening, porównanie i ocena modeli, analiza czynników odejścia |
| Dział obsługi / marketingu | lista klientów z prawdopodobieństwem odejścia do działań retencyjnych |

## 5. Wymagania funkcjonalne

Priorytety według metody MoSCoW: **M** – *Must* (konieczne), **S** – *Should* (powinno być),
**C** – *Could* (może być), **W** – *Won't* (nie w tym projekcie).

| ID | Wymaganie | Priorytet |
|---|---|---|
| FR-01 | Program wczytuje zbiór danych z pliku CSV o wskazanej ścieżce. Brak pliku lub błąd odczytu kończy się czytelnym komunikatem. | M |
| FR-02 | Program sprawdza schemat danych: obecność wymaganych kolumn, typy oraz dopuszczalne wartości zmiennej celu. Niezgodność zgłaszana jest własnym wyjątkiem. | M |
| FR-03 | Program czyści dane: konwersja `TotalCharges` na liczbę, obsługa pustych wartości (decyzja uzasadniona w dokumentacji), usunięcie `customerID`. | M |
| FR-04 | Program generuje wykresy analizy eksploracyjnej i zapisuje je w `reports/figures/`. | M |
| FR-05 | Program dzieli dane na zbiór treningowy i testowy (80/20) z zachowaniem proporcji klas (podział warstwowy) i stałym ziarnem losowości. | M |
| FR-06 | Przetwarzanie cech (kodowanie zmiennych kategorialnych, skalowanie) odbywa się w potoku (`Pipeline`) dopasowywanym wyłącznie na zbiorze treningowym. | M |
| FR-07 | Program trenuje model bazowy (`DummyClassifier`) jako punkt odniesienia. | M |
| FR-08 | Program trenuje co najmniej trzy klasyfikatory: regresję logistyczną, las losowy i gradient boosting, udostępnione przez wspólny interfejs własnych klas. | M |
| FR-09 | Program stroi hiperparametry modeli (`GridSearchCV`, 5-krotna warstwowa walidacja krzyżowa) wyłącznie na zbiorze treningowym. | M |
| FR-10 | Program ocenia modele na zbiorze testowym: macierz pomyłek, accuracy, precision, recall, F1, ROC-AUC, PR-AUC, krzywe ROC i PR, tabela porównawcza z modelem bazowym. Wyniki zapisywane są do pliku JSON. | M |
| FR-11 | Program zapisuje najlepszy model do pliku i odczytuje go do predykcji. | M |
| FR-12 | Program ocenia nowych klientów z pliku CSV i zapisuje wynik (prawdopodobieństwo odejścia, klasa ryzyka) do pliku CSV. | M |
| FR-13 | Program udostępnia interfejs wiersza poleceń z poleceniami `eda`, `compare`, `train`, `evaluate`, `segment`, `predict`. | M |
| FR-14 | Program dobiera próg decyzyjny klasyfikacji na podstawie walidacji krzyżowej na zbiorze treningowym. | S |
| FR-15 | Program wskazuje czynniki wpływające na odejście (współczynniki regresji logistycznej, *permutation importance*). | S |
| FR-16 | Program dzieli klientów na segmenty metodą K-średnich (dobór liczby skupień współczynnikiem *silhouette*), wizualizuje je na wykresie stażu i opłaty miesięcznej i podaje odsetek odejść w każdym segmencie. | S |
| FR-17 | Wynik polecenia `predict` zawiera dodatkowo segment klienta. | C |
| FR-18 | Graficzny interfejs użytkownika lub aplikacja webowa. | W |

## 6. Wymagania niefunkcjonalne

| ID | Wymaganie |
|---|---|
| NFR-01 | **Środowisko:** Python 3.12 lub nowszy; wersje bibliotek zapisane w `requirements.txt`. |
| NFR-02 | **Powtarzalność:** stałe ziarno losowości; ponowne uruchomienie daje te same wyniki. |
| NFR-03 | **Brak wycieku danych:** przekształcenia uczone tylko na zbiorze treningowym; zbiór testowy używany jednokrotnie, do oceny końcowej. |
| NFR-04 | **Wydajność:** pełny trening ze strojeniem trwa poniżej 5 minut na typowym laptopie; predykcja dla 1000 klientów poniżej 5 sekund. |
| NFR-05 | **Obsługa błędów:** własna hierarchia wyjątków; przewidywalne błędy (brak pliku, zły format, brak modelu) kończą się komunikatem i kodem wyjścia ≠ 0, bez surowego śladu stosu. |
| NFR-06 | **Jakość kodu:** podział na moduły według odpowiedzialności, adnotacje typów, docstringi, brak błędów `ruff check`. |
| NFR-07 | **Testy:** testy jednostkowe `pytest` przechodzą w całości; pokrycie kodu co najmniej 80% (bez modułu wizualizacji). |
| NFR-08 | **Przenośność:** działanie w systemach Windows i Linux; ścieżki obsługiwane przez `pathlib`. |
| NFR-09 | **Dokumentacja:** instrukcja instalacji i uruchomienia w `README.md`; dokumentacja projektowa w języku polskim (Word). |

## 7. Kryteria akceptacji

Projekt uznaje się za zrealizowany, jeżeli:

1. Wszystkie wymagania o priorytecie **M** są zrealizowane.
2. Najlepszy model osiąga na zbiorze testowym **ROC-AUC ≥ 0,80** (w literaturze dla tego zbioru
   raportowane są wartości ok. 0,82–0,85).
3. Najlepszy model osiąga **recall ≥ 0,70** dla klasy „odejście" przy wybranym progu decyzyjnym.
4. Najlepszy model przewyższa model bazowy pod względem F1 i ROC-AUC.
5. Wszystkie testy przechodzą, a `ruff check` nie zgłasza błędów.
6. Program instaluje się i uruchamia na czystym środowisku według `README.md`.

## 8. Ryzyka

| Ryzyko | Wpływ | Działanie zapobiegawcze |
|---|---|---|
| Wyciek danych zawyżający wyniki | błędne wnioski | `Pipeline`, podział przed przetwarzaniem, test braku wycieku |
| Przeuczenie modeli | słaba generalizacja | walidacja krzyżowa, porównanie wyników treningowych i testowych |
| Niezbalansowanie klas | model ignoruje klasę mniejszościową | dobór progu decyzyjnego zamiast korekt niezbalansowania (ważenie klas i resampling pogarszają kalibrację prawdopodobieństw), metryki inne niż accuracy |
| Zmiany w bibliotekach | niedziałający kod | wersje zapisane w `requirements.txt` |

## 9. Harmonogram

Szacunek: ok. 80 godzin. Kolumna „Wykonanie" uzupełniana na bieżąco (porównanie plan / realizacja
w dokumentacji końcowej).

| Nr | Zadanie | Tydzień | Termin | Plan [h] | Wykonanie |
|---|---|---|---|---|---|
| 1 | Specyfikacja i harmonogram | 1 | 01.11 | 4 | 25.10 |
| 2 | Repozytorium i środowisko | 1 | 01.11 | 2 | 25.10 |
| 3 | Analiza eksploracyjna i wykresy | 2 | 08.11 | 8 | 25.10 |
| 4 | Walidacja schematu, czyszczenie danych, wyjątki, strumienie | 2 | 08.11 | 8 | 25.10 |
| 5 | Potok przetwarzania cech | 3 | 15.11 | 4 | 31.10 |
| 6 | Model bazowy i trzy klasyfikatory (wspólny interfejs) | 3 | 15.11 | 8 | 31.10 |
| 7 | Strojenie, próg decyzyjny, ewaluacja, interpretacja | 4 | 22.11 | 8 | 16.11 |
| 8 | Segmentacja klientów | 5 | 29.11 | 5 | 16.11 |
| 9 | Interfejs CLI, zapis modelu, predykcja | 5 | 29.11 | 5 | 16.11 |
| 10 | Testy i refaktoryzacja | 6 | 06.12 | 8 | 23.11 |
| 11 | README i instrukcja obsługi | 6 | 06.12 | 2 | 23.11 |
| 12 | Dokumentacja projektowa (Word) | 7 | 13.12 | 14 | 23.11 |
| 13 | Rezerwa, przegląd, przygotowanie archiwum, oddanie | 8 | 18.12 | 4 | 11.12 |
| | **Razem** | | | **80** | |

Kamienie milowe: dane gotowe do modelowania (08.11), model wybrany i oceniony (22.11),
program kompletny (06.12), dokumentacja gotowa (13.12), oddanie (do 18.12).

## 10. Słownik

| Pojęcie | Znaczenie |
|---|---|
| Churn | rezygnacja klienta z usług firmy |
| Model bazowy | najprostszy model (np. zawsze „brak odejścia"), punkt odniesienia dla pozostałych |
| ROC-AUC | pole pod krzywą ROC; 0,5 – model losowy, 1,0 – model idealny |
| PR-AUC | pole pod krzywą precision–recall; czulsze na jakość wykrywania klasy mniejszościowej |
| Wyciek danych | użycie przy budowie modelu informacji niedostępnych w momencie predykcji |
| MoSCoW | metoda priorytetyzacji wymagań: Must, Should, Could, Won't |
