# Projekt 1.9 „Clustering using k-means algorithm”

Program dzieli zbiór punktów na `k` klastrów algorytmem k-średnich. Obliczenia można wykonać na CPU albo na GPU, przy czym na GPU zaimplementowane są dwie różne metody liczenia nowych centroidów, tak aby dało się je ze sobą porównać.

Zakres danych, dla których program jest przewidziany:

- liczba punktów `N` – do 50 milionów,
- liczba wymiarów `d` – od 1 do 20,
- liczba klastrów `k` – od 2 do 20.

## Uruchomienie

Program kompilujemy poleceniem `make`, a uruchamiamy następująco:

```
./KMeans data_format computation_method input_file output_file
```

gdzie:

- `data_format` – format pliku wejściowego: `txt` albo `bin`,
- `computation_method` – metoda obliczeń: `cpu`, `gpu1` albo `gpu2`,
- `input_file` – ścieżka do pliku z danymi,
- `output_file` – ścieżka do pliku, do którego zostaną zapisane wyniki.

Wszystkie parametry są obowiązkowe, a wielkość liter ma znaczenie (`GPU1` nie zadziała). Przy niepoprawnym wywołaniu program wypisuje poprawną składnię i kończy działanie.


### Pliki wejściowe

Format tekstowy jest wygodny do testów na małych danych. Pierwsza linia zawiera liczby `N d k`, a każda z kolejnych `N` linii zawiera `d` współrzędnych jednego punktu.

Format binarny zawiera te same dane, ale wczytuje się znacznie szybciej. Najpierw są trzy liczby typu `int` (`N`, `d`, `k`), a po nich współrzędne kolejnych punktów jako liczby typu `double`.

### Wyniki

Plik wynikowy zawiera najpierw `k` linii ze współrzędnymi centroidów, a następnie `N` linii z numerem klastra, do którego trafił każdy punkt.

W trakcie działania program wypisuje na standardowe wyjście:

- parametry danych (`N`, `d`, `k`, format) i wybraną metodę,
- kolejne fazy działania (wczytywanie, kopiowanie na GPU, obliczenia, kopiowanie z GPU, zapis) wraz z czasem trwania każdej z nich,
- numer każdej iteracji i liczbę punktów, które w niej zmieniły klaster.

## Algorytm

Początkowe centroidy to pierwsze `k` punktów z pliku. Każda iteracja składa się z dwóch kroków:

1. **Przypisanie** – każdy punkt trafia do klastra, którego centroid jest najbliżej.
2. **Aktualizacja** – każdy centroid jest przesuwany na średnią punktów, które do niego należą.

Algorytm kończy się, gdy w danej iteracji żaden punkt nie zmieni klastra, albo po 100 iteracjach. Jeśli któryś klaster zostanie pusty, jego centroid pozostaje bez zmian.

Pierwszy krok jest niezależny dla każdego punktu, więc zrównoleglenie go jest proste. Trudniejszy jest drugi krok: miliony punktów trzeba zsumować do `k` centroidów, każdy po `d` współrzędnych, a sąsiednie punkty zwykle należą do różnych klastrów. Właśnie tym różnią się metody `gpu1` i `gpu2`.

## Przechowywanie danych

W pliku punkty są zapisane jeden po drugim, czyli najpierw wszystkie współrzędne pierwszego punktu, potem drugiego itd. Po wczytaniu przechowuję je w układzie **struktury tablic (SoA)**: najpierw pierwsza współrzędna wszystkich punktów, potem druga i tak dalej.

W danym kroku sąsiednie wątki obsługują sąsiednie punkty. Przy układzie SoA sąsiednie wątki czytają sąsiednie komórki pamięci, więc odczyty z pamięci globalnej są łączone w jedną transakcję. Przy układzie z pliku (AoS) każdy wątek czytałby z innego miejsca i przepustowość pamięci byłaby marnowana.

Wszystkie obliczenia wykonuję w podwójnej precyzji (`double`), tak jak zapisane są dane wejściowe.

## Pamięć GPU

- Punkty (SoA) – pamięć globalna, maksymalnie 8 GB.
- Numery klastrów punktów – pamięć globalna, maksymalnie 200 MB.
- Centroidy – pamięć stała, maksymalnie 3200 B.
- Sumy i liczniki klastrów – pamięć globalna, w `gpu1` dodatkowo kopia każdego bloku w pamięci współdzielonej.
- `gpu2` – klucze i indeksy do sortowania, maksymalnie 400 MB.

## Przesyłanie danych

- Host → device: punkty i początkowe centroidy, raz przed pętlą.
- W każdej iteracji device → host tylko liczba punktów, które zmieniły klaster.
- Nowe centroidy kopiowane są do pamięci stałej wewnątrz karty (device → device).
- Device → host po zakończeniu: centroidy i numery klastrów.

## Wersja CPU

Zwykła, jednowątkowa implementacja obu kroków algorytmu. Służy jako punkt odniesienia przy porównywaniu czasów oraz do sprawdzania poprawności wyników z GPU.

## Podział na bloki i wątki

Bloki mają po 256 wątków. Każdy wątek obsługuje wiele punktów pętlą grid-stride. Liczba bloków na multiprocesor jest wyznaczana funkcją `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.

## Wersje GPU

Krok przypisania jest w obu wersjach taki sam. Każdy wątek liczy odległość swojego punktu do wszystkich centroidów i wybiera najbliższy. Centroidy trzymam w pamięci stałej (`__constant__`), ponieważ w danej chwili wszystkie wątki czytają tę samą wartość. Przy okazji zliczana jest liczba punktów, które zmieniły klaster. Zmiany zliczane są w obrębie bloku, a do licznika globalnego trafia jeden `atomicAdd` na blok.

### gpu1 – sumy w pamięci współdzielonej

Każdy blok wątków ma w pamięci współdzielonej własną tablicę sum współrzędnych i liczników punktów dla każdego klastra. Wątek dodaje swój punkt do sum odpowiedniego klastra za pomocą `atomicAdd`. Gdy cały blok skończy, jego sumy częściowe są dodawane (również atomowo) do sum globalnych. Na końcu osobny kernel dzieli sumy przez liczniki, dzięki czemu otrzymujemy nowe centroidy.

Średniej nie można liczyć osobno w każdym bloku i potem uśredniać, bo bloki mają różną liczbę punktów z danego klastra. Dlatego między blokami przekazywane są sumy i liczniki, a dzielenie odbywa się raz, na samym końcu.

Metoda przechodzi przez dane tylko raz. Jej słabym punktem jest to, że przy małej liczbie klastrów wiele wątków jednocześnie dodaje do tych samych komórek i operacje atomowe zaczynają się kolejkować.

Przypisanie i sumowanie wykonuje jeden kernel. Jedna iteracja wygląda tak:

1. Zerowanie sum i liczników.
2. Kernel przypisania i sumowania.
3. Kernel dzielenia sum przez liczniki.
4. Skopiowanie licznika zmian na hosta.

### gpu2 – sortowanie i redukcja (Thrust)

Ta wersja korzysta z biblioteki Thrust. Numery klastrów sortowane są funkcją `sort_by_key` razem z indeksami punktów. Po sortowaniu punkty z tego samego klastra leżą obok siebie, choć same współrzędne nie są przenoszone w pamięci, przestawiana jest tylko tablica indeksów.

Następnie funkcja `reduce_by_key` sumuje spójne fragmenty o tym samym kluczu: raz, żeby policzyć punkty w każdym klastrze, i raz dla każdego wymiaru, żeby policzyć sumy współrzędnych. Na koniec, tak jak w `gpu1`, sumy są dzielone przez liczniki.

Jedna iteracja wygląda tak:

1. Kernel przypisania.
2. Skopiowanie numerów klastrów do tablicy kluczy i wypełnienie tablicy indeksów funkcją `sequence`.
3. `sort_by_key` na kluczach i indeksach.
4. `reduce_by_key` dla liczników i dla każdego wymiaru, przy czym współrzędne czytane są przez posortowane indeksy, bez kopiowania.
5. Kernel, który wpisuje wyniki według zwróconych kluczy i dzieli sumy przez liczniki.

Nie ma tu operacji atomowych ani konfliktów przy zapisie. W każdej iteracji trzeba jednak posortować wszystkie punkty i wykonać `d + 1` redukcji, dlatego spodziewane jest, że ta wersja będzie wolniejsza od `gpu1`.

## Środowisko

Kompilacja:

- `nvcc` i `Makefile`

Biblioteki:

- Thrust zaimplementowany w CUDA Toolkit

## Uwagi

- W `gpu1` kolejność dodawania atomowego nie jest ustalona, więc sumy mogą różnić się na ostatnich bitach między uruchomieniami. W rzadkich przypadkach punkt leżący niemal dokładnie między dwoma centroidami może przez to trafić do innego klastra niż w wersji CPU.
- Operacja `atomicAdd` na typie `double` jest dostępna sprzętowo dopiero od architektury sm_60, dlatego program jest przeznaczony na T4, a nie na starsze karty z `gpunode1` i `gpunode2`.
