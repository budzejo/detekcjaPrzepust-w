# Detekcja przepustów drogowych na danych LiDAR (YOLOv11s-OBB)

Projekt inżynierski realizujący automatyczną detekcję przepustów drogowych na podstawie 3-kanałowych rastrów (0.5 m/px, kafelki 1024×1024 px) utworzonych z pochodnych chmury punktów LiDAR:
1. **DTM (NMT)**
2. **Slope (nachylenie terenu w stopniach, zakres 0–40°)**
3. **Intensity (intensywność odbicia)**

## Opis skryptów

1. **Generowanie kanałów z chmur punktów (.laz):**
   - `generuj_dtm4.12.py` – generowanie rastra DTM (0.5 m/px).
   - `generate_slope_folder.py` – generowanie rastra nachylenia terenu (Slope) z chmur punktów (klasy 2 i 9).
   - `generate_intensity.py` – generowanie rastra intensywności.
2. **Przetwarzanie danych zewnętrznych:**
   - `generate_slope_1x1_to_0.5x0.5_from_dtm.py` – przeskalowanie DTM (1×1 m → 0.5×0.5 m, interpolacja dwuliniowa) i wyliczenie warstwy Slope dla danych testowych.
3. **Przygotowanie zbioru i trening:**
   - `przygotuj_dataset4.12.py` – podział przestrzenny na poziomie całych arkuszy (train/val), cięcie na kafelki 1024×1024 px (overlap 200 px), normalizacja percentylowa (p2–p98) i eksport etykiet OBB.
   - `sprawdz_kafelek4.12.py` – wizualna weryfikacja wygenerowanych kafelków.
   - `yolo_trening4.12sDobre.py` – trening modelu YOLOv11s-OBB.
4. **Predykcja i eksport do GIS:**
   - `wytrenowany_model_do_qgisa4.12_4obr...py` – inferencja na arkuszach testowych i eksport wykrytych obiektów do warstwy wektorowej `.shp`.
****
