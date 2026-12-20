# Detekcja przepustów drogowych na danych LiDAR (YOLOv11s-OBB)

Projekt inżynierski realizujący automatyczną detekcję przepustów drogowych na podstawie 3-kanałowych rastrów (0.5 m/px, kafelki 1024×1024 px) utworzonych z pochodnych chmury punktów LiDAR:
1. **DTM (NMT)**
2. **Slope (nachylenie terenu w stopniach, zakres 0–40°)**
3. **Intensity (intensywność odbicia)**

## Opis skryptów

1. **Generowanie kanałów z chmur punktów (.laz):**
   - `generate_dtm.py` – generowanie rastra DTM (0.5 m/px).
   - `generate_slope.py` – generowanie rastra nachylenia terenu (Slope) z chmur punktów (klasy 2 i 9).
   - `generate_intensity.py` – generowanie rastra intensywności.
2. **Przetwarzanie danych zewnętrznych:**
   - `prepare_rasters.py` – przeskalowanie DTM (1×1 m → 0.5×0.5 m, interpolacja dwuliniowa) i wyliczenie warstwy Slope dla danych testowych.
3. **Przygotowanie zbioru i trening:**
   - `prepare_dataset.py` – podział przestrzenny na poziomie całych arkuszy (train/val), cięcie na kafelki 1024×1024 px (overlap 200 px), normalizacja percentylowa (p2–p98) i eksport etykiet OBB.
   - `check_dataset_sample.py` – wizualna weryfikacja wygenerowanych kafelków.
   - `train_yolo_obb.py` – trening modelu YOLOv11s-OBB.
4. **Predykcja i eksport do GIS:**
   - `predict_culverts.py` – inferencja na arkuszach testowych i eksport wykrytych obiektów do warstwy wektorowej `.shp`.
****
