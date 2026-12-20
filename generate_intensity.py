import os
import laspy
import numpy as np
import rasterio
from rasterio.transform import rowcol

laz_dir = r"C:\Users\bazej\Desktop\Inzynierka\ChmuryPunktowCzyste"
slope_dir = r"C:\Users\bazej\Desktop\Inzynierka\slope_output_czyste"
output_dir = r"C:\Users\bazej\Desktop\Inzynierka\yolo\intensity_kafle_czyste"

os.makedirs(output_dir, exist_ok=True)

for filename in os.listdir(slope_dir):
    if filename.lower().endswith((".tif", ".tiff")):
        slope_path = os.path.join(slope_dir, filename)
        base_name = os.path.splitext(filename)[0]
        laz_filename = f"{base_name}.laz"
        laz_path = os.path.join(laz_dir, laz_filename)

        if not os.path.exists(laz_path):
            print(f"[POMINIĘTO] Nie znaleziono pasującego pliku .laz dla: {filename}")
            continue

        # odczyt wzorca geometrii z pliku Slope
        with rasterio.open(slope_path) as src_slope:
            transform = src_slope.transform
            width = src_slope.width
            height = src_slope.height
            crs = src_slope.crs
            profile = src_slope.profile.copy()

        # odczyt punktów X, Y oraz Intensywności z pliku .laz
        las = laspy.read(laz_path)
        x = las.x
        y = las.y
        intensity = las.intensity

        # przeliczenie współrzędnych geograficznych na indeksy pikseli
        rows, cols = rowcol(transform, x, y)

        # filtrowanie punktów mieszczących się w granicach kafla
        valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        r = rows[valid]
        c = cols[valid]
        integ = intensity[valid]

        # agregacja intensywności (średnia dla wielu punktów w pikselu)
        sum_intensity = np.zeros((height, width), dtype=np.float64)
        count_intensity = np.zeros((height, width), dtype=np.int32)

        np.add.at(sum_intensity, (r, c), integ)
        np.add.at(count_intensity, (r, c), 1)

        intensity_raster = np.zeros((height, width), dtype=np.float32)
        mask = count_intensity > 0
        intensity_raster[mask] = sum_intensity[mask] / count_intensity[mask]

        # aktualizacja profilu zapisu (1 kanał, float32)
        profile.update(
            {
                "count": 1,
                "dtype": "float32",
                "nodata": 0,
            }
        )

        out_path = os.path.join(output_dir, f"intensity_{filename}")
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(intensity_raster, 1)

        print(f"Wygenerowano mapę intensywności dla: {filename}")

print(
    "\nPrzetwarzanie zakończone, wszystkie kafle intensywności są gotowe w"
    " folderze docelowym."
)
