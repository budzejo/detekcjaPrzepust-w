import os
import glob
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

dtm_in_dir = r"C:\Users\bazej\Desktop\InzynierkaAktualne\dtm_output16.12_od_promotora"
int_in_dir = (
    r"C:\Users\bazej\Desktop\InzynierkaAktualne\intensity_output16.12_od_promotora"
)

base_out_dir = (
    r"C:\Users\bazej\Desktop\InzynierkaAktualne\gotowe_dane_od_promotora16.12"
)
out_dtm_dir = os.path.join(base_out_dir, "dtm")
out_slope_dir = os.path.join(base_out_dir, "slope")
out_int_dir = os.path.join(base_out_dir, "intensity")

os.makedirs(out_dtm_dir, exist_ok=True)
os.makedirs(out_slope_dir, exist_ok=True)
os.makedirs(out_int_dir, exist_ok=True)

dtm_files = sorted(glob.glob(os.path.join(dtm_in_dir, "*.tif*")))

if not dtm_files:
    print(f"[BŁĄD] Nie znaleziono żadnych plików .tif w: {dtm_in_dir}")

for dtm_path in dtm_files:
    dtm_filename = os.path.basename(dtm_path)
    # wyciągnięcie czystego godła arkusza
    stem = os.path.splitext(dtm_filename)[0]
    base_name = stem[:-4] if stem.endswith("_dtm") else stem

    candidates = [
        os.path.join(int_in_dir, f"{base_name}_intensity.tif"),
        os.path.join(int_in_dir, f"{base_name}_intensity.tiff"),
        os.path.join(int_in_dir, f"{base_name}.tif"),
        os.path.join(int_in_dir, f"{base_name}.tiff"),
    ]
    int_path = next((p for p in candidates if os.path.exists(p)), None)

    if int_path is None:
        print(f"Brak pliku intensity dla arkusza: {base_name}")
        continue

    with rasterio.open(int_path) as src_int, rasterio.open(dtm_path) as src_dtm:
        # docelowa siatka 0.5 m/px pobierana bezpośrednio z rastra Intensity
        dst_profile = src_int.profile.copy()
        dst_profile.update(dtype=rasterio.float32, count=1, nodata=-9999.0)

        dtm_05 = np.full((src_int.height, src_int.width), -9999.0, dtype=np.float32)

        # przeskalowanie DTM (1.0 m -> 0.5 m) z interpolacją dwuliniową
        reproject(
            source=rasterio.band(src_dtm, 1),
            destination=dtm_05,
            src_transform=src_dtm.transform,
            src_crs=src_dtm.crs,
            dst_transform=src_int.transform,
            dst_crs=src_int.crs,
            resampling=Resampling.bilinear,
            src_nodata=src_dtm.nodata,
            dst_nodata=-9999.0,
        )

        # zapis dopasowanego DTM 0.5 m
        out_dtm_path = os.path.join(out_dtm_dir, f"{base_name}.tif")
        with rasterio.open(out_dtm_path, "w", **dst_profile) as dst:
            dst.write(dtm_05, 1)

        # wyliczenie Slope w stopniach z dopasowanego DTM 0.5 m
        dtm_clean = np.where(dtm_05 == -9999.0, np.nan, dtm_05)
        px_size_x = abs(src_int.transform.a)
        px_size_y = abs(src_int.transform.e)

        dy, dx = np.gradient(dtm_clean, px_size_y, px_size_x)
        slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
        slope_deg = np.degrees(slope_rad).astype(np.float32)
        slope_deg = np.nan_to_num(slope_deg, nan=-9999.0)

        out_slope_path = os.path.join(out_slope_dir, f"{base_name}.tif")
        with rasterio.open(out_slope_path, "w", **dst_profile) as dst:
            dst.write(slope_deg, 1)

        # zapis Intensity
        int_data = src_int.read(1)
        out_int_path = os.path.join(out_int_dir, f"intensity_{base_name}.tif")
        with rasterio.open(out_int_path, "w", **src_int.profile) as dst:
            dst.write(int_data, 1)

    print(f"[OK] {base_name} -> wymiary: {src_int.width}x{src_int.height} px")

print("\nGotowe! Dane zapisano w:", base_out_dir)
