import os
import laspy
import numpy as np
import rasterio
from scipy.interpolate import griddata
from scipy.stats import binned_statistic_2d

laz_dir = r"C:\Users\bazej\Desktop\Inzynierka\ChmuryPunktowCzyste"
slope_dir = r"C:\Users\bazej\Desktop\Inzynierka\slope_output_czyste"
dtm_out_dir = r"C:\Users\bazej\Desktop\Inzynierka\dtm_output5.12_czyste"

os.makedirs(dtm_out_dir, exist_ok=True)

laz_files = [f for f in os.listdir(laz_dir) if f.lower().endswith((".laz", ".las"))]
print(f"Znaleziono {len(laz_files)} plików chmury punktów.")

for filename in laz_files:
    base_name = os.path.splitext(filename)[0]
    laz_path = os.path.join(laz_dir, filename)
    ref_slope_path = os.path.join(slope_dir, f"{base_name}.tif")
    out_tif_path = os.path.join(dtm_out_dir, f"{base_name}.tif")

    if not os.path.exists(ref_slope_path):
        print(f"[POMINIĘTO] Brak pliku wzorcowego Slope dla: {filename}")
        continue

    print(f"Przetwarzanie: {filename}...")

    # geometria i dokładna maska ważnych pikseli z pliku Slope
    with rasterio.open(ref_slope_path) as ref:
        profile = ref.profile.copy()
        bounds = ref.bounds
        width, height = ref.width, ref.height
        xmin, ymin, xmax, ymax = bounds.left, bounds.bottom, bounds.right, bounds.top
        slope_arr = ref.read(1)
        slope_nodata = ref.nodata

        # maska prawdziwego obszaru arkusza
        valid_sheet_mask = ~np.isnan(slope_arr)
        if slope_nodata is not None:
            valid_sheet_mask &= slope_arr != slope_nodata

    # punkty gruntu (klasa 2) z pliku .laz
    las = laspy.read(laz_path)
    ground_mask = las.classification == 2
    x = np.array(las.x[ground_mask])
    y = np.array(las.y[ground_mask])
    z = np.array(las.z[ground_mask])

    # rasteryzacja na dokładną siatkę ze Slope
    grid_z, y_edges, x_edges, _ = binned_statistic_2d(
        y,
        x,
        z,
        statistic="mean",
        bins=[height, width],
        range=[[ymin, ymax], [xmin, xmax]],
    )
    dtm_raw = np.flipud(grid_z)

    # interpolacja braków wewnątrz arkusza
    holes_inside_sheet = np.isnan(dtm_raw) & valid_sheet_mask

    if np.any(holes_inside_sheet):
        rows, cols = np.indices((height, width))
        known_mask = ~np.isnan(dtm_raw)

        known_pts = np.column_stack((cols[known_mask], rows[known_mask]))
        known_vals = dtm_raw[known_mask]
        hole_pts = np.column_stack((cols[holes_inside_sheet], rows[holes_inside_sheet]))

        # interpolacja liniowa (TIN) wewnątrz arkusza
        dtm_raw[holes_inside_sheet] = griddata(
            known_pts, known_vals, hole_pts, method="linear"
        )

        # domknięcie braków na krawędzi metodą najbliższego sąsiada
        still_holes = np.isnan(dtm_raw) & valid_sheet_mask
        if np.any(still_holes):
            edge_pts = np.column_stack((cols[still_holes], rows[still_holes]))
            dtm_raw[still_holes] = griddata(
                known_pts, known_vals, edge_pts, method="nearest"
            )

    # ustawienie NoData poza obrysem arkusza
    dtm_final = np.where(valid_sheet_mask, dtm_raw, -9999.0).astype(np.float32)

    profile.update(dtype=rasterio.float32, count=1, nodata=-9999.0, compress="lzw")
    with rasterio.open(out_tif_path, "w", **profile) as dst:
        dst.write(dtm_final, 1)

    print(f"  [OK] Zapisano DTM: {out_tif_path}")
