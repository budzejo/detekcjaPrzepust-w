import os
import random
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from shapely.geometry import box
from PIL import Image

dtm_dir = r"C:\Users\bazej\Desktop\Inzynierka\dtm_output4.12"
slope_dir = r"C:\Users\bazej\Desktop\Inzynierka\slope_output"
intensity_dir = r"C:\Users\bazej\Desktop\Inzynierka\yolo\intensity_kafle"
shp_path = r"C:\Users\bazej\Desktop\Inzynierka\manualne_znakowanie_przepustów_wszystkie_z_23_kafli.shp"

dataset_dir = r"C:\Users\bazej\Desktop\Inzynierka\yolo_dataset_wszystkie_23_kafle"
TILE_SIZE = 1024
OVERLAP = 200
STRIDE = TILE_SIZE - OVERLAP
BUFFER_METERS = 1.5  # połowa szerokości ramki
EMPTY_TILE_KEEP_RATIO = 0.15  # 15% pustych kafelków jako tło

for split in ["train", "val"]:
    os.makedirs(os.path.join(dataset_dir, "images", split), exist_ok=True)
    os.makedirs(os.path.join(dataset_dir, "labels", split), exist_ok=True)


def normalize_channel(arr, nodata=None):
    """Normalizuje pojedynczy kanał do uint8 z odcięciem wartości odstających."""
    arr = arr.astype(np.float32)
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[np.isinf(arr)] = np.nan

    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return np.zeros_like(arr, dtype=np.uint8)

    p2, p98 = np.percentile(valid, (2, 98))
    if p98 - p2 == 0:
        return np.zeros_like(arr, dtype=np.uint8)

    arr = np.clip((arr - p2) / (p98 - p2), 0, 1)
    arr = np.nan_to_num(arr, nan=0.0)
    return (arr * 255).astype(np.uint8)


# wczytanie wektorów przepustów i dodanie bufora
gdf = gpd.read_file(shp_path)
if gdf.crs is None:
    gdf.set_crs(epsg=2180, inplace=True)
else:
    gdf = gdf.to_crs(epsg=2180)

gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)].copy()
# minimalne obrócone prostokąty wokół każdego przepustu
gdf["obb_poly"] = gdf.geometry.buffer(BUFFER_METERS, cap_style=2).apply(
    lambda g: g.minimum_rotated_rectangle
)

filenames = [f for f in os.listdir(dtm_dir) if f.lower().endswith((".tif", ".tiff"))]
random.shuffle(filenames)

# podział na poziomie całych arkuszy
split_idx = max(1, int(len(filenames) * 0.8))
train_files = set(filenames[:split_idx])

saved_pos, saved_neg = 0, 0

for filename in filenames:
    split = "train" if filename in train_files else "val"
    base_name = os.path.splitext(filename)[0]

    dtm_path = os.path.join(dtm_dir, filename)
    slope_path = os.path.join(slope_dir, filename)
    intensity_path = os.path.join(intensity_dir, f"intensity_{filename}")

    if not (
        os.path.exists(dtm_path)
        and os.path.exists(slope_path)
        and os.path.exists(intensity_path)
    ):
        print(f"[POMINIĘTO] Brak kompletu warstw dla: {filename}")
        continue

    with rasterio.open(dtm_path) as src_dtm, rasterio.open(
        slope_path
    ) as src_slope, rasterio.open(intensity_path) as src_int:

        H, W = src_dtm.height, src_dtm.width

        ch_dtm = normalize_channel(src_dtm.read(1), src_dtm.nodata)
        ch_slope = normalize_channel(src_slope.read(1), src_slope.nodata)
        ch_int = normalize_channel(src_int.read(1), src_int.nodata)

        full_img = np.stack([ch_dtm, ch_slope, ch_int], axis=-1)

        # przepusty leżące w obrębie tego arkusza
        sheet_box = box(*src_dtm.bounds)
        local_culverts = gdf[gdf["obb_poly"].intersects(sheet_box)]

        for row_off in range(0, H, STRIDE):
            for col_off in range(0, W, STRIDE):
                win_col = min(col_off, max(0, W - TILE_SIZE))
                win_row = min(row_off, max(0, H - TILE_SIZE))
                win_w = min(TILE_SIZE, W)
                win_h = min(TILE_SIZE, H)

                window = Window(win_col, win_row, win_w, win_h)
                win_transform = src_dtm.window_transform(window)
                win_bounds = rasterio.windows.bounds(window, src_dtm.transform)
                tile_box = box(*win_bounds)

                tile_culverts = local_culverts[
                    local_culverts["obb_poly"].intersects(tile_box)
                ]
                yolo_lines = []

                for _, row in tile_culverts.iterrows():
                    poly = row["obb_poly"]
                    # bierzemy tylko obiekty, których min. 50% powierzchni mieści się w kafelku
                    inter_area = poly.intersection(tile_box).area
                    if inter_area / poly.area < 0.5:
                        continue

                    # 4 narożniki OBB
                    coords = list(poly.exterior.coords)[:4]
                    norm_coords = []
                    for geo_x, geo_y in coords:
                        # przeliczenie współrzędnych EPSG:2180 na lokalne piksele kafelka
                        px_row, px_col = rasterio.transform.rowcol(
                            win_transform, geo_x, geo_y
                        )
                        nx = np.clip(px_col / win_w, 0.0, 1.0)
                        ny = np.clip(px_row / win_h, 0.0, 1.0)
                        norm_coords.extend([f"{nx:.6f}", f"{ny:.6f}"])

                    yolo_lines.append("0 " + " ".join(norm_coords))

                # selekcja tła: odrzucamy większość pustych kafelków
                if len(yolo_lines) == 0:
                    if random.random() > EMPTY_TILE_KEEP_RATIO:
                        continue
                    saved_neg += 1
                else:
                    saved_pos += 1

                # kafelek .png oraz plik etykiet .txt
                tile_img = full_img[
                    win_row : win_row + win_h, win_col : win_col + win_w
                ]
                tile_name = f"{base_name}_r{win_row}_c{win_col}"

                Image.fromarray(tile_img).save(
                    os.path.join(dataset_dir, "images", split, f"{tile_name}.png")
                )
                with open(
                    os.path.join(dataset_dir, "labels", split, f"{tile_name}.txt"), "w"
                ) as f:
                    f.write("\n".join(yolo_lines))

print(f"Zapisano {saved_pos} kafelków z przepustami oraz {saved_neg} kafelków tła.")
