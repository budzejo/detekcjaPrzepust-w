import os
import numpy as np
import rasterio
import geopandas as gpd
from shapely.geometry import Polygon
from ultralytics import YOLO
import math

weights_path = r"C:\Users\bazej\Desktop\InzynierkaAktualne\wyniki_yolo\eksperyment_small_wszystkie_23_kafle-2\weights\best.pt"

dtm_dir = r"C:\Users\bazej\Desktop\InzynierkaAktualne\gotowe_dane_od_promotora16.12\dtm"
slope_dir = (
    r"C:\Users\bazej\Desktop\InzynierkaAktualne\gotowe_dane_od_promotora16.12\slope"
)
intensity_dir = (
    r"C:\Users\bazej\Desktop\InzynierkaAktualne\gotowe_dane_od_promotora16.12\intensity"
)

TARGET_SHEET = None

out_shp_path = r"C:\Users\bazej\Desktop\InzynierkaAktualne\shp_qgis\wykryte_przepusty_yolo_16.12_dataset_conf_thresh0.50.shp"

TILE_SIZE = 1024
OVERLAP = 256
CONF_THRESH = 0.50
NMS_IOU_THRESH = 0.30


def normalize_channel(arr, nodata_val=None):
    """Normalizacja 0-255 jak podczas tworzenia zbioru treningowego."""
    arr = arr.astype(np.float32)
    if nodata_val is not None:
        arr[arr == nodata_val] = np.nan

    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return np.zeros_like(arr, dtype=np.uint8)

    p2, p98 = np.percentile(valid, (2, 98))
    if p98 - p2 < 1e-6:
        return np.zeros_like(arr, dtype=np.uint8)

    arr = np.clip(arr, p2, p98)
    arr = (arr - p2) / (p98 - p2) * 255.0
    return np.nan_to_num(arr, nan=0.0).astype(np.uint8)


def get_angle_deg(poly):
    """Zwraca kąt dłuższej osi obróconego prostokąta w zakresie [0, 180) stopni."""
    coords = list(poly.exterior.coords)
    d1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
    d2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
    if d1 >= d2:
        dx, dy = coords[1][0] - coords[0][0], coords[1][1] - coords[0][1]
    else:
        dx, dy = coords[2][0] - coords[1][0], coords[2][1] - coords[1][1]
    angle = math.degrees(math.atan2(dy, dx)) % 180.0
    return angle


def is_parallel_duplicate(poly1, poly2, buffer_m=2.5, overlap_thresh=0.45):
    """
    Wykrywa duplikaty leżące obok siebie równolegle.
    Buforuje obie ramki i sprawdza stopień pokrycia mniejszej ramki.
    """
    # szybkie odrzucenie bardzo oddalonych obiektów
    if poly1.distance(poly2) > buffer_m:
        return False

    b1 = poly1.buffer(buffer_m)
    b2 = poly2.buffer(buffer_m)
    inter = b1.intersection(b2).area
    min_area = min(b1.area, b2.area)

    return (inter / min_area) > overlap_thresh if min_area > 0 else False


def oriented_nms(detections, buffer_m=2.5, merge_collinear=True):
    if not detections:
        return []

    # usuwanie równoległych duplikatów
    detections = sorted(detections, key=lambda d: d["pewnosc"], reverse=True)
    kept = []

    for det in detections:
        poly_curr = det["geometry"]
        if any(
            is_parallel_duplicate(poly_curr, k["geometry"], buffer_m=buffer_m)
            for k in kept
        ):
            continue
        kept.append(det)

    if not merge_collinear or len(kept) < 2:
        return kept

    # łączenie dwóch fragmentów tego samego przepustu leżących na jednej linii
    merged = []
    used = [False] * len(kept)

    for i in range(len(kept)):
        if used[i]:
            continue
        curr = kept[i]
        poly1 = curr["geometry"]
        ang1 = get_angle_deg(poly1)

        for j in range(i + 1, len(kept)):
            if used[j]:
                continue
            poly2 = kept[j]["geometry"]
            ang2 = get_angle_deg(poly2)

            # różnica kątów osi
            diff_ang = abs(ang1 - ang2)
            diff_ang = min(diff_ang, 180.0 - diff_ang)

            # jeśli końce ramek są bliżej niż 4.5 m i biegną pod tym samym kątem
            if diff_ang < 15.0 and poly1.distance(poly2) < 4.5:
                combined_poly = poly1.union(poly2).minimum_rotated_rectangle
                coords = list(combined_poly.exterior.coords)
                s1 = math.hypot(
                    coords[1][0] - coords[0][0], coords[1][1] - coords[0][1]
                )
                s2 = math.hypot(
                    coords[2][0] - coords[1][0], coords[2][1] - coords[1][1]
                )

                curr = {
                    "arkusz": curr["arkusz"],
                    "pewnosc": max(curr["pewnosc"], kept[j]["pewnosc"]),
                    "dlugosc_m": round(max(s1, s2), 2),
                    "szer_m": round(min(s1, s2), 2),
                    "geometry": combined_poly,
                }
                poly1 = combined_poly
                used[j] = True

        merged.append(curr)

    return merged


print(f"Ładowanie modelu: {weights_path}")
model = YOLO(weights_path)

if TARGET_SHEET:
    sheets = [f"{TARGET_SHEET}.tif"]
else:
    sheets = sorted([f for f in os.listdir(dtm_dir) if f.lower().endswith(".tif")])

all_detections = []
stride = TILE_SIZE - OVERLAP

for filename in sheets:
    base_name = os.path.splitext(filename)[0]
    dtm_path = os.path.join(dtm_dir, filename)
    slope_path = os.path.join(slope_dir, filename)
    int_path = os.path.join(intensity_dir, f"intensity_{filename}")

    if not (
        os.path.exists(dtm_path)
        and os.path.exists(slope_path)
        and os.path.exists(int_path)
    ):
        print(f"[POMINIĘTO] Brak kompletu 3 warstw dla: {filename}")
        continue

    print(f"\nSkanowanie arkusza: {filename}")
    with rasterio.open(dtm_path) as src_dtm, rasterio.open(
        slope_path
    ) as src_slope, rasterio.open(int_path) as src_int:

        transform = src_dtm.transform
        crs = src_dtm.crs if src_dtm.crs else "EPSG:2180"
        height, width = src_dtm.height, src_dtm.width

        dtm_raw = src_dtm.read(1)
        slope_raw = src_slope.read(1)
        int_raw = src_int.read(1)

        dtm_nodata = src_dtm.nodata
        slope_nodata = src_slope.nodata
        int_nodata = src_int.nodata

    sheet_detections = []

    # przesuwne okno po całym arkuszu
    for y0 in range(0, height, stride):
        for x0 in range(0, width, stride):
            win_x0 = min(x0, max(0, width - TILE_SIZE))
            win_y0 = min(y0, max(0, height - TILE_SIZE))
            win_x1 = min(win_x0 + TILE_SIZE, width)
            win_y1 = min(win_y0 + TILE_SIZE, height)

            sub_dtm = dtm_raw[win_y0:win_y1, win_x0:win_x1]
            sub_slope = slope_raw[win_y0:win_y1, win_x0:win_x1]
            sub_int = int_raw[win_y0:win_y1, win_x0:win_x1]

            if dtm_nodata is not None and np.all(sub_dtm == dtm_nodata):
                continue

            ch_r = normalize_channel(sub_dtm, dtm_nodata)
            ch_g = normalize_channel(sub_slope, slope_nodata)
            ch_b = normalize_channel(sub_int, int_nodata)

            # Ultralytics przyjmuje obrazy w kolejności BGR dla tablic NumPy (odpowiednik cv2.imread)
            tile_bgr = np.dstack((ch_b, ch_g, ch_r))

            # własne TTA (Test-Time Augmentation): 4 obroty co 90 stopni
            # k=0 (0°), k=1 (90° w lewo), k=2 (180°), k=3 (270° w lewo)
            for k_rot in range(4):
                tile_rot = np.rot90(tile_bgr, k=k_rot)

                results = model.predict(
                    source=tile_rot, imgsz=TILE_SIZE, conf=CONF_THRESH, verbose=False
                )

                res = results[0]
                if res.obb is None or len(res.obb) == 0:
                    continue

                xyxyxyxy = res.obb.xyxyxyxy.cpu().numpy()
                confs = res.obb.conf.cpu().numpy()

                for pts_px, conf in zip(xyxyxyxy, confs):
                    geo_coords = []
                    for rx, ry in pts_px:
                        # odwrócenie obrotu np.rot90 z powrotem do układu oryginalnego kafelka
                        if k_rot == 0:
                            px_x, px_y = rx, ry
                        elif k_rot == 1:
                            px_x, px_y = TILE_SIZE - ry, rx
                        elif k_rot == 2:
                            px_x, px_y = TILE_SIZE - rx, TILE_SIZE - ry
                        elif k_rot == 3:
                            px_x, px_y = ry, TILE_SIZE - rx

                        global_col = win_x0 + float(px_x)
                        global_row = win_y0 + float(px_y)
                        geo_x, geo_y = transform * (global_col, global_row)
                        geo_coords.append((geo_x, geo_y))

                    poly = Polygon(geo_coords)
                    if not poly.is_valid:
                        poly = poly.buffer(0)

                    side1 = np.hypot(
                        geo_coords[1][0] - geo_coords[0][0],
                        geo_coords[1][1] - geo_coords[0][1],
                    )
                    side2 = np.hypot(
                        geo_coords[2][0] - geo_coords[1][0],
                        geo_coords[2][1] - geo_coords[1][1],
                    )

                    sheet_detections.append(
                        {
                            "arkusz": base_name,
                            "pewnosc": round(float(conf), 3),
                            "dlugosc_m": round(max(side1, side2), 2),
                            "szer_m": round(min(side1, side2), 2),
                            "geometry": poly,
                        }
                    )

    print(f"  Surowe detekcje (przed NMS): {len(sheet_detections)}")
    clean_detections = oriented_nms(
        sheet_detections, buffer_m=3.0, merge_collinear=False
    )
    print(f"  Po redukcji duplikatów (NMS): {len(clean_detections)}")
    all_detections.extend(clean_detections)


if len(all_detections) == 0:
    print("\nNie wykryto żadnych przepustów")
else:
    for idx, det in enumerate(all_detections, start=1):
        det["id"] = idx

    gdf = gpd.GeoDataFrame(all_detections, crs="EPSG:2180")
    gdf = gdf[["id", "arkusz", "pewnosc", "dlugosc_m", "szer_m", "geometry"]]
    gdf.to_file(out_shp_path, encoding="utf-8")

    print(f"\nZapisano {len(gdf)} wykrytych przepustów do pliku:\n{out_shp_path}")
