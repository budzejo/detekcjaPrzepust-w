from pathlib import Path
import laspy
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.fill import fillnodata
from rasterio.transform import from_origin
from scipy import ndimage as ndi
from scipy.spatial import cKDTree, ConvexHull

NODATA = -9999.0
GROUND_CLASSES = (2, 9)  # grunt+woda


def laz_to_correct_slope(
    laz_path: Path,
    output_tif: Path,
    resolution: float = 0.5,
    k: int = 8,
    max_dist: float = 3.0,
    fill_dist: int = 400,
    edge_erode: int = 2,
):
    print(f"\nPrzetwarzanie: {laz_path.name}")
    las = laspy.read(laz_path)

    ground = np.isin(las.classification, GROUND_CLASSES)
    if not np.any(ground):
        print(f"Ostrzeżenie: brak punktów gruntu w {laz_path.name}. Pomijam.")
        return

    x_all = np.asarray(las.x)
    y_all = np.asarray(las.y)
    x_pts, y_pts = x_all[ground], y_all[ground]
    z_pts = np.asarray(las.z[ground])

    # siatka wyrównana do wielokrotności rozdzielczości
    x0 = np.floor(x_all.min() / resolution) * resolution
    x1 = np.ceil(x_all.max() / resolution) * resolution
    y0 = np.floor(y_all.min() / resolution) * resolution
    y1 = np.ceil(y_all.max() / resolution) * resolution

    grid_x = np.arange(x0 + resolution / 2, x1, resolution)
    grid_y = np.arange(y1 - resolution / 2, y0, -resolution)
    h, w = len(grid_y), len(grid_x)
    transform = from_origin(x0, y1, resolution, resolution)

    sub = np.column_stack((x_all[::50], y_all[::50]))
    hull = ConvexHull(sub)
    ring = sub[hull.vertices].tolist()
    ring.append(ring[0])
    footprint = rasterize(
        [({"type": "Polygon", "coordinates": [ring]}, 1)],
        out_shape=(h, w),
        transform=transform,
        fill=0,
        all_touched=False,
        dtype="uint8",
    ).astype(bool)
    if edge_erode > 0:
        footprint = ndi.binary_erosion(footprint, iterations=edge_erode)

    # k najbliższych punktów, ograniczony promień
    print(f"Punktów: {len(z_pts):,}. Siatka {w}x{h}. Interpolacja IDW")
    tree = cKDTree(np.column_stack((x_pts, y_pts)))
    xx, yy = np.meshgrid(grid_x, grid_y)
    q = np.column_stack((xx.ravel(), yy.ravel()))
    del xx, yy

    dem_flat = np.full(len(q), np.nan, dtype=np.float32)
    z_ext = np.append(z_pts, 0.0)
    chunk = 1_000_000
    for s in range(0, len(q), chunk):
        dist, idx = tree.query(
            q[s : s + chunk], k=k, distance_upper_bound=max_dist, workers=-1
        )
        valid = np.isfinite(dist)
        wgt = np.where(valid, 1.0 / np.maximum(dist, 1e-6) ** 2, 0.0)
        wsum = wgt.sum(axis=1)
        num = (z_ext[idx] * wgt).sum(axis=1)
        good = wsum > 0
        part = np.full(len(dist), np.nan, dtype=np.float32)
        part[good] = num[good] / wsum[good]
        dem_flat[s : s + chunk] = part
    dem = dem_flat.reshape(h, w)
    del dem_flat, q

    holes = np.isnan(dem)
    print(f"Braki do wypełnienia: {int((holes & footprint).sum()):,} komórek")

    # wypełnianie braków danych (fillnodata)
    if holes.any():
        valid_mask = (~holes).astype(np.uint8)
        dem = fillnodata(
            np.where(holes, 0, dem).astype(np.float32),
            mask=valid_mask,
            max_search_distance=fill_dist,
            smoothing_iterations=2,
        )
        # zabezpieczenie: wszystko co zostało puste -> najbliższy sąsiad
        still = np.isnan(dem) | (~np.isfinite(dem))
        if still.any() and (~still).any():
            idx_nn = ndi.distance_transform_edt(
                still, return_distances=False, return_indices=True
            )
            dem = dem[tuple(idx_nn)]

        region = ndi.binary_dilation(holes, iterations=3)
        smooth = ndi.gaussian_filter(dem, sigma=2.0)
        dem = np.where(region, smooth, dem).astype(np.float32)

    print("Obliczanie nachylenia")
    py, px = np.gradient(dem, resolution)
    slope = np.degrees(np.arctan(np.hypot(px, py)))
    slope = np.clip(slope, 0, 40).astype(np.float32)
    slope[~footprint] = NODATA

    with rasterio.open(
        output_tif,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="float32",
        crs="EPSG:2180",
        transform=transform,
        nodata=NODATA,
        compress="deflate",
        tiled=True,
    ) as dst:
        dst.write(slope, 1)

    print(f"Zapisano: {output_tif.name}")


def process_all_laz_in_folder(
    input_folder: str = ".",
    output_folder: str = "slope_output_czyste",
    resolution: float = 0.5,
):
    input_dir = Path(input_folder)
    output_dir = Path(output_folder)
    output_dir.mkdir(parents=True, exist_ok=True)

    laz_files = sorted(list(input_dir.glob("*.laz")) + list(input_dir.glob("*.las")))
    if not laz_files:
        print(f"Nie znaleziono plików .laz / .las w: {input_dir.resolve()}")
        return

    print(f"Znaleziono {len(laz_files)} plików do przetworzenia.")
    for i, laz_file in enumerate(laz_files, start=1):
        output_tif = output_dir / f"{laz_file.stem}.tif"
        if output_tif.exists():
            print(f"[{i}/{len(laz_files)}] {output_tif.name} już istnieje, pomijam.")
            continue
        print(f"[{i}/{len(laz_files)}] Start: {laz_file.name}")
        laz_to_correct_slope(laz_file, output_tif, resolution=resolution)

    print("\nWszystkie pliki zostały przetworzone")


if __name__ == "__main__":
    process_all_laz_in_folder(
        "ChmuryPunktowCzyste", "slope_output_czyste", resolution=0.5
    )
