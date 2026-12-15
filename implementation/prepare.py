from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import json
import math
import os
import random
import shutil
import sys
import urllib.request
import zlib

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from terrain import (CARDS, CATEGORIES, CEILING, CHIP, DATA, FLOOR, MANIFEST, SPACING, classify, decode, describe,
                     digest, encode, measure, problems, read_manifest, read_png)

VERSION = "prepare-v4"            # Bump to invalidate cached scans.
SOURCES = DATA / "sources"
SAMPLES = DATA / "samples"
CACHE = DATA / "cache"
REVIEW = DATA / "review"
CORRECTIONS = DATA / "corrections.txt"
DEM_URL = "https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com"
COVER_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map"
SPLITS = {"train": 1600, "validation": 200, "test": 200}

# Study centres in (latitude, longitude) order.
AREAS = {
    "train": [(36, -117), (-14, -75), (27, 3), (31, -6), (-24, 15), (21, 15), (29, 85), (42, 88),
              (27, 56), (31, 35), (-25, 132), (36, 58), (46, 100), (19, -12), (39, -110), (13, 43),
              (63, -151), (66, -37), (70, -23)],
    "validation": [(25, 33), (-27, -69), (42, 66)],
    "test": [(35, 78), (23, 8), (-20, -68), (36, -2)],
}
PER_TILE = 12
EXCLUDED_COVER = (0, 10, 40, 50, 90, 95)   # no data, tree cover, cropland, built-up, wetland, mangrove
MAX_EXCLUDED, MAX_WATER = 0.02, 0.05
Image.MAX_IMAGE_PIXELS = None              # WorldCover tiles are 36,000 x 36,000 pixels


def tile_name(lat, lon):
    return f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02}_00_{'E' if lon >= 0 else 'W'}{abs(lon):03}_00_DEM"


def tile_coords(name):
    parts = name.split("_")
    lat = int(parts[4][1:]) * (1 if parts[4][0] == "N" else -1)
    lon = int(parts[6][1:]) * (1 if parts[6][0] == "E" else -1)
    return lat, lon


def urls(lat, lon):
    tile = tile_name(lat, lon)
    clat, clon = lat // 3 * 3, lon // 3 * 3
    cover = (f"ESA_WorldCover_10m_2021_v200_{'N' if clat >= 0 else 'S'}{abs(clat):02}"
             f"{'E' if clon >= 0 else 'W'}{abs(clon):03}_Map.tif")
    return f"{DEM_URL}/{tile}/{tile}.tif", f"{COVER_URL}/{cover}"


def split_of(lat, lon):
    """Return (split, centre) or None for distant tiles and split buffers."""
    dist = sorted((max(abs(lat - a), abs(lon - b)), split, (a, b))
                  for split, centres in AREAS.items() for a, b in centres)
    d, split, centre = dist[0]
    if d > 12:
        return None
    if any(other != split and od < max(d + 2, 4) for od, other, _ in dist):
        return None
    return split, f"{centre[0]},{centre[1]}"


def planned_tiles(local_only):
    listed = None
    tile_list = SOURCES / "tileList.txt"
    if tile_list.is_file():
        listed = set(tile_list.read_text().split())
    tiles = set()
    if not local_only:
        for centres in AREAS.values():
            for a, b in centres:
                tiles.update((a + i, b + j) for i in range(-2, 3) for j in range(-2, 3))
    tiles.update(tile_coords(p.stem) for p in SOURCES.glob("Copernicus_DSM_*_DEM.tif"))
    plan = []
    for lat, lon in sorted(tiles):
        if listed is not None and tile_name(lat, lon) not in listed:
            continue
        assigned = split_of(lat, lon)
        if assigned:
            plan.append((lat, lon, *assigned))
    return plan


def fetch(url):
    path = SOURCES / url.rsplit("/", 1)[-1]
    if path.is_file() and path.stat().st_size:
        return path
    SOURCES.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    print(f"Downloading {path.name}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as response, part.open("wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)
    part.replace(path)
    return path


class GeoTiff:
    """Read north-up geographic GeoTIFFs, loading tiled land cover one block at a time."""

    def __init__(self, path):
        self.image = Image.open(path)
        tags = self.image.tag_v2
        scale, tie = tags[33550], tags[33922]   # GeoTIFF pixel scale and tie point.
        self.dx, self.dy = scale[0], scale[1]
        keys = tags.get(34735, ())
        point = any(keys[i] == 1025 and keys[i + 3] == 2 for i in range(4, len(keys) - 3, 4))
        shift = 0.5 if point else 0.0           # "PixelIsPoint" positions refer to pixel centres
        self.left = tie[3] - (tie[0] + shift) * self.dx
        self.top = tie[4] + (tie[1] + shift) * self.dy
        self.right = self.left + self.image.width * self.dx
        self.bottom = self.top - self.image.height * self.dy
        nodata = tags.get(42113)
        self.nodata = float(str(nodata).strip("\x00 ")) if nodata is not None else None
        self.tiled = tags.get(259) == 8 and tags.get(258) == (8,) and 324 in tags   # Deflate-compressed byte blocks
        if self.tiled:
            self.bw, self.bh = tags[322], tags[323]
            self.columns = math.ceil(self.image.width / self.bw)
            self.offsets, self.sizes = tags[324], tags[325]
            self.blocks = {}
        else:
            self.pixels = np.asarray(self.image, dtype=np.float32)

    def box(self, w, s, e, n):
        """Return pixel bounds or None if the box extends outside the raster."""
        if not (self.left <= w < e <= self.right and self.bottom <= s < n <= self.top):
            return None
        return (math.floor((w - self.left) / self.dx), math.floor((self.top - n) / self.dy),
                math.ceil((e - self.left) / self.dx), math.ceil((self.top - s) / self.dy))

    def block(self, index):
        if index not in self.blocks:
            if len(self.blocks) > 64:
                self.blocks.clear()
            fp = self.image.fp
            fp.seek(self.offsets[index])
            raw = zlib.decompress(fp.read(self.sizes[index]))
            self.blocks[index] = np.frombuffer(raw, np.uint8).reshape(self.bh, self.bw)
        return self.blocks[index]

    def read(self, w, s, e, n):
        box = self.box(w, s, e, n)
        if box is None:
            return None, None
        l, t, r, b = box
        if not self.tiled:
            return self.pixels[t:b, l:r], (l, t)
        out = np.empty((b - t, r - l), np.uint8)
        for j in range(t // self.bh, (b - 1) // self.bh + 1):
            for i in range(l // self.bw, (r - 1) // self.bw + 1):
                x0, y0 = i * self.bw, j * self.bh
                u, v = max(l, x0), max(t, y0)
                part = self.block(j * self.columns + i)[v - y0:min(b - y0, self.bh), u - x0:min(r - x0, self.bw)]
                out[v - t:v - t + part.shape[0], u - l:u - l + part.shape[1]] = part
        return out, (l, t)


def metres_to_degrees(lat):
    """Return degrees per metre east and north on the WGS84 ellipsoid."""
    phi, e2 = math.radians(lat), 6.69437999014e-3
    den = 1 - e2 * math.sin(phi) ** 2
    return (math.degrees(math.sqrt(den) / (6378137 * math.cos(phi))),
            math.degrees(den ** 1.5 / (6378137 * (1 - e2))))


def windows(dem):
    n, row = dem.top - dem.dy, 0
    while True:
        sx, sy = metres_to_degrees(n - CHIP * SPACING / 2 * metres_to_degrees(n)[1])
        dx, dy = SPACING * sx, SPACING * sy
        s = n - CHIP * dy
        if s < dem.bottom + dem.dy:
            return
        w, col = dem.left + dem.dx, 0
        while w + CHIP * dx <= dem.right - dem.dx:
            yield row, col, (w, s, w + CHIP * dx, n), (dx, dy)
            w += CHIP * dx / 2
            col += 1
        n -= CHIP * dy / 2
        row += 1


def heights(dem, bbox, step):
    """Return a bilinearly resampled height grid in metres and any error."""
    w, s, e, n = bbox
    src, origin = dem.read(w - dem.dx, s - dem.dy, e + dem.dx, n + dem.dy)
    if src is None:
        return None, "outside the elevation tile"
    if not np.isfinite(src).all() or (dem.nodata is not None and np.any(src == dem.nodata)):
        return None, "missing elevation"
    l, t = origin
    dx, dy = step
    y = (dem.top - (n - (np.arange(CHIP) + .5) * dy)) / dem.dy - t - .5
    x = (w + (np.arange(CHIP) + .5) * dx - dem.left) / dem.dx - l - .5
    z = map_coordinates(src, np.meshgrid(y, x, indexing="ij"), order=1, mode="nearest")
    if z.min() < FLOOR or z.max() > CEILING:
        return None, "outside the stored height range"
    return z.astype(np.float32), None


def land_cover(cover, bbox):
    """Return fractions of excluded cover, water and bare ground or snow."""
    mask, _ = cover.read(*bbox)
    if mask is None or not mask.size:
        return None
    counts = np.bincount(mask.ravel(), minlength=256)
    total = counts.sum()
    return dict(excluded=float(counts[list(EXCLUDED_COVER)].sum() / total), water=float(counts[80] / total),
                bare_or_snow=float((counts[60] + counts[70]) / total))


def scan_tile(job):
    lat, lon, split, area, dem_path, cover_path = job
    cache = CACHE / f"{tile_name(lat, lon)}.json"
    if cache.is_file():
        saved = json.loads(cache.read_text())
        if saved["version"] == VERSION:
            return saved["candidates"], saved["rejected"]
    dem, cover = GeoTiff(dem_path), GeoTiff(cover_path)
    candidates, rejected = [], Counter()
    for row, col, bbox, step in windows(dem):
        cov = land_cover(cover, bbox)
        if cov is None:
            rejected["outside the land-cover tile"] += 1
            continue
        if cov["excluded"] > MAX_EXCLUDED or cov["water"] > MAX_WATER:
            rejected["trees, buildings, cropland, wetland or water"] += 1
            continue
        z, reason = heights(dem, bbox, step)
        if reason:
            rejected[reason] += 1
            continue
        m = measure(z)
        reasons = problems(m)
        if reasons:
            rejected[reasons[0]] += 1
            continue
        # Classification runs after caching, so rule changes need no rescan.
        candidates.append(dict(id=f"{tile_name(lat, lon)}_{row}_{col}", tile=tile_name(lat, lon), split=split,
                               area=area, bbox_wgs84=list(bbox), step_deg=list(step), land_cover=cov,
                               measurements=m))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(dict(version=VERSION, candidates=candidates, rejected=rejected)))
    return candidates, dict(rejected)


def corrections():
    """Read one "<id> exclude" or "<id> <terrain type>" correction per line."""
    fixes = {}
    if CORRECTIONS.is_file():
        for line in CORRECTIONS.read_text(encoding="utf-8").splitlines():
            parts = line.split("#")[0].split()
            if len(parts) == 2 and (parts[1] == "exclude" or parts[1] in CATEGORIES):
                sample = parts[0] if parts[0].startswith("Copernicus_") else "Copernicus_DSM_COG_10_" + parts[0]
                fixes[sample] = parts[1]
    return fixes


def label(candidates, rejected):
    fixes = corrections()
    labelled = []
    for c in candidates:
        fix = fixes.get(c["id"])
        if fix == "exclude":
            rejected["excluded after visual inspection"] += 1
            continue
        category = fix or classify(c["measurements"])
        if category is None:
            rejected["no terrain type rule applies"] += 1
            continue
        labelled.append(dict(c, category=category, caption=describe(category, c["measurements"]),
                             corrected=bool(fix)))
    return labelled


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def interleave(items, key):
    groups = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    queues = [groups[k] for k in sorted(groups)]
    out = []
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    return out


def select(candidates):
    pool = defaultdict(list)
    for c in candidates:
        pool[c["split"], c["category"]].append(c)
    rng = random.Random(2026)
    chosen = []
    for split, quota in SPLITS.items():
        targets = {k: quota // len(CATEGORIES) + (i < quota % len(CATEGORIES)) for i, k in enumerate(CATEGORIES)}
        queues = {}
        for category in CATEGORIES:
            items = pool[split, category]
            rng.shuffle(items)
            queues[category] = interleave(interleave(items, lambda c: c["area"]), lambda c: c["caption"])
        taken, per_tile = [], Counter()

        def take(category, limit):
            got = 0
            queue = queues[category]
            while queue and got < limit:
                c = queue.pop(0)
                if per_tile[c["tile"]] >= PER_TILE:
                    continue
                if any(t["tile"] == c["tile"] and overlaps(t["bbox_wgs84"], c["bbox_wgs84"]) for t in taken):
                    continue
                taken.append(c)
                per_tile[c["tile"]] += 1
                got += 1
            return got

        # Pick scarce types first to reserve space under the per-tile cap.
        for category in sorted(CATEGORIES, key=lambda k: len(queues[k])):
            take(category, targets[category])
        while len(taken) < quota and any(queues.values()):
            for category in CATEGORIES:
                if len(taken) < quota:
                    take(category, 1)
        if len(taken) < quota:
            raise SystemExit(f"Only {len(taken)} usable {split} samples were found (need {quota}). "
                             "Add tiles to the study areas in prepare.py and run again.")
        chosen += taken
    return chosen


def write_samples(chosen):
    by_tile = defaultdict(list)
    for c in chosen:
        by_tile[c["tile"]].append(c)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    wanted = {f"{c['id']}.png" for c in chosen}
    for stale in SAMPLES.glob("*.png"):
        if stale.name not in wanted:
            stale.unlink()
    rows = []
    for tile, items in sorted(by_tile.items()):
        dem_url, cover_url = urls(*tile_coords(tile))
        dem = None
        for c in items:
            path = SAMPLES / f"{c['id']}.png"
            if not path.is_file():
                dem = dem or GeoTiff(SOURCES / dem_url.rsplit("/", 1)[-1])
                z, _ = heights(dem, c["bbox_wgs84"], c["step_deg"])
                values = encode(z)
                part = path.with_suffix(".part")
                Image.fromarray(values).save(part, format="PNG")
                if not np.array_equal(read_png(part), values):
                    raise SystemExit(f"Saving {path.name} as PNG changed its heights.")
                part.replace(path)
            rows.append(dict(id=c["id"], file=f"samples/{path.name}", sha256=digest(path), split=c["split"],
                             area=c["area"], tile=tile, bbox_wgs84=c["bbox_wgs84"], spacing_m=SPACING,
                             source_url=dem_url, land_cover_url=cover_url, prepared=date.today().isoformat(),
                             category=c["category"], caption=c["caption"], corrected=c["corrected"],
                             land_cover=c["land_cover"], **c["measurements"]))
    rows.sort(key=lambda r: (list(SPLITS).index(r["split"]), r["category"], r["id"]))
    MANIFEST.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows


def report(rows, rejected):
    counts = Counter((r["category"], r["split"]) for r in rows)
    lines = ["| Terrain | Train | Validation | Test | Total |", "|---|---:|---:|---:|---:|"]
    for k in CATEGORIES:
        n = [counts[k, s] for s in SPLITS]
        lines.append(f"| {k} | {' | '.join(map(str, n))} | {sum(n)} |")
    lines.append(f"| **total** | {' | '.join(str(sum(counts[k, s] for k in CATEGORIES)) for s in SPLITS)} | {len(rows)} |")
    captions = len({r['caption'] for r in rows if r['split'] == 'train'})
    lines += ["", f"Distinct training descriptions: {captions}", "", "Rejected windows:"]
    lines += [f"- {reason}: {n:,}" for reason, n in rejected.most_common()]
    text = "\n".join(lines)
    (DATA / "dataset-summary.md").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


def prepare(local_only=False):
    plan = planned_tiles(local_only)
    print(f"{len(plan)} tiles in the study areas", flush=True)
    jobs = []
    for lat, lon, split, area in plan:
        dem_url, cover_url = urls(lat, lon)
        try:
            if local_only and not ((SOURCES / dem_url.rsplit("/", 1)[-1]).is_file()
                                   and (SOURCES / cover_url.rsplit("/", 1)[-1]).is_file()):
                continue
            jobs.append((lat, lon, split, area, fetch(dem_url), fetch(cover_url)))
        except Exception as exc:
            print(f"Skipping {tile_name(lat, lon)}: {exc}", flush=True)
    candidates, rejected = [], Counter()
    workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(workers) as pool:
        for i, (found, rej) in enumerate(pool.map(scan_tile, jobs, chunksize=1), 1):
            candidates += found
            rejected.update(rej)
            if i % 20 == 0 or i == len(jobs):
                print(f"Scanned {i}/{len(jobs)} tiles, {len(candidates):,} usable windows", flush=True)
    candidates = label(candidates, rejected)
    print("Usable windows by type:", dict(Counter(c["category"] for c in candidates)), flush=True)
    rows = write_samples(select(candidates))
    report(rows, rejected)
    print(f"Wrote {len(rows)} heightmaps and {MANIFEST}", flush=True)


def hillshade(z):
    dy, dx = np.gradient(z, SPACING)
    light = np.clip((1 - 0.7 * dx + 0.7 * dy) / np.sqrt(1 + dx * dx + dy * dy), 0, 1)
    lo, hi = np.percentile(z, [1, 99])
    h = np.clip((z - lo) / max(hi - lo, 1), 0, 1)
    rgb = np.stack([.25 + .6 * h, .35 + .45 * h, .3 + .3 * h], -1) * (.35 + .65 * light[..., None])
    return Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255))


def sheet():
    rows = read_manifest()
    if REVIEW.exists():
        shutil.rmtree(REVIEW)
    REVIEW.mkdir(parents=True)
    groups = defaultdict(list)
    for r in rows:
        groups[r["split"], r["category"]].append(r)
    size, cols, per = 220, 6, 36
    for (split, category), items in sorted(groups.items()):
        for page in range(0, len(items), per):
            chunk = items[page:page + per]
            img = Image.new("RGB", (cols * size, math.ceil(len(chunk) / cols) * (size + 30)), "white")
            draw = ImageDraw.Draw(img)
            for i, r in enumerate(chunk):
                x, y = i % cols * size, i // cols * (size + 30)
                img.paste(hillshade(decode(read_png(DATA / r["file"]))).resize((size - 4, size - 4)), (x + 2, y + 2))
                draw.text((x + 3, y + size - 2), r["id"].replace("Copernicus_DSM_COG_10_", ""), fill="black")
                draw.text((x + 3, y + size + 11), f"relief {r['relief_m']:.0f} m, slope {r['mean_slope_deg']:.1f}°",
                          fill="black")
            img.save(REVIEW / f"{split}-{category}-{page // per + 1}.png")
    print(f"Contact sheets written to {REVIEW}. Note wrong samples in {CORRECTIONS.name} "
          "as '<id> exclude' or '<id> <terrain type>' (the ID as printed on the sheet), then run prepare again.",
          flush=True)


CARD_SAMPLES = {
    "mountains": "Copernicus_DSM_COG_10_S13_00_W077_00_DEM_3_11",
    "valleys": "Copernicus_DSM_COG_10_N71_00_W023_00_DEM_12_1",
    "hills": "Copernicus_DSM_COG_10_N30_00_E087_00_DEM_5_5",
    "canyons": "Copernicus_DSM_COG_10_S17_00_W073_00_DEM_6_6",
    "plateaus": "Copernicus_DSM_COG_10_N12_00_E042_00_DEM_12_3",
    "ridges": "Copernicus_DSM_COG_10_N32_00_E061_00_DEM_3_6",
    "plains": "Copernicus_DSM_COG_10_N27_00_E059_00_DEM_7_2",
}


def cards():
    rows = {r["id"]: r for r in read_manifest()}
    CARDS.mkdir(exist_ok=True)
    for category, sample in CARD_SAMPLES.items():
        row = rows[sample]
        if row["category"] != category or row["split"] != "train":
            raise SystemExit(f"{sample} is not a training sample labelled {category}.")
        picture = hillshade(decode(read_png(DATA / row["file"])))
        picture.resize((256, 256), Image.LANCZOS).save(CARDS / f"{category}.png")
    print(f"Wrote {len(CARD_SAMPLES)} pictures to {CARDS}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["sheet"]:
        sheet()
    elif sys.argv[1:2] == ["cards"]:
        cards()
    else:
        prepare(local_only="--local" in sys.argv)
