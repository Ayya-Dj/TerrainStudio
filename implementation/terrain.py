from pathlib import Path
import hashlib
import json

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MANIFEST = DATA / "manifest.jsonl"
OUTPUTS = ROOT / "outputs"
CARDS = ROOT / "cards"
RUNS = ROOT / "training"
EVALUATIONS = ROOT / "evaluations"

FLOOR, CEILING = -500.0, 9000.0        # Metres at pixel values 0 and 65535.
CHIP = 512                             # pixels per side
SPACING = 30.0                         # metres per pixel

BASE_MODELS = {
    "sd15": dict(title="Stable Diffusion 1.5", licence="CreativeML OpenRAIL-M",
                 repo="stable-diffusion-v1-5/stable-diffusion-v1-5",
                 revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14"),
    "sd21": dict(title="Stable Diffusion 2.1 base", licence="CreativeML Open RAIL++-M",
                 repo="sd2-community/stable-diffusion-2-1-base",
                 revision="4e63672c03103b6c636b8fb4119ba982469b2955"),
}

CATEGORIES = ("mountains", "valleys", "hills", "canyons", "plateaus", "ridges", "plains")
ATTRIBUTES = {
    "elevation": ("low elevation", "mid elevation", "high elevation"),
    "slope": ("gentle slopes", "moderate slopes", "steep slopes"),
    "roughness": ("smooth", "rolling", "rugged"),
    "relief": ("subtle relief", "moderate relief", "strong relief"),
}
PARTS = ("terrain", *ATTRIBUTES)
TIPS = {
    "mountains": "High, steep terrain with large height differences.",
    "valleys": "A long low corridor with higher ground on both sides.",
    "hills": "Rounded rises with moderate height differences.",
    "canyons": "A deep, steep-walled cut into otherwise flat ground.",
    "plateaus": "A broad, flat raised surface ending in a steep edge.",
    "ridges": "A long raised crest with lower ground on both sides.",
    "plains": "Broad, nearly flat ground.",
    "elevation": "Median height: low < 500 m, high > 1,800 m",
    "slope": "Average slope: gentle < 7°, steep > 20°",
    "roughness": "Small-scale texture of the surface",
    "relief": "Height range: subtle < 100 m, strong > 500 m",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def settings():
    return read_json(ROOT / "settings.json")


def digest(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_manifest():
    if not MANIFEST.is_file():
        raise SystemExit("No dataset yet. Run 'Start.bat prepare' first.")
    return [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line]


def encode(z):
    if not np.isfinite(z).all():
        raise ValueError("Elevation contains missing values.")
    return np.rint(np.clip((z - FLOOR) / (CEILING - FLOOR), 0, 1) * 65535).astype(np.uint16)


def decode(values):
    return values.astype(np.float32) * ((CEILING - FLOOR) / 65535) + FLOOR


def save_png(path, values):
    if values.dtype != np.uint16 or values.ndim != 2:
        raise ValueError("Expected a single 16-bit height channel.")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(values).save(path, format="PNG")


def read_png(path):
    with Image.open(path) as image:
        if image.mode not in ("I;16", "I;16B", "I"):
            raise ValueError(f"{Path(path).name} is not a 16-bit greyscale PNG.")
        return np.asarray(image).astype(np.uint16)


def display_image(values):
    """Stretch contrast for display only."""
    lo, hi = np.percentile(values, [1, 99])
    return Image.fromarray(np.uint8(np.clip((values.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1) * 255))


GENTLE_DEG, STEEP_DEG = 5.0, 20.0
DIRECTIONS, BINS = 8, 20


def cross_profiles(grid):
    """Average across each direction to get a perpendicular elevation profile."""
    n = grid.shape[0]
    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2
    radius = n / 2 - 2
    inside = np.hypot(xx, yy) <= radius
    profiles = []
    for k in range(DIRECTIONS):
        angle = np.pi * k / DIRECTIONS
        across = xx * np.cos(angle) + yy * np.sin(angle)
        keep = inside & (np.abs(across) < 0.8 * radius)
        index = ((across[keep] + 0.8 * radius) / (1.6 * radius) * BINS).astype(int).clip(0, BINS - 1)
        profiles.append(np.bincount(index, grid[keep], BINS) / np.bincount(index, minlength=BINS))
    return np.array(profiles)


def trough(profile):
    """Return trough depth and the fraction of the profile below half depth."""
    i = 3 + int(np.argmin(profile[3:BINS - 3]))
    depth = float(min(profile[:i].max(), profile[i + 1:].max()) - profile[i])
    if depth <= 0:
        return 0.0, 1.0
    below = profile < profile[i] + depth / 2
    left = i
    while left > 0 and below[left - 1]:
        left -= 1
    right = i
    while right < BINS - 1 and below[right + 1]:
        right += 1
    return depth, (right - left + 1) / BINS


def measure(z, spacing=SPACING):
    """Measure a height field with elevations and grid spacing in metres."""
    z = np.asarray(z, dtype=np.float32)
    if z.ndim != 2 or min(z.shape) < 64 or not np.isfinite(z).all():
        raise ValueError("The height field is empty, too small or has missing values.")
    dy, dx = np.gradient(z, spacing)
    slope = np.degrees(np.arctan(np.hypot(dx, dy)))
    p = np.percentile(z, [5, 25, 50, 75, 95])
    relief = float(p[4] - p[0])
    gentle = slope < GENTLE_DEG
    upper = z > (p[0] + p[4]) / 2

    k = z.shape[0] // 128
    grid = gaussian_filter(z[:k * 128, :k * 128].reshape(128, k, 128, k).mean((1, 3)), 1)
    profiles = cross_profiles(grid)
    # Perpendicular profiles distinguish valleys and ridges from basins and peaks.
    half = DIRECTIONS // 2
    valleys = [trough(q) for q in profiles]
    ridges = [trough(-q) for q in profiles]
    v = max(range(DIRECTIONS), key=lambda i: valleys[i][0])
    r = max(range(DIRECTIONS), key=lambda i: ridges[i][0])

    return dict(
        elevation_min_m=float(z.min()),
        elevation_max_m=float(z.max()),
        elevation_quantiles_m=[float(v) for v in p],
        slope_quantiles_deg=[float(v) for v in np.percentile(slope, [5, 25, 50, 75, 95])],
        relief_m=relief,
        mean_slope_deg=float(slope.mean()),
        roughness_m=float(np.sqrt(np.mean((z - gaussian_filter(z, 90 / spacing)) ** 2))),
        gentle_fraction=float(gentle.mean()),
        steep_fraction=float((slope >= STEEP_DEG).mean()),
        flat_high_fraction=float((gentle & upper).mean()),
        floor_fraction=float((z < p[0] + 0.25 * relief).mean()),
        valley_depth_m=valleys[v][0], valley_width=valleys[v][1],
        valley_cross_depth_m=valleys[(v + half) % DIRECTIONS][0],
        ridge_height_m=ridges[r][0], ridge_width=ridges[r][1],
        ridge_cross_height_m=ridges[(r + half) % DIRECTIONS][0],
        unique_levels=int(np.unique(encode(z)).size),
        max_step_m=float(max(np.abs(np.diff(z, axis=0)).max(), np.abs(np.diff(z, axis=1)).max())),
        clipped_fraction=float(np.mean((z <= FLOOR) | (z >= CEILING))),
    )


def problems(m):
    reasons = []
    if m["relief_m"] < 5 or m["unique_levels"] < 32:
        reasons.append("flat or collapsed heights")
    if m["clipped_fraction"] > 0.02:
        reasons.append("heights clipped at the floor or ceiling")
    if m["max_step_m"] > 900:
        reasons.append("abrupt height jump between neighbouring pixels")
    return reasons


def classify(m):
    """Return the first matching terrain type or None."""
    relief = m["relief_m"]
    slope = m["mean_slope_deg"]
    floor_fraction = m["floor_fraction"]
    steep_fraction = m["steep_fraction"]
    gentle_fraction = m["gentle_fraction"]
    flat_high_fraction = m["flat_high_fraction"]
    valley_depth = m["valley_depth_m"]
    valley_width = m["valley_width"]
    valley_cross_depth = m["valley_cross_depth_m"]
    ridge_height = m["ridge_height_m"]
    ridge_width = m["ridge_width"]
    ridge_cross_height = m["ridge_cross_height_m"]

    if relief < 80 and slope < 3:
        return "plains"
    if (relief >= 150 and floor_fraction <= 0.20 and steep_fraction >= 0.10
            and gentle_fraction >= 0.20 and flat_high_fraction >= 0.5 * gentle_fraction):
        return "canyons"
    if relief >= 100 and slope < 10 and flat_high_fraction >= 0.30 and steep_fraction >= 0.01:
        return "plateaus"
    if relief >= 600 and slope >= 15:
        return "mountains"
    if (valley_depth >= max(100, 0.4 * relief) and 0.1 <= valley_width <= 0.6
            and valley_cross_depth <= 0.5 * valley_depth):
        return "valleys"
    if (ridge_height >= max(100, 0.4 * relief) and ridge_width <= 0.4
            and ridge_cross_height <= 0.5 * ridge_height):
        return "ridges"
    if 100 <= relief < 600 and slope >= 5 and gentle_fraction <= 0.5:
        return "hills"
    return None


def describe(category, m):
    median = m["elevation_quantiles_m"][2]
    slope = m["mean_slope_deg"]
    roughness = m["roughness_m"]
    relief = m["relief_m"]
    terms = [
        category,
        ATTRIBUTES["elevation"][(median >= 500) + (median >= 1800)],
        ATTRIBUTES["slope"][(slope >= 7) + (slope >= 20)],
        ATTRIBUTES["roughness"][(roughness >= 1.5) + (roughness >= 6)],
        ATTRIBUTES["relief"][(relief >= 100) + (relief >= 500)],
    ]
    return ", ".join(terms)


def parse_description(text):
    terms = [" ".join(t.lower().split()) for t in text.strip().rstrip(".").split(",") if t.strip()]
    if not terms or terms[0] not in CATEGORIES:
        raise ValueError(f"Start the description with a terrain type: {', '.join(CATEGORIES[:-1])} or {CATEGORIES[-1]}. "
                         "Separate the parts with commas.")
    chosen = {"terrain": terms[0]}
    for term in terms[1:]:
        group = next((g for g, words in ATTRIBUTES.items() if term in words), None)
        if group is None:
            raise ValueError(f"'{term}' is not a supported term. Use the buttons below or an example.")
        if group in chosen:
            raise ValueError(f"Choose only one {group} term.")
        chosen[group] = term
    return chosen


def join_description(chosen):
    return ", ".join(chosen[part] for part in PARTS if chosen.get(part))


def trained(chosen, supported):
    terms = {term for term in chosen.values() if term}
    return any(terms <= set(caption.split(", ")) for caption in supported)


def check_description(text, supported):
    chosen = parse_description(text)
    if not trained(chosen, supported):
        raise ValueError("The model was not trained on this combination. Pick one of the examples.")
    return join_description(chosen)


def trained_options(chosen, supported):
    return {g: [w for w in words if trained({**chosen, g: w}, supported)] for g, words in ATTRIBUTES.items()}


def keep_trained(chosen, supported):
    """Resolve unsupported combinations in attribute order."""
    kept = {"terrain": chosen["terrain"]}
    for group in ATTRIBUTES:
        if chosen.get(group) and trained({**kept, group: chosen[group]}, supported):
            kept[group] = chosen[group]
    return kept
