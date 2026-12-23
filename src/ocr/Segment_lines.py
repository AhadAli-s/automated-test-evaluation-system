import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, label, median_filter

MIN_INK_COMPONENT = 15
SMOOTH_SIGMA = (12, 100)
RIDGE_FRACTION = 0.30
MIN_FRAGMENT_RATIO = 0.06
RIDGE_DOWNSCALE = 4
LONG_RATIO = 0.5
DEFAULT_PITCH = 110.0
MAX_MERGE_GAP = 250
MAX_MERGE_OVERLAP = 120
STRAY_FACTOR = 0.6
PAD = 12


def load_gray(source):
    if isinstance(source, np.ndarray):
        return source if source.ndim == 2 else cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    gray = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"cannot read image: {source}")
    return gray


def flatten_background(gray):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), 12)
    return cv2.divide(gray, np.maximum(background, 1), scale=255)


def binarize(norm):
    t, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    t = min(max(t, 150), 225)
    binary = (norm < t).astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= MIN_INK_COMPONENT
    return keep[labels].astype(np.uint8) * 255


def ridge_fragments(binary):
    h, w = binary.shape
    scale = RIDGE_DOWNSCALE
    ink = (binary > 0).astype(np.float32)
    small = cv2.resize(ink, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    smooth = gaussian_filter(small, sigma=(SMOOTH_SIGMA[0] / scale, SMOOTH_SIGMA[1] / scale))
    top = np.percentile(smooth, 99.5)
    if top <= 0:
        return []
    threshold = RIDGE_FRACTION * top
    ridge = np.zeros(smooth.shape, dtype=bool)
    ridge[1:-1] = ((smooth[1:-1] > smooth[:-2]) & (smooth[1:-1] >= smooth[2:])
                   & (smooth[1:-1] > threshold))
    labels, count = label(ridge, structure=np.ones((3, 3)))

    fragments = []
    for i in range(1, count + 1):
        ys, xs = np.where(labels == i)
        if xs.max() - xs.min() < MIN_FRAGMENT_RATIO * sw:
            continue
        sums = np.bincount(xs, weights=ys, minlength=sw)
        counts = np.bincount(xs, minlength=sw)
        present = np.where(counts > 0)[0]
        x_full = present * scale + scale / 2.0
        y_full = sums[present] / counts[present] * scale + scale / 2.0
        xmin = int(max(round(x_full.min() - scale / 2.0), 0))
        xmax = int(min(round(x_full.max() + scale / 2.0), w - 1))
        curve = np.full(w, np.nan)
        idx = np.arange(xmin, xmax + 1)
        curve[xmin:xmax + 1] = np.interp(idx, x_full, y_full)
        fragments.append({"curve": curve, "xmin": xmin, "xmax": xmax})
    return fragments


def fragment_mean(f):
    return float(np.nanmean(f["curve"][f["xmin"]:f["xmax"] + 1]))


def estimate_pitch(fragments, width):
    long_means = sorted(fragment_mean(f) for f in fragments
                        if f["xmax"] - f["xmin"] >= LONG_RATIO * width)
    if len(long_means) < 2:
        return DEFAULT_PITCH
    return float(np.median(np.diff(long_means)))


def merge_two(a, b, width):
    curve = np.full(width, np.nan)
    curve[a["xmin"]:a["xmax"] + 1] = a["curve"][a["xmin"]:a["xmax"] + 1]
    seg_b = b["curve"][b["xmin"]:b["xmax"] + 1]
    target = curve[b["xmin"]:b["xmax"] + 1]
    both = ~np.isnan(target)
    target[both] = (target[both] + seg_b[both]) / 2.0
    target[~both] = seg_b[~both]
    curve[b["xmin"]:b["xmax"] + 1] = target
    xmin, xmax = a["xmin"], b["xmax"]
    idx = np.arange(xmin, xmax + 1)
    known = idx[~np.isnan(curve[xmin:xmax + 1])]
    curve[xmin:xmax + 1] = np.interp(idx, known, curve[known])
    return {"curve": curve, "xmin": xmin, "xmax": xmax}


def merge_fragments(fragments, width, pitch):
    fragments = list(fragments)
    while True:
        best = None
        for i, a in enumerate(fragments):
            for j, b in enumerate(fragments):
                if i == j or a["xmin"] > b["xmin"] or a["xmax"] >= b["xmax"]:
                    continue
                gap = b["xmin"] - a["xmax"]
                if gap < -MAX_MERGE_OVERLAP or gap > MAX_MERGE_GAP:
                    continue
                dy = abs(a["curve"][a["xmax"]] - b["curve"][b["xmin"]])
                if dy <= 0.45 * pitch and (best is None or dy < best[0]):
                    best = (dy, i, j)
        if best is None:
            return fragments
        _, i, j = best
        merged = merge_two(fragments[i], fragments[j], width)
        fragments = [f for k, f in enumerate(fragments) if k not in (i, j)] + [merged]


def drop_strays(fragments, width, pitch):
    long_frags = [f for f in fragments if f["xmax"] - f["xmin"] >= LONG_RATIO * width]
    kept = []
    for f in fragments:
        if any(f is g for g in long_frags) or not long_frags:
            kept.append(f)
            continue
        nearest = None
        for g in long_frags:
            lo, hi = max(f["xmin"], g["xmin"]), min(f["xmax"], g["xmax"])
            if hi - lo > 20:
                d = float(np.mean(np.abs(f["curve"][lo:hi + 1] - g["curve"][lo:hi + 1])))
                nearest = d if nearest is None else min(nearest, d)
        if nearest is not None and nearest < STRAY_FACTOR * pitch:
            continue
        kept.append(f)
    return kept


def full_width_curve(fragment, width):
    idx = np.arange(width)
    xs = np.arange(fragment["xmin"], fragment["xmax"] + 1)
    return np.interp(idx, xs, fragment["curve"][fragment["xmin"]:fragment["xmax"] + 1])


def valley_boundaries(binary, curves):
    h, w = binary.shape
    density = gaussian_filter((binary > 0).astype(np.float32), sigma=(4, 20))
    columns = np.arange(w)
    bounds = []
    for upper, lower in zip(curves[:-1], curves[1:]):
        gap = lower - upper
        lo = (upper + 0.2 * gap).astype(int)
        hi = (lower - 0.2 * gap).astype(int)
        usable = (hi > lo) & (lo >= 0) & (hi < h)
        band = int((hi - lo)[usable].max()) + 1 if usable.any() else 1
        offsets = np.arange(band)[None, :]
        rows = np.clip(lo[:, None] + offsets, 0, h - 1)
        values = density[rows, columns[:, None]]
        valid = (offsets <= (hi - lo)[:, None]) & usable[:, None]
        values = np.where(valid, values, np.inf)
        floor = values.min(axis=1, keepdims=True)
        low = valid & (values <= floor + 1e-3)
        counts = low.sum(axis=1)
        running = low.cumsum(axis=1)
        pick = np.argmax(low & (running == (counts // 2 + 1)[:, None]), axis=1)
        b = np.where(usable, lo + pick, (upper + lower) / 2.0).astype(float)
        b = gaussian_filter1d(median_filter(b, size=51, mode="nearest"), 15)
        bounds.append(b)
    return bounds


def segment_lines(source):
    gray = load_gray(source)
    norm = flatten_background(gray)
    binary = binarize(norm)
    h, w = binary.shape

    fragments = ridge_fragments(binary)
    if not fragments:
        return [], norm
    pitch = estimate_pitch(fragments, w)
    fragments = merge_fragments(fragments, w, pitch)
    fragments = drop_strays(fragments, w, pitch)
    fragments.sort(key=fragment_mean)
    curves = [full_width_curve(f, w) for f in fragments]
    bounds = valley_boundaries(binary, curves)

    ink = binary > 0
    ink_near = cv2.dilate(binary, np.ones((5, 5), np.uint8)) > 0
    rows = np.arange(h)[:, None]
    lines = []
    for i in range(len(curves)):
        top = np.zeros(w) if i == 0 else bounds[i - 1]
        bottom = np.full(w, float(h)) if i == len(curves) - 1 else bounds[i]
        region = (rows >= top[None, :]) & (rows < bottom[None, :])
        keep = region & ink_near
        core = region & ink
        ys, xs = np.where(core)
        if len(xs) == 0:
            continue
        x0, x1 = max(xs.min() - PAD, 0), min(xs.max() + PAD, w)
        y0, y1 = max(ys.min() - PAD, 0), min(ys.max() + PAD, h)
        crop = np.where(keep, norm, 255).astype(np.uint8)[y0:y1, x0:x1]
        lines.append({"image": crop, "box": (int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
                      "curve": curves[i]})
    return lines, norm


def draw_segmentation(norm, lines):
    overlay = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)
    for i, line in enumerate(lines, 1):
        x, y, bw, bh = line["box"]
        cv2.rectangle(overlay, (x, y), (x + bw, y + bh), (0, 0, 255), 2)
        cv2.putText(overlay, str(i), (x + 5, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 0, 0), 3)
    return overlay