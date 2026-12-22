import math
from dataclasses import dataclass

import cv2
import numpy as np

CANON_W, CANON_H = 1240, 1754
MARKER_CENTER = 60
WORK_LONG_SIDE = 1800
MARKER_AREA = (800, 3000)
BUBBLE_DIAMETER = (16, 34)
ROW_TOLERANCE = 9
FILL_THRESHOLD = 0.45
DARK_LEVEL = 130
OPTION_LETTERS = "ABCDEFGH"


class OmrError(Exception):
    pass


@dataclass
class SheetConfig:
    questions: int
    options: int
    columns: int = 1
    roll_digits: int = 6
    roll_rows: int = 10


def load_gray(source):
    if isinstance(source, np.ndarray):
        gray = source if source.ndim == 2 else cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise OmrError(f"cannot read image: {source}")
    scale = WORK_LONG_SIDE / max(gray.shape)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=interp)


def find_markers(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thr = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 51, 15)
    contours, _ = cv2.findContours(thr, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in contours:
        area = cv2.contourArea(c)
        if MARKER_AREA[0] < area < MARKER_AREA[1]:
            x, y, w, h = cv2.boundingRect(c)
            if 0.75 < w / h < 1.33 and area / (w * h) > 0.7:
                found.append((x + w / 2.0, y + h / 2.0))
    if len(found) < 4:
        raise OmrError(f"page markers not found ({len(found)} of 4)")

    h, w = gray.shape
    corners = [(0, 0), (w, 0), (w, h), (0, h)]
    picked = []
    for cx, cy in corners:
        best = min(found, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
        picked.append(best)
    if len(set(picked)) < 4:
        raise OmrError("page markers are not in four different corners")
    return np.float32(picked)


def order_corners(points):
    pts = np.array(points, dtype=np.float32)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)],
                       pts[np.argmax(s)], pts[np.argmax(d)]])


def warp_page(gray, markers):
    src = order_corners(markers)
    m = MARKER_CENTER
    dst = np.float32([[m, m], [CANON_W - m, m], [CANON_W - m, CANON_H - m], [m, CANON_H - m]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(gray, matrix, (CANON_W, CANON_H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def normalize_light(gray):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), 15)
    background = np.maximum(background, 1)
    return cv2.divide(gray, background, scale=255)


def detect_bubbles(norm):
    blur = cv2.GaussianBlur(norm, (3, 3), 0)
    binary = np.where(blur < 160, 255, 0).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if not (BUBBLE_DIAMETER[0] <= w <= BUBBLE_DIAMETER[1]
                and BUBBLE_DIAMETER[0] <= h <= BUBBLE_DIAMETER[1]):
            continue
        if not 0.8 <= w / h <= 1.25:
            continue
        area = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True)
        if perimeter == 0:
            continue
        circularity = 4 * math.pi * area / (perimeter ** 2)
        if circularity < 0.75:
            continue
        candidates.append((x + w / 2.0, y + h / 2.0, (w + h) / 4.0, area))

    candidates.sort(key=lambda b: -b[3])
    kept = []
    for cx, cy, r, area in candidates:
        if all((cx - k[0]) ** 2 + (cy - k[1]) ** 2 > 36 for k in kept):
            kept.append((cx, cy, r, area))
    return [(int(round(cx)), int(round(cy)), r) for cx, cy, r, _ in kept]


def group_rows(bubbles):
    ordered = sorted(bubbles, key=lambda b: b[1])
    rows = []
    for b in ordered:
        if rows and abs(b[1] - np.mean([x[1] for x in rows[-1]])) <= ROW_TOLERANCE:
            rows[-1].append(b)
        else:
            rows.append([b])
    return [sorted(r, key=lambda b: b[0]) for r in rows]


def repair_rows(rows, sizes, label, warnings):
    complete = [r for r, n in zip(rows, sizes) if len(r) == n]
    if not complete:
        return rows
    ref_row = max(complete, key=len)
    ref_x = [b[0] for b in ref_row]
    ref_r = float(np.median([b[2] for b in ref_row]))
    pitch = min(np.diff(ref_x)) if len(ref_x) > 1 else 20.0

    fixed = []
    for i, (row, n) in enumerate(zip(rows, sizes)):
        if len(row) >= n or len(row) == 0:
            fixed.append(row)
            continue
        y = int(round(np.mean([b[1] for b in row])))
        used = set()
        rebuilt = []
        for tx in ref_x[:n]:
            options = [(abs(b[0] - tx), j) for j, b in enumerate(row) if j not in used]
            best = min(options) if options else None
            if best is not None and best[0] < pitch * 0.5:
                used.add(best[1])
                rebuilt.append(row[best[1]])
            else:
                rebuilt.append((int(round(tx)), y, ref_r))
                warnings.append(f"{label} row {i + 1}: restored a missed bubble")
        fixed.append(rebuilt)
    return fixed


def fill_ratio(norm, bubble):
    cx, cy, r = bubble
    ri = max(3, int(round(r * 0.62)))
    y0, x0 = max(cy - ri, 0), max(cx - ri, 0)
    patch = norm[y0:cy + ri + 1, x0:cx + ri + 1]
    yy, xx = np.mgrid[y0 - cy:y0 - cy + patch.shape[0], x0 - cx:x0 - cx + patch.shape[1]]
    mask = (xx ** 2 + yy ** 2) <= ri ** 2
    if not mask.any():
        return 0.0
    return float((patch[mask] < DARK_LEVEL).mean())


def pick_mark(fills):
    marked = [i for i, f in enumerate(fills) if f >= FILL_THRESHOLD]
    if not marked:
        return None
    if len(marked) > 1:
        return "multi"
    return marked[0]


def expected_row_sizes(cfg):
    rows_per_col = -(-cfg.questions // cfg.columns)
    sizes = []
    for r in range(rows_per_col):
        cols_with_row = sum(1 for c in range(cfg.columns) if c * rows_per_col + r + 1 <= cfg.questions)
        sizes.append(cols_with_row * cfg.options)
    return rows_per_col, sizes


def read_sheet(source, cfg, keep_debug=False):
    gray = load_gray(source)
    markers = find_markers(gray)
    page = warp_page(gray, markers)
    norm = normalize_light(page)
    bubbles = detect_bubbles(norm)
    rows = group_rows(bubbles)

    warnings = []
    roll_row_count = cfg.roll_rows if cfg.roll_digits > 0 else 0
    rows_per_col, q_sizes = expected_row_sizes(cfg)
    expected_rows = roll_row_count + rows_per_col
    if len(rows) != expected_rows:
        raise OmrError(f"expected {expected_rows} bubble rows, found {len(rows)}")

    roll_rows = repair_rows(rows[:roll_row_count], [cfg.roll_digits] * roll_row_count,
                            "roll", warnings)
    q_rows = repair_rows(rows[roll_row_count:], q_sizes, "question", warnings)
    for i, row in enumerate(roll_rows):
        if len(row) != cfg.roll_digits:
            raise OmrError(f"roll row {i} has {len(row)} bubbles, expected {cfg.roll_digits}")
    for i, row in enumerate(q_rows):
        if len(row) != q_sizes[i]:
            raise OmrError(f"question row {i} has {len(row)} bubbles, expected {q_sizes[i]}")

    debug_items = []

    roll = ""
    for col in range(cfg.roll_digits):
        column = [roll_rows[d][col] for d in range(cfg.roll_rows)]
        fills = [fill_ratio(norm, b) for b in column]
        choice = pick_mark(fills)
        if choice is None or choice == "multi":
            roll += "?"
            warnings.append(f"roll digit {col + 1}: {'blank' if choice is None else 'multiple marks'}")
        else:
            roll += str(choice)
        for i, b in enumerate(column):
            debug_items.append((b, choice == i))

    answers = {}
    for r, row in enumerate(q_rows):
        for c in range(cfg.columns):
            qn = c * rows_per_col + r + 1
            if qn > cfg.questions:
                continue
            group = row[c * cfg.options:(c + 1) * cfg.options]
            fills = [fill_ratio(norm, b) for b in group]
            choice = pick_mark(fills)
            if choice is None:
                answers[qn] = ""
            elif choice == "multi":
                answers[qn] = "*"
                warnings.append(f"question {qn}: multiple marks")
            else:
                answers[qn] = OPTION_LETTERS[choice]
            for i, b in enumerate(group):
                debug_items.append((b, choice == i))

    result = {"roll": roll, "answers": answers, "warnings": warnings, "bubbles": len(bubbles)}
    if keep_debug:
        overlay = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
        for (cx, cy, r), marked in debug_items:
            color = (0, 200, 0) if marked else (160, 160, 160)
            cv2.circle(overlay, (cx, cy), int(r) + 3, color, 2)
        result["debug"] = overlay
    return result


def score_sheet(answers, key):
    correct = sum(1 for q, a in key.items() if answers.get(q) == a)
    return correct, len(key)