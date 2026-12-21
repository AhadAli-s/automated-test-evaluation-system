import os
import cv2
import numpy as np
import pandas as pd

OUT_DIR = "data/processed/omr_samples"
SEED = 7
PAD = 100

SEVERITY = {
    "light": {
        "pad": False, "rotation": 1.5, "jitter": 0, "shadow": (0.80, 0.95),
        "blur": (0.6, 1.0), "noise": (2, 5), "jpeg": (80, 92), "bg": (200, 235),
    },
    "heavy": {
        "pad": True, "rotation": 4.0, "jitter": 35, "shadow": (0.55, 0.80),
        "blur": (1.0, 1.6), "noise": (5, 10), "jpeg": (45, 70), "bg": (70, 140),
    },
}


def add_shadow(img, rng, low, high):
    h, w = img.shape
    angle = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = (xx - w / 2) * np.cos(angle) + (yy - h / 2) * np.sin(angle)
    proj = (proj - proj.min()) / (proj.max() - proj.min())
    strength = rng.uniform(low, high)
    factor = strength + (1.0 - strength) * proj
    return np.clip(img.astype(np.float32) * factor, 0, 255)


def augment(img, rng, severity):
    cfg = SEVERITY[severity]
    h, w = img.shape
    bg = int(rng.integers(cfg["bg"][0], cfg["bg"][1]))

    if cfg["pad"]:
        canvas = np.full((h + 2 * PAD, w + 2 * PAD), bg, dtype=np.uint8)
        canvas[PAD:PAD + h, PAD:PAD + w] = img
    else:
        canvas = img.copy()
    ch, cw = canvas.shape

    angle = rng.uniform(-cfg["rotation"], cfg["rotation"])
    rot = cv2.getRotationMatrix2D((cw / 2, ch / 2), angle, 1.0)
    canvas = cv2.warpAffine(canvas, rot, (cw, ch), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=bg)

    if cfg["jitter"] > 0:
        j = cfg["jitter"]
        src = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
        dst = src + rng.uniform(-j, j, size=(4, 2)).astype(np.float32)
        persp = cv2.getPerspectiveTransform(src, dst)
        canvas = cv2.warpPerspective(canvas, persp, (cw, ch), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=bg)

    out = add_shadow(canvas, rng, *cfg["shadow"])
    out = out * rng.uniform(0.9, 1.05) + rng.uniform(-10, 8)

    sigma = rng.uniform(*cfg["blur"])
    out = cv2.GaussianBlur(np.clip(out, 0, 255).astype(np.uint8), (0, 0), sigma)

    noise = rng.normal(0, rng.uniform(*cfg["noise"]), out.shape)
    out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    quality = int(rng.integers(cfg["jpeg"][0], cfg["jpeg"][1] + 1))
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE), round(angle, 2), quality


def main():
    rng = np.random.default_rng(SEED)
    total = 0
    for name in sorted(os.listdir(OUT_DIR)):
        folder = os.path.join(OUT_DIR, name)
        clean_dir = os.path.join(folder, "clean")
        if not os.path.isdir(clean_dir):
            continue
        scans_dir = os.path.join(folder, "scans")
        os.makedirs(scans_dir, exist_ok=True)

        rows = []
        for fname in sorted(os.listdir(clean_dir)):
            if not fname.endswith(".png"):
                continue
            img = cv2.imread(os.path.join(clean_dir, fname), cv2.IMREAD_GRAYSCALE)
            for severity in SEVERITY:
                scan, angle, quality = augment(img, rng, severity)
                out_name = fname.replace(".png", f"_{severity}.jpg")
                cv2.imwrite(os.path.join(scans_dir, out_name), scan)
                rows.append({
                    "scan_file": out_name,
                    "source_file": fname,
                    "severity": severity,
                    "rotation_deg": angle,
                    "jpeg_quality": quality,
                })
                total += 1
        pd.DataFrame(rows).to_csv(os.path.join(folder, "scan_index.csv"), index=False)
        print(name, "| scans:", len(rows), "| saved to", scans_dir)
    print("total scans:", total)


if __name__ == "__main__":
    main()