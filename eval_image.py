"""
Image quality evaluation for LoRA-generated images.
All no-reference metrics, self-contained — no model downloads, no network.

Metrics:
  - Sharpness        (Laplacian variance, higher = clearer)
  - Entropy          (pixel information content, higher = richer details)
  - RMS Contrast     (dynamic range, higher = more contrast)
  - Color Richness   (saturation spread, higher = more vibrant)
  - Edge Density     (Canny edge ratio, higher = more detail lines)
  - Fidelity         (SSIM vs training set, higher = more similar, optional)
"""

import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "D:\\HuggingFace_Cache"

import argparse
import json
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
from skimage.color import rgb2gray
from skimage.feature import canny
from skimage.metrics import structural_similarity as ssim


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def laplacian_sharpness(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def image_entropy(img_bgr: np.ndarray) -> float:
    """Shannon entropy of grayscale histogram. Higher = more information."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist = hist / hist.sum()
    hist = hist[hist > 0]  # skip zero bins
    return float(-(hist * np.log2(hist)).sum())


def rms_contrast(img_bgr: np.ndarray) -> float:
    """RMS contrast = std of pixel intensities. Higher = more dynamic range."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    return float(np.std(gray))


def color_richness(img_bgr: np.ndarray) -> float:
    """Std of saturation channel. Higher = more vibrant colours."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return float(np.std(hsv[:, :, 1]))


def edge_density(img_bgr: np.ndarray) -> float:
    """Ratio of Canny edge pixels. Higher = more detail/lines."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = canny(gray, sigma=2.0)
    return float(edges.mean())


def pairwise_ssim_with_ref(generated_dir: Path, ref_dir: str, max_pairs: int = 20) -> float:
    """Mean SSIM over random generated-ref pairs. Higher = more similar to training set."""
    gen_paths = [p for p in sorted(generated_dir.glob("*.*"))
                 if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
    ref_paths = [p for p in sorted(Path(ref_dir).glob("*.*"))
                 if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
    if not gen_paths or not ref_paths:
        return -1.0

    rng = np.random.RandomState(42)
    n = min(max_pairs, len(gen_paths), len(ref_paths))
    gen_sample = rng.choice(gen_paths, n, replace=False)
    ref_sample = rng.choice(ref_paths, n, replace=False)

    scores = []
    for gp, rp in zip(gen_sample, ref_sample):
        g = rgb2gray(np.array(Image.open(gp).convert("RGB").resize((256, 256))))
        r = rgb2gray(np.array(Image.open(rp).convert("RGB").resize((256, 256))))
        scores.append(ssim(g, r, data_range=1.0))
    return float(np.mean(scores))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--images", type=str, required=True, help="Directory of generated images")
    parser.add_argument("-r", "--ref", type=str, default=None, help="Training dataset directory (for SSIM fidelity)")
    parser.add_argument("-o", "--output", type=str, default="eval_report.json")
    args = parser.parse_args()

    img_dir = Path(args.images)
    img_paths = sorted(img_dir.glob("*.*"))
    images_bgr, valid_paths = [], []
    for p in img_paths:
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            img = cv2.imread(str(p))
            if img is not None:
                images_bgr.append(img)
                valid_paths.append(p)
    print(f"Loaded {len(images_bgr)} images.")

    results = {"per_image": [], "summary": {}}

    metric_funcs = [
        ("sharpness", "Sharpness (Laplacian var, higher=clearer)", laplacian_sharpness),
        ("entropy", "Entropy (info content, higher=richer)", image_entropy),
        ("rms_contrast", "RMS Contrast (higher=more dynamic range)", rms_contrast),
        ("color_richness", "Color richness (higher=more vibrant)", color_richness),
        ("edge_density", "Edge density (higher=more detail)", edge_density),
    ]

    for idx, (key, desc, func) in enumerate(metric_funcs, 1):
        print(f"[{idx}/5] {desc}...")
        values = [func(img) for img in tqdm(images_bgr)]
        results["summary"][f"{key}_mean"] = round(float(np.mean(values)), 4)

    # Fidelity (optional, requires --ref)
    if args.ref:
        print("[6/6] Fidelity (SSIM to training set)...")
        fid = pairwise_ssim_with_ref(img_dir, args.ref)
        results["summary"]["ssim_fidelity_mean"] = round(fid, 4)
    else:
        print("[6/6] Skipping fidelity (no --ref)")

    # Recompute per-image data for the JSON
    sharpness_vals = [laplacian_sharpness(img) for img in images_bgr]
    entropy_vals = [image_entropy(img) for img in images_bgr]
    contrast_vals = [rms_contrast(img) for img in images_bgr]
    color_vals = [color_richness(img) for img in images_bgr]
    edge_vals = [edge_density(img) for img in images_bgr]

    for i, p in enumerate(valid_paths):
        results["per_image"].append({
            "image": str(p.name),
            "sharpness": round(sharpness_vals[i], 2),
            "entropy": round(entropy_vals[i], 4),
            "rms_contrast": round(contrast_vals[i], 2),
            "color_richness": round(color_vals[i], 2),
            "edge_density": round(edge_vals[i], 5),
        })

    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    for k, v in results["summary"].items():
        print(f"  {k}: {v}")
    print("=" * 50)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()
