"""
Evaluate intermediate LoRA checkpoints and plot metric-vs-step curves.

Usage:
  py eval_checkpoints.py -c ./outputs/model11_waifu_object -r ./data/my_dataset
"""

import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "D:\\HuggingFace_Cache"

import argparse
import json
import re
from pathlib import Path

import torch
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm

from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from lora_diffusion import patch_pipe

from eval_image import (
    laplacian_sharpness,
    image_entropy,
    rms_contrast,
    color_richness,
    edge_density,
    clip_fidelity_with_ref,
)

PROMPTS = [
    "1girl, <my_concept1> <my_concept2>, masterpiece, best quality",
    "1girl, <my_concept1> <my_concept2>, smile, masterpiece, best quality, detailed eyes",
    "1girl, <my_concept1> <my_concept2>, standing, garden, masterpiece, best quality",
    "1girl, <my_concept1> <my_concept2>, sitting, chair, masterpiece, best quality",
    "1girl, <my_concept1> <my_concept2>, close-up, masterpiece, best quality, intricate details",
]

NEGATIVE_PROMPT = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, "
    "extra digit, fewer digits, cropped, worst quality, low quality, "
    "normal quality, jpeg artifacts, signature, watermark, blurry, ugly, deformed"
)

METRIC_FUNCS = [
    ("sharpness", laplacian_sharpness),
    ("entropy", image_entropy),
    ("rms_contrast", rms_contrast),
    ("color_richness", color_richness),
    ("edge_density", edge_density),
]


def parse_step(filename: str) -> int:
    """Extract step number from filename: step_500.safetensors -> 500"""
    m = re.search(r"step_(\d+)", filename)
    return int(m.group(1)) if m else -1


def discover_checkpoints(ckpt_dir: Path) -> list[tuple[int, Path]]:
    """Return sorted list of (step, path) for tuning checkpoints."""
    ckpts = []
    for p in ckpt_dir.glob("step_*.safetensors"):
        s = parse_step(p.name)
        if "inv" not in p.stem and s > 0:
            ckpts.append((s, p))
    ckpts.sort(key=lambda x: x[0])

    final = ckpt_dir / "final_lora.safetensors"
    if final.exists():
        max_step = ckpts[-1][0] + 500 if ckpts else 2000
        ckpts.append((max_step, final))

    return ckpts


def generate_images(pipe, prompts: list[str], output_dir: Path, seed: int = 42):
    """Generate one image per prompt and save to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator("cuda").manual_seed(seed)

    for i, prompt in enumerate(prompts):
        image = pipe(
            prompt,
            negative_prompt=NEGATIVE_PROMPT,
            num_inference_steps=40,
            guidance_scale=7.5,
            generator=generator,
        ).images[0]
        image.save(output_dir / f"gen_{i + 1:02d}.png")


def evaluate_images(img_dir: Path, ref_dir: str | None) -> dict:
    """Run all metrics on images in a directory. Returns summary dict."""
    img_paths = sorted(
        p for p in img_dir.glob("*.*")
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
    )
    images_bgr = []
    for p in img_paths:
        img = cv2.imread(str(p))
        if img is not None:
            images_bgr.append(img)

    if not images_bgr:
        return {}

    summary = {}
    for key, func in METRIC_FUNCS:
        vals = [func(img) for img in images_bgr]
        summary[f"{key}_mean"] = round(float(np.mean(vals)), 4)

    if ref_dir:
        summary["clip_fidelity_mean"] = round(clip_fidelity_with_ref(img_dir, ref_dir), 4)

    return summary


def plot_curves(results: list[dict], output_path: str):
    """Plot per-metric curves over training steps."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not installed, skipping plot. pip install matplotlib")
        return

    steps = [r["step"] for r in results]
    metric_keys = [k for k in results[0] if k not in ("step", "ckpt_name")]

    fig, axes = plt.subplots(len(metric_keys), 1, figsize=(10, 2.5 * len(metric_keys)), sharex=True)
    if len(metric_keys) == 1:
        axes = [axes]

    for ax, key in zip(axes, metric_keys):
        values = [r[key] for r in results]
        ax.plot(steps, values, "o-", markersize=6, linewidth=1.5)
        ax.set_ylabel(key.replace("_mean", "").replace("_", " ").title())
        ax.grid(True, alpha=0.3)
        for x, y in zip(steps, values):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8),
                        fontsize=7, ha="center")

    axes[-1].set_xlabel("Training Steps")
    fig.suptitle("Metrics vs Training Steps", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--checkpoints", type=str, required=True,
                        help="Directory containing step_*.safetensors checkpoints")
    parser.add_argument("-m", "--model", type=str, default="hakurei/waifu-diffusion",
                        help="Base model ID")
    parser.add_argument("-r", "--ref", type=str, default=None,
                        help="Training dataset directory (for CLIP fidelity)")
    parser.add_argument("--workdir", type=str, default="./temp_checkpoint_eval",
                        help="Working directory for generated images")
    parser.add_argument("-o", "--output", type=str, default="checkpoint_eval.json",
                        help="Output JSON file")
    parser.add_argument("--plot", type=str, default="checkpoint_curves.png",
                        help="Output plot file")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoints)
    if not ckpt_dir.is_dir():
        raise NotADirectoryError(str(ckpt_dir))

    checkpoints = discover_checkpoints(ckpt_dir)
    if not checkpoints:
        print(f"No step_*.safetensors checkpoints found in {ckpt_dir}")
        return

    print(f"Found {len(checkpoints)} checkpoints:")
    for step, path in checkpoints:
        print(f"  step {step:>5}  ->  {path.name}")

    workdir = Path(args.workdir)

    # Load base model once
    print(f"\nLoading base model: {args.model}")
    pipe = StableDiffusionPipeline.from_pretrained(
        args.model, torch_dtype=torch.float16, safety_checker=None
    ).to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    results = []

    for step, ckpt_path in tqdm(checkpoints, desc="Evaluating checkpoints"):
        name = ckpt_path.stem
        print(f"\n{'=' * 50}")
        print(f"Step {step}: {name}")
        print(f"{'=' * 50}")

        # Patch and generate
        gen_dir = workdir / f"step_{step}"
        patch_pipe(pipe, str(ckpt_path), patch_text=True, patch_ti=True, patch_unet=True)
        print(f"  Generating {len(PROMPTS)} images...")
        generate_images(pipe, PROMPTS, gen_dir, seed=args.seed)

        # Evaluate
        print(f"  Computing metrics...")
        summary = evaluate_images(gen_dir, args.ref)
        summary["step"] = step
        summary["ckpt_name"] = name
        results.append(summary)

        for k, v in summary.items():
            if k not in ("step", "ckpt_name"):
                print(f"    {k}: {v}")

    # Save JSON
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {args.output}")

    # Plot
    if len(results) >= 2:
        plot_curves(results, args.plot)

    # Print summary table
    print(f"\n{'=' * 70}")
    header = f"{'Step':<8}" + "".join(
        f"{k.replace('_mean', ''):>14}" for k in results[0] if k not in ("step", "ckpt_name"))
    print(header)
    print("-" * 70)
    metric_keys = [k for k in results[0] if k not in ("step", "ckpt_name")]
    for r in results:
        row = f"{r['step']:<8}"
        for k in metric_keys:
            row += f"{r[k]:>14.4f}"
        print(row)
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
