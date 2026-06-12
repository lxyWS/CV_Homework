"""Plot training curves from local wandb offline run — no upload needed.

Parses loss / lr from output.log (tqdm lines) and plots stage-1 vs stage-2
curves. Falls back to wandb Api if the run has been synced.

Usage:
  py wandb_plot.py                          # auto-find latest run
  py wandb_plot.py -r wandb/offline-run-xxx # specify a run
"""

import argparse
import json
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------

def find_latest_run() -> Path | None:
    wandb_dir = Path("wandb")
    if not wandb_dir.is_dir():
        return None
    runs = sorted(wandb_dir.glob("offline-run-*"), key=lambda p: p.stat().st_mtime)
    return runs[-1] if runs else None


def parse_output_log(run_dir: Path) -> dict[str, list[dict]]:
    """Extract loss / lr from tqdm lines in output.log.

    Returns {"stage1": [{step, loss, lr}, ...], "stage2": [...]}
    """
    log_path = run_dir / "files" / "output.log"
    if not log_path.exists():
        return {}

    # pattern: "500/1000 [... loss=0.00578, lr=0.001]"
    pat = re.compile(
        r"(\d+)/(\d+)\s+\[.*?loss=([\d.eE+-]+)(?:.*?lr=([\d.eE+-]+))?"
    )

    stage1, stage2 = [], []
    seen = set()

    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            current = int(m.group(1))
            total = int(m.group(2))
            loss = float(m.group(3)) if m.group(3) else None
            lr_raw = m.group(4)
            lr = float(lr_raw) if lr_raw and lr_raw != "0" else (
                0.0 if lr_raw == "0" else None
            )

            key = (current, total)
            if key in seen:
                continue
            seen.add(key)

            if loss is None:
                continue
            entry = {"step": current, "loss": loss, "lr": lr}
            if total == 1000:
                stage1.append(entry)
            else:
                stage2.append(entry)

    stage1.sort(key=lambda x: x["step"])
    stage2.sort(key=lambda x: x["step"])
    return {"stage1": stage1, "stage2": stage2}


def read_wandb_summary(run_dir: Path) -> dict:
    summary_path = run_dir / "files" / "wandb-summary.json"
    if summary_path.exists():
        with open(summary_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_curves(data: dict, output: str = "training_curves.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stage1 = data.get("stage1", [])
    stage2 = data.get("stage2", [])

    if not stage1 and not stage2:
        print("No loss data found in output.log.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    (ax_loss1, ax_lr1), (ax_loss2, ax_lr2) = axes

    # -- Stage 1: Textual Inversion --
    if stage1:
        steps1 = [r["step"] for r in stage1]
        losses1 = [r["loss"] for r in stage1]
        lrs1 = [r["lr"] for r in stage1]

        ax_loss1.plot(steps1, losses1, "o-", color="#1f77b4", markersize=6, linewidth=1.5)
        ax_loss1.set_ylabel("Loss", fontsize=11)
        ax_loss1.set_title("Stage 1 — Textual Inversion", fontsize=12, fontweight="bold")
        ax_loss1.grid(True, alpha=0.3)
        for x, y in zip(steps1, losses1):
            if y is not None:
                ax_loss1.annotate(f"{y:.4f}", (x, y), textcoords="offset points",
                                  xytext=(0, 10), fontsize=8, ha="center")

        ax_lr1.plot(steps1, lrs1, "s-", color="#ff7f0e", markersize=5, linewidth=1.2)
        ax_lr1.set_ylabel("Learning Rate", fontsize=11)
        ax_lr1.grid(True, alpha=0.3)
    else:
        for ax in [ax_loss1, ax_lr1]:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title("Stage 1 — Textual Inversion")

    # -- Stage 2: LoRA Tuning --
    if stage2:
        steps2 = [r["step"] for r in stage2]
        losses2 = [r["loss"] for r in stage2]
        lrs2 = [r["lr"] for r in stage2]

        ax_loss2.plot(steps2, losses2, "o-", color="#2ca02c", markersize=6, linewidth=1.5)
        ax_loss2.set_xlabel("Training Steps", fontsize=11)
        ax_loss2.set_ylabel("Loss", fontsize=11)
        ax_loss2.set_title("Stage 2 — LoRA Tuning", fontsize=12, fontweight="bold")
        ax_loss2.grid(True, alpha=0.3)
        for x, y in zip(steps2, losses2):
            if y is not None:
                ax_loss2.annotate(f"{y:.4f}", (x, y), textcoords="offset points",
                                  xytext=(0, 10), fontsize=8, ha="center")

        ax_lr2.plot(steps2, lrs2, "s-", color="#d62728", markersize=5, linewidth=1.2)
        ax_lr2.set_xlabel("Training Steps", fontsize=11)
        ax_lr2.set_ylabel("Learning Rate", fontsize=11)
        ax_lr2.grid(True, alpha=0.3)
    else:
        for ax in [ax_loss2, ax_lr2]:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)

    fig.suptitle("Training Curves (from local wandb logs)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to: {output}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--run", type=str, default=None,
                        help="Path to wandb run directory (auto-detect if omitted)")
    parser.add_argument("-o", "--output", type=str, default="training_curves.png")
    args = parser.parse_args()

    run_dir = Path(args.run) if args.run else find_latest_run()
    if run_dir is None:
        print("No wandb run found. Run training first with WANDB_MODE=offline.")
        return
    if not run_dir.is_dir():
        print(f"Run directory not found: {run_dir}")
        return

    print(f"Reading: {run_dir}")

    data = parse_output_log(run_dir)

    s1 = data.get("stage1", [])
    s2 = data.get("stage2", [])
    print(f"  Stage 1 (inversion): {len(s1)} data points")
    for r in s1:
        print(f"    step {r['step']:>5}: loss={r['loss']}, lr={r['lr']}")
    print(f"  Stage 2 (tuning):    {len(s2)} data points")
    for r in s2:
        print(f"    step {r['step']:>5}: loss={r['loss']}, lr={r['lr']}")

    summary = read_wandb_summary(run_dir)
    if summary:
        align = {k: v for k, v in summary.items()
                 if "alignment" in k and not k.endswith("_all")}
        if align:
            print(f"  Alignment scores: {align}")

    plot_curves(data, args.output)


if __name__ == "__main__":
    main()
