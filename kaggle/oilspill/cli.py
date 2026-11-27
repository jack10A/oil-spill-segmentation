"""Command-line entry points (also usable inside the Kaggle notebook)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List

from .artifacts import build_summary
from .config import ALL_EXPERIMENTS, MANDATORY_EXPERIMENTS, get_device, get_experiment, seed_everything
from .data import prepare_data
from .evaluation import evaluate_all, evaluate_experiment
from .train import train_experiment


def _experiment_list(value: str) -> List[str]:
    names = [v.strip() for v in value.split(",") if v.strip()]
    unknown = [n for n in names if n not in ALL_EXPERIMENTS]
    if unknown:
        raise ValueError(f"Unknown experiments: {unknown}. Choose from {ALL_EXPERIMENTS}")
    return names


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data-root", default="/kaggle/input/oil-spill", help="Dataset root (auto-detected)")
    p.add_argument("--output-dir", default="/kaggle/working/oilspill_runs", help="Artifact directory")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-amp", action="store_true")


def _add_train_overrides(p: argparse.ArgumentParser) -> None:
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--crop-size", type=int, default=None)
    p.add_argument("--samples-per-epoch", type=int, default=None)


def _overrides(args) -> dict:
    return {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "crop_size": args.crop_size,
        "samples_per_epoch": args.samples_per_epoch,
        "amp": False if args.no_amp else None,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Oil-spill semantic segmentation (Assignment 2)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prepare = sub.add_parser("prepare", help="Scan masks, build split and class weights")
    _add_common(p_prepare)
    p_prepare.add_argument("--force", action="store_true")
    p_prepare.add_argument("--sample-images", type=int, default=120)

    p_train = sub.add_parser("train", help="Train one experiment")
    _add_common(p_train)
    _add_train_overrides(p_train)
    p_train.add_argument("--experiment", required=True, choices=ALL_EXPERIMENTS)
    p_train.add_argument("--max-hours", type=float, default=0.0)
    p_train.add_argument("--no-resume", action="store_true")
    p_train.add_argument("--force", action="store_true")
    p_train.add_argument("--evaluate", action="store_true")

    p_eval = sub.add_parser("evaluate", help="Evaluate checkpoint(s) on the official test set")
    _add_common(p_eval)
    p_eval.add_argument("--experiment", action="append", default=None)
    p_eval.add_argument("--checkpoint", default=None)

    p_all = sub.add_parser("all", help="Train all selected experiments, then evaluate")
    _add_common(p_all)
    _add_train_overrides(p_all)
    p_all.add_argument("--experiments", default=",".join(MANDATORY_EXPERIMENTS))
    p_all.add_argument("--max-hours", type=float, default=10.0)
    p_all.add_argument("--no-resume", action="store_true")
    p_all.add_argument("--no-evaluate", action="store_true")

    p_sum = sub.add_parser("summary", help="Rebuild summary tables")
    _add_common(p_sum)

    args = parser.parse_args(argv)
    if args.num_workers < 0:
        raise ValueError("num-workers must be >= 0")
    output_dir = Path(args.output_dir)
    device = get_device()
    seed_everything(args.seed)

    if args.command == "summary":
        df = build_summary(output_dir)
        print(df.to_string(index=False) if not df.empty else "No experiments found")
        return 0

    bundle = prepare_data(
        args.data_root,
        output_dir,
        val_fraction=args.val_fraction,
        seed=args.seed,
        force=getattr(args, "force", False) if args.command == "prepare" else False,
        sample_images=getattr(args, "sample_images", 120),
    )

    if args.command == "prepare":
        return 0

    if args.command == "train":
        exp = get_experiment(args.experiment, _overrides(args))
        print(f"Device: {device}; output: {output_dir}")
        train_experiment(
            exp,
            bundle,
            output_dir,
            device=device,
            max_hours=args.max_hours,
            resume=not args.no_resume,
            force=args.force,
        )
        if args.evaluate:
            evaluate_experiment(args.experiment, bundle, output_dir, device=device)
            build_summary(output_dir)
        return 0

    if args.command == "evaluate":
        names = args.experiment or MANDATORY_EXPERIMENTS
        if args.checkpoint and len(names) != 1:
            raise ValueError("--checkpoint can only be used with a single --experiment")
        if args.checkpoint:
            evaluate_experiment(names[0], bundle, output_dir, device=device, checkpoint=args.checkpoint)
        else:
            evaluate_all(names, bundle, output_dir, device=device)
        build_summary(output_dir)
        return 0

    if args.command == "all":
        names = _experiment_list(args.experiments)
        overrides = _overrides(args)
        print(f"Device: {device}; output: {output_dir}; experiments: {names}")
        global_deadline = time.time() + float(args.max_hours) * 3600.0 if args.max_hours > 0 else None
        for name in names:
            if global_deadline is not None:
                remaining_h = (global_deadline - time.time()) / 3600.0
                if remaining_h <= 0.1:
                    print(f"[{name}] skipped: less than 6 minutes of the time budget remain")
                    continue
            else:
                remaining_h = 0.0
            exp = get_experiment(name, overrides)
            train_experiment(
                exp,
                bundle,
                output_dir,
                device=device,
                max_hours=remaining_h,
                resume=not args.no_resume,
            )
        if not args.no_evaluate:
            evaluate_all(names, bundle, output_dir, device=device)
        build_summary(output_dir)
        print(f"Artifacts: {output_dir}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
