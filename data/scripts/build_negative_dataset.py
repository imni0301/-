#!/usr/bin/env python
# YOLOv5 by Ultralytics, GPL-3.0 license
"""
Build a YOLO-format dataset with background negative samples (empty labels).

Example:
python data/scripts/build_negative_dataset.py ^
  --src-root dataset ^
  --bg-root D:\\background_images ^
  --out-root dataset_bgmix ^
  --train-bg-ratio 0.3 ^
  --seed 42 ^
  --overwrite
"""

import argparse
import random
import shutil
from pathlib import Path


IMG_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".dng", ".webp", ".mpo"}


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMG_SUFFIXES


def list_images(root: Path):
    return sorted([p for p in root.rglob("*") if is_image_file(p)])


def ensure_split_dirs(root: Path, split: str):
    (root / split / "images").mkdir(parents=True, exist_ok=True)
    (root / split / "labels").mkdir(parents=True, exist_ok=True)


def copy_positive_split(src_root: Path, out_root: Path, split: str):
    src_img_root = src_root / split / "images"
    src_lb_root = src_root / split / "labels"
    dst_img_root = out_root / split / "images"
    dst_lb_root = out_root / split / "labels"

    if not src_img_root.exists():
        raise FileNotFoundError(f"Missing source image directory: {src_img_root}")
    if not src_lb_root.exists():
        raise FileNotFoundError(f"Missing source label directory: {src_lb_root}")

    img_files = list_images(src_img_root)
    for img_path in img_files:
        rel = img_path.relative_to(src_img_root)
        dst_img = dst_img_root / rel
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, dst_img)

        src_label = (src_lb_root / rel).with_suffix(".txt")
        dst_label = (dst_lb_root / rel).with_suffix(".txt")
        dst_label.parent.mkdir(parents=True, exist_ok=True)
        if src_label.exists():
            shutil.copy2(src_label, dst_label)
        else:
            dst_label.write_text("", encoding="utf-8")

    return len(img_files)


def resolve_bg_count(pos_count: int, ratio: float, max_count: int):
    count = int(round(pos_count * ratio))
    if max_count >= 0:
        count = min(count, max_count)
    return max(count, 0)


def add_background_samples(
    bg_pool,
    out_root: Path,
    split: str,
    num_to_add: int,
):
    dst_img_root = out_root / split / "images" / "bg_negative"
    dst_lb_root = out_root / split / "labels" / "bg_negative"
    dst_img_root.mkdir(parents=True, exist_ok=True)
    dst_lb_root.mkdir(parents=True, exist_ok=True)

    selected = bg_pool[:num_to_add]
    for idx, src_bg in enumerate(selected):
        ext = src_bg.suffix.lower()
        name = f"bg_{idx:06d}{ext}"
        dst_img = dst_img_root / name
        dst_label = dst_lb_root / f"bg_{idx:06d}.txt"
        shutil.copy2(src_bg, dst_img)
        dst_label.write_text("", encoding="utf-8")

    return selected


def parse_args():
    parser = argparse.ArgumentParser(description="Build NEU-DET + background negative dataset")
    parser.add_argument("--src-root", type=str, required=True, help="Source dataset root (contains train/ val/)")
    parser.add_argument("--bg-root", type=str, required=True, help="Background images root directory")
    parser.add_argument("--out-root", type=str, default="dataset_bgmix", help="Output mixed dataset root")
    parser.add_argument("--train-bg-ratio", type=float, default=0.3, help="Background ratio to train positives")
    parser.add_argument("--train-bg-max", type=int, default=-1, help="Max background count for train; -1 means no cap")
    parser.add_argument("--add-bg-to-val", action="store_true", help="Whether to add background images to val split")
    parser.add_argument("--val-bg-ratio", type=float, default=0.0, help="Background ratio to val positives")
    parser.add_argument("--val-bg-max", type=int, default=-1, help="Max background count for val; -1 means no cap")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--overwrite", action="store_true", help="Delete output root if exists")
    return parser.parse_args()


def main():
    args = parse_args()
    src_root = Path(args.src_root).resolve()
    bg_root = Path(args.bg_root).resolve()
    out_root = Path(args.out_root).resolve()

    if not src_root.exists():
        raise FileNotFoundError(f"Source root does not exist: {src_root}")
    if not bg_root.exists():
        raise FileNotFoundError(f"Background root does not exist: {bg_root}")

    if out_root.exists():
        if args.overwrite:
            shutil.rmtree(out_root)
        else:
            raise FileExistsError(f"Output root already exists: {out_root}. Use --overwrite to rebuild.")

    ensure_split_dirs(out_root, "train")
    ensure_split_dirs(out_root, "val")

    train_pos = copy_positive_split(src_root, out_root, "train")
    val_pos = copy_positive_split(src_root, out_root, "val")

    bg_images = list_images(bg_root)
    if not bg_images:
        raise RuntimeError(f"No background images found under: {bg_root}")

    random.seed(args.seed)
    random.shuffle(bg_images)

    train_bg_target = resolve_bg_count(train_pos, args.train_bg_ratio, args.train_bg_max)
    train_bg_target = min(train_bg_target, len(bg_images))
    train_selected = add_background_samples(bg_images, out_root, "train", train_bg_target)

    remaining = bg_images[train_bg_target:]
    val_selected = []
    if args.add_bg_to_val:
        val_bg_target = resolve_bg_count(val_pos, args.val_bg_ratio, args.val_bg_max)
        val_bg_target = min(val_bg_target, len(remaining))
        val_selected = add_background_samples(remaining, out_root, "val", val_bg_target)

    summary_lines = [
        f"src_root: {src_root}",
        f"bg_root: {bg_root}",
        f"out_root: {out_root}",
        f"train_positive_images: {train_pos}",
        f"val_positive_images: {val_pos}",
        f"train_background_images_added: {len(train_selected)}",
        f"val_background_images_added: {len(val_selected)}",
        f"train_bg_ratio_actual: {len(train_selected) / max(train_pos, 1):.4f}",
        f"val_bg_ratio_actual: {len(val_selected) / max(val_pos, 1):.4f}",
    ]
    summary_path = out_root / "bgmix_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("\n".join(summary_lines))
    print(f"summary_file: {summary_path}")


if __name__ == "__main__":
    main()
