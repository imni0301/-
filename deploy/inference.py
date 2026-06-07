from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from models.experimental import attempt_load
from utils.augmentations import letterbox
from utils.general import check_img_size, non_max_suppression, scale_coords
from utils.torch_utils import select_device

_PALETTE = [
    (255, 56, 56),
    (255, 157, 151),
    (255, 112, 31),
    (255, 178, 29),
    (207, 210, 49),
    (72, 249, 10),
    (146, 204, 23),
    (61, 219, 134),
    (26, 147, 52),
    (0, 212, 187),
]


def validate_weights_path(weights_path: str | Path) -> Path:
    path = Path(weights_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"weights file not found: {path}")
    if path.is_dir():
        raise ValueError("\u8bf7\u9009\u62e9 .pt \u6743\u91cd\u6587\u4ef6\u800c\u4e0d\u662f\u6587\u4ef6\u5939")
    if path.suffix.lower() != ".pt":
        raise ValueError(f"weights file must end with .pt: {path}")
    return path


def find_best_pt_candidates(project_root: Path | None = None) -> list[Path]:
    root = (project_root or ROOT).resolve()
    seen: set[Path] = set()
    candidates: list[Path] = []

    def add_candidate(path: Path) -> None:
        resolved = path.expanduser().resolve()
        if resolved.is_file() and resolved.suffix.lower() == ".pt" and resolved not in seen:
            seen.add(resolved)
            candidates.append(resolved)

    env_path = os.getenv("BEST_PT_PATH")
    if env_path:
        add_candidate(Path(env_path))

    fixed_candidates = [root / "best.pt", root / "weights" / "best.pt"]
    for candidate in fixed_candidates:
        add_candidate(candidate)

    search_dirs = [root / "runs" / "train", root / "runs" / "detect"]
    for search_dir in search_dirs:
        if search_dir.exists():
            for path in search_dir.rglob("best.pt"):
                add_candidate(path)

    if not candidates:
        for path in root.rglob("best.pt"):
            add_candidate(path)

    candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return candidates


def find_best_pt(project_root: Path | None = None) -> Path | None:
    candidates = find_best_pt_candidates(project_root=project_root)
    return candidates[0] if candidates else None


def find_latest_results_csv(project_root: Path | None = None) -> Path | None:
    root = (project_root or ROOT).resolve()
    train_dir = root / "runs" / "train"
    candidates = list(train_dir.rglob("results.csv")) if train_dir.exists() else []
    if not candidates:
        candidates = list(root.rglob("results.csv"))
    candidates = [p for p in candidates if p.is_file()]
    if not candidates:
        return None
    return max(candidates, key=lambda x: x.stat().st_mtime)


def _pick_metric(row: dict[str, str], aliases: tuple[str, ...]) -> float | None:
    normalized = {k.strip().lower(): v for k, v in row.items()}
    for alias in aliases:
        key_token = alias.strip().lower()
        for key, value in normalized.items():
            if key == key_token or key_token in key:
                try:
                    return float(str(value).strip())
                except (TypeError, ValueError):
                    continue
    return None


def load_training_metrics(results_csv_path: str | Path | None = None) -> dict[str, float | str | None]:
    path = Path(results_csv_path).expanduser().resolve() if results_csv_path else find_latest_results_csv()
    metrics: dict[str, float | str | None] = {
        "source_file": str(path) if path else None,
        "precision": None,
        "recall": None,
        "map50": None,
    }
    if path is None or not path.is_file():
        return metrics

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        return metrics

    last = rows[-1]
    metrics["precision"] = _pick_metric(last, ("metrics/precision", "precision"))
    metrics["recall"] = _pick_metric(last, ("metrics/recall", "recall"))
    metrics["map50"] = _pick_metric(last, ("metrics/mAP_0.5", "map@0.5", "map_0.5"))
    return metrics


def _color_for_class(class_id: int) -> tuple[int, int, int]:
    return _PALETTE[class_id % len(_PALETTE)]


def _draw_detections(
    image_rgb: np.ndarray,
    detections: list[dict[str, Any]],
    show_label: bool = True,
    show_conf: bool = True,
) -> np.ndarray:
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, w - 1), min(y2, h - 1)

        color = _color_for_class(det["class_id"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness=2, lineType=cv2.LINE_AA)

        label = ""
        if show_label:
            label = det["class_name"]
            if show_conf:
                label = f'{label} {det["confidence"]:.2f}'
        elif show_conf:
            label = f'{det["confidence"]:.2f}'

        if label:
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            text_top = max(y1 - th - baseline - 4, 0)
            text_bottom = min(text_top + th + baseline + 4, h - 1)
            text_right = min(x1 + tw + 6, w - 1)

            cv2.rectangle(canvas, (x1, text_top), (text_right, text_bottom), color, thickness=-1)
            cv2.putText(
                canvas,
                label,
                (x1 + 3, min(text_bottom - baseline - 1, h - 1)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                thickness=1,
                lineType=cv2.LINE_AA,
            )

    return canvas


class YOLOInference:
    def __init__(self, weights_path: str | Path, device: str = "", use_half: bool = False) -> None:
        self.weights_path = validate_weights_path(weights_path)
        self.model_name = self.weights_path.stem

        self.device = select_device(device)
        self.model = attempt_load(str(self.weights_path), map_location=self.device)
        self.model.eval()

        self.stride = int(self.model.stride.max())
        self.names = self.model.module.names if hasattr(self.model, "module") else self.model.names
        self.use_half = use_half and self.device.type != "cpu"
        if self.use_half:
            self.model.half()

    @torch.no_grad()
    def predict(
        self,
        image_rgb: np.ndarray,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        imgsz: int = 640,
        max_det: int = 1000,
        show_label: bool = True,
        show_conf: bool = True,
        return_meta: bool = False,
    ) -> tuple[np.ndarray, list[dict[str, Any]]] | tuple[np.ndarray, list[dict[str, Any]], dict[str, float]]:
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("input image must be HxWx3 RGB")

        im0 = np.ascontiguousarray(image_rgb.copy())
        imgsz = check_img_size(imgsz, s=self.stride)

        img = letterbox(im0, new_shape=imgsz, stride=self.stride, auto=True)[0]
        img = img.transpose((2, 0, 1))
        img = np.ascontiguousarray(img)

        tensor = torch.from_numpy(img).to(self.device)
        tensor = tensor.half() if self.use_half else tensor.float()
        tensor /= 255.0
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)

        t_start = time.perf_counter()
        pred = self.model(tensor, augment=False, visualize=False)[0]
        pred = non_max_suppression(
            pred,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            classes=None,
            agnostic=False,
            max_det=max_det,
        )
        inference_time_s = max(time.perf_counter() - t_start, 1e-9)

        detections: list[dict[str, Any]] = []
        for det in pred:
            if not len(det):
                continue

            det[:, :4] = scale_coords(tensor.shape[2:], det[:, :4], im0.shape).round()
            for *xyxy, conf, cls in det.cpu().tolist():
                class_id = int(cls)
                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": str(self.names[class_id]),
                        "confidence": float(conf),
                        "bbox": [int(x) for x in xyxy],
                    }
                )

        detections.sort(key=lambda x: x["confidence"], reverse=True)
        rendered = _draw_detections(im0, detections, show_label=show_label, show_conf=show_conf)
        if return_meta:
            return rendered, detections, {"inference_time_s": inference_time_s, "fps": 1.0 / inference_time_s}
        return rendered, detections
