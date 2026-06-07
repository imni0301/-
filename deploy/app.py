from __future__ import annotations

import io
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

try:
    import altair as alt
except Exception:
    alt = None

try:
    import yaml
except Exception:
    yaml = None

from inference import YOLOInference, find_best_pt_candidates, load_training_metrics, validate_weights_path

st.set_page_config(page_title="钢材表面缺陷检测系统", layout="wide")

IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]
APP_ROOT = Path(__file__).resolve().parents[1]
MODE_SINGLE = "单张图片检测"
MODE_MULTI = "多张图片检测"
MODE_DIR = "文件夹图片检测"


@st.cache_resource(show_spinner=False)
def load_model(weights_path: str, device: str, use_half: bool) -> YOLOInference:
    return YOLOInference(weights_path=validate_weights_path(weights_path), device=device, use_half=use_half)


def _init_state() -> None:
    defaults = {
        "results": [],
        "df_counts": pd.DataFrame(),
        "df_details": pd.DataFrame(),
        "df_summary": pd.DataFrame(),
        "last_error": "",
        "uploader_nonce": 0,
        "export_generated_at": "未生成",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _clear_results() -> None:
    st.session_state["results"] = []
    st.session_state["df_counts"] = pd.DataFrame()
    st.session_state["df_details"] = pd.DataFrame()
    st.session_state["df_summary"] = pd.DataFrame()
    st.session_state["last_error"] = ""
    st.session_state["uploader_nonce"] += 1


def _style_page() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(180deg,#f3f6fb 0%,#eef3fb 35%,#f7f9fc 100%); }
        .block-container { padding-top: 1.2rem; max-width: 1280px; }
        .hero-wrap {
          border:1px solid #dbe5f3; border-radius:16px; padding:24px;
          background: linear-gradient(120deg, rgba(30,64,175,.1), rgba(14,116,144,.06), rgba(255,255,255,.95));
          box-shadow: 0 8px 24px rgba(15,23,42,.08); margin-bottom: 12px;
        }
        .hero-title { text-align:center; font-size:2rem; font-weight:800; color:#0f172a; margin-bottom:8px; }
        .hero-subtitle { text-align:center; color:#475569; font-size:1rem; margin-bottom:10px; }
        .badge-row { display:flex; justify-content:center; gap:10px; flex-wrap:wrap; }
        .hero-badge { background:#eaf1ff; border:1px solid #c9ddff; color:#1e3a8a; border-radius:999px; padding:5px 12px; font-size:.85rem; font-weight:600; }
        .top-info-card { margin-top:10px; border:1px solid #e3e8f2; border-radius:12px; background:#fff; padding:12px 14px; color:#334155; }
        .metric-grid { display:grid; grid-template-columns: repeat(4,minmax(0,1fr)); gap:10px; margin:10px 0; }
        .metric-card { border:1px solid #dce4f0; border-radius:12px; background:#fff; padding:12px 14px; box-shadow: 0 4px 12px rgba(15,23,42,.06); }
        .metric-label { color:#64748b; font-size:.82rem; font-weight:600; margin-bottom:6px; }
        .metric-value { color:#0f172a; font-size:1.35rem; font-weight:800; line-height:1.1; }
        .section-title { font-size:1.15rem; font-weight:700; color:#0f172a; margin-bottom:8px; }
        .upload-tip,.muted-text,.trace-note { color:#64748b; font-size:.88rem; }
        .mini-meta { font-size:.9rem; color:#334155; margin-top:3px; }
        .summary-card { border:1px solid #dbe5f3; border-radius:12px; background:#f8fbff; padding:12px 14px; margin-bottom:10px; }
        section[data-testid="stSidebar"] .block-container { padding-top:1rem; }
        .side-group { margin:8px 0 4px 0; color:#0f172a; font-weight:700; font-size:.95rem; }
        .cuda-info { border:1px solid #d9e7ff; background:#eff6ff; color:#1d4ed8; border-radius:10px; padding:9px 10px; font-size:.86rem; margin-bottom:8px; }
        .eval-note { color:#475569; font-size:.92rem; line-height:1.5; margin-top:6px; }
        .stButton button[kind="primary"] { border-radius:12px !important; border:1px solid #dc2626 !important; background: linear-gradient(180deg,#ef4444 0%,#dc2626 100%) !important; color:white !important; font-weight:700 !important; }
        .stButton button[kind="secondary"], .stDownloadButton button { border-radius:12px !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _format_metric(value: Any, digits: int = 4) -> str:
    if isinstance(value, (float, int)):
        return f"{float(value):.{digits}f}"
    return "未解析到"


def _short_path(path: str | Path | None, max_len: int = 80) -> str:
    if not path:
        return "未解析到"
    text = str(path)
    return text if len(text) <= max_len else f"...{text[-(max_len - 3):]}"


def _render_hero() -> None:
    st.markdown(
        """
        <div class="hero-wrap">
          <div class="hero-title">基于深度学习的钢材表面缺陷检测系统</div>
          <div class="hero-subtitle">支持单图/批量/文件夹检测，包含统计分析、模型评估与结果导出</div>
          <div class="badge-row">
            <span class="hero-badge">多模式上传</span>
            <span class="hero-badge">缺陷统计分析</span>
            <span class="hero-badge">检测结果导出</span>
          </div>
          <div class="top-info-card">检测对象：钢材表面缺陷图像；输出内容：检测图、缺陷框、类别统计、检测明细与 CSV 导出。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_metric_cards(model_name: str, metrics: dict[str, Any]) -> None:
    st.markdown(
        f"""
        <div class="metric-grid">
          <div class="metric-card"><div class="metric-label">模型名称</div><div class="metric-value">{model_name}</div></div>
          <div class="metric-card"><div class="metric-label">mAP@0.5</div><div class="metric-value">{_format_metric(metrics.get("map50"), 4)}</div></div>
          <div class="metric-card"><div class="metric-label">Precision</div><div class="metric-value">{_format_metric(metrics.get("precision"), 4)}</div></div>
          <div class="metric-card"><div class="metric-label">Recall</div><div class="metric-value">{_format_metric(metrics.get("recall"), 4)}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")


def _read_uploaded_image(uploaded_file: Any) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(uploaded_file.getvalue())).convert("RGB"))


def _make_preview_image(uploaded_file: Any, max_size: tuple[int, int] = (320, 320)) -> np.ndarray:
    image = Image.open(io.BytesIO(uploaded_file.getvalue())).convert("RGB")
    resample = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
    image.thumbnail(max_size, resample=resample)
    return np.array(image)


def _render_uploader(mode: str, nonce: int):
    if mode == MODE_SINGLE:
        return st.file_uploader("上传单张钢材图片", type=IMAGE_TYPES, accept_multiple_files=False, key=f"single_uploader_{nonce}")
    if mode == MODE_MULTI:
        return st.file_uploader("上传多张钢材图片", type=IMAGE_TYPES, accept_multiple_files=True, key=f"multi_uploader_{nonce}")
    try:
        return st.file_uploader("上传图片文件夹（目录）", type=IMAGE_TYPES, accept_multiple_files="directory", key=f"dir_uploader_{nonce}")
    except Exception:
        st.warning("当前 Streamlit 版本暂不支持目录上传，已切换为多文件上传模式。")
        return st.file_uploader("上传文件夹中的多张图片", type=IMAGE_TYPES, accept_multiple_files=True, key=f"dir_uploader_fallback_{nonce}")


def _resolve_device(device_ui: str) -> tuple[str, bool, str]:
    if device_ui == "CPU":
        return "cpu", False, "CPU"
    if device_ui == "CUDA:0":
        return "0", True, "CUDA:0"
    if torch.cuda.is_available():
        return "0", True, "CUDA:0"
    return "cpu", False, "CPU"


def _read_yaml(path: Path) -> dict[str, Any]:
    if yaml is None or not path.exists() or not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _find_metric_col(columns: list[str], include: tuple[str, ...], exclude: tuple[str, ...] = ()) -> str | None:
    for col in columns:
        low = col.lower()
        if all(k in low for k in include) and not any(e in low for e in exclude):
            return col
    return None


@st.cache_data(show_spinner=False)
def _load_training_results_summary(results_csv_path: str | None) -> tuple[dict[str, Any], pd.DataFrame]:
    summary = {
        "final_precision": None,
        "final_recall": None,
        "final_map50": None,
        "final_map50_95": None,
        "final_epoch": None,
    }
    if not results_csv_path:
        return summary, pd.DataFrame()

    path = Path(results_csv_path)
    if not path.exists() or not path.is_file():
        return summary, pd.DataFrame()

    try:
        df = pd.read_csv(path)
    except Exception:
        return summary, pd.DataFrame()

    if df.empty:
        return summary, pd.DataFrame()

    cols = list(df.columns)
    c_p = _find_metric_col(cols, ("precision",))
    c_r = _find_metric_col(cols, ("recall",))
    c_m95 = _find_metric_col(cols, ("map", "0.5:0.95"))
    c_m50 = _find_metric_col(cols, ("map", "0.5"), exclude=("0.5:0.95",))
    c_e = _find_metric_col(cols, ("epoch",))
    last = df.iloc[-1]

    def pick(col: str | None) -> float | None:
        if col is None:
            return None
        try:
            return float(last[col])
        except Exception:
            return None

    summary["final_precision"] = pick(c_p)
    summary["final_recall"] = pick(c_r)
    summary["final_map50"] = pick(c_m50)
    summary["final_map50_95"] = pick(c_m95)
    summary["final_epoch"] = int(last[c_e]) if c_e and pd.notna(last[c_e]) else int(len(df) - 1)

    epoch_series = df[c_e] if c_e else pd.Series(np.arange(len(df)))
    curve_df = pd.DataFrame({"epoch": pd.to_numeric(epoch_series, errors="coerce")})
    if c_m50:
        curve_df["mAP@0.5"] = pd.to_numeric(df[c_m50], errors="coerce")
    if c_p:
        curve_df["Precision"] = pd.to_numeric(df[c_p], errors="coerce")
    if c_r:
        curve_df["Recall"] = pd.to_numeric(df[c_r], errors="coerce")
    return summary, curve_df.dropna(subset=["epoch"]).reset_index(drop=True)

def _resolve_file(path_like: str | Path | None) -> Path | None:
    if not path_like:
        return None
    try:
        p = Path(path_like).expanduser().resolve()
    except Exception:
        return None
    return p if p.exists() and p.is_file() else None


def _add_dir_unique(buf: list[Path], seen: set[str], path_like: Path | None) -> None:
    if path_like is None:
        return
    try:
        p = path_like.resolve()
    except Exception:
        return
    if not p.exists() or not p.is_dir():
        return
    key = str(p).lower()
    if key not in seen:
        seen.add(key)
        buf.append(p)


def _path_distance(a: Path, b: Path) -> int:
    ap = a.resolve().parts
    bp = b.resolve().parts
    i = 0
    size = min(len(ap), len(bp))
    while i < size and ap[i].lower() == bp[i].lower():
        i += 1
    return (len(ap) - i) + (len(bp) - i)


def _pick_latest(filename: str, roots: list[Path]) -> Path | None:
    matches: list[Path] = []
    for root in roots:
        try:
            matches.extend(p.resolve() for p in root.rglob(filename) if p.is_file())
        except Exception:
            continue
    return max(matches, key=lambda p: p.stat().st_mtime) if matches else None


def _pick_opt_yaml(roots: list[Path], results_csv: Path | None) -> Path | None:
    for root in roots:
        p = root / "opt.yaml"
        if p.exists() and p.is_file():
            return p.resolve()

    candidates: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        try:
            for p in root.rglob("opt.yaml"):
                if p.is_file():
                    rp = p.resolve()
                    key = str(rp).lower()
                    if key not in seen:
                        seen.add(key)
                        candidates.append(rp)
        except Exception:
            continue

    if not candidates:
        return None

    if results_csv is not None:
        src_dir = results_csv.parent.resolve()
        candidates.sort(key=lambda p: (_path_distance(p.parent, src_dir), -p.stat().st_mtime))
    else:
        candidates.sort(key=lambda p: -p.stat().st_mtime)
    return candidates[0]


@st.cache_data(show_spinner=False)
def _load_experiment_metadata(weights_path: str | None, metrics_source: str | None, deploy_device_label: str) -> dict[str, Any]:
    meta = {
        "数据集名称": "未解析到",
        "最优权重文件名": "未解析到",
        "指标来源文件": "未解析到",
        "输入尺寸": "未解析到",
        "训练轮次": "未解析到",
        "batch size": "未解析到",
        "训练设备": "未解析到",
        "部署设备": deploy_device_label,
        "超参数配置文件": "未解析到",
        "实验目录": "未解析到",
        "results_csv_path": None,
        "opt_yaml_path": None,
        "exp_dir_path": None,
        "解析状态": "未解析到完整实验文件",
    }

    weight_file = _resolve_file(weights_path)
    results_csv = _resolve_file(metrics_source)

    if weight_file is not None:
        meta["最优权重文件名"] = weight_file.name
    if results_csv is not None:
        meta["指标来源文件"] = results_csv.name
        meta["results_csv_path"] = str(results_csv)

    roots: list[Path] = []
    seen: set[str] = set()
    if results_csv is not None:
        _add_dir_unique(roots, seen, results_csv.parent)
        _add_dir_unique(roots, seen, results_csv.parent.parent)
    if weight_file is not None:
        _add_dir_unique(roots, seen, weight_file.parent)
        _add_dir_unique(roots, seen, weight_file.parent.parent)
        _add_dir_unique(roots, seen, weight_file.parent.parent.parent)

    _add_dir_unique(roots, seen, APP_ROOT)
    _add_dir_unique(roots, seen, APP_ROOT / "runs")
    _add_dir_unique(roots, seen, APP_ROOT / "runs" / "train")
    _add_dir_unique(roots, seen, Path.cwd())

    if results_csv is None:
        results_csv = _pick_latest("results.csv", roots)
        if results_csv is not None:
            meta["指标来源文件"] = results_csv.name
            meta["results_csv_path"] = str(results_csv)
            _add_dir_unique(roots, seen, results_csv.parent)
            _add_dir_unique(roots, seen, results_csv.parent.parent)

    opt_yaml = _pick_opt_yaml(roots, results_csv)
    if opt_yaml is not None:
        meta["opt_yaml_path"] = str(opt_yaml)

    exp_dir = None
    if results_csv is not None:
        exp_dir = results_csv.parent
    elif opt_yaml is not None:
        exp_dir = opt_yaml.parent
    elif weight_file is not None:
        exp_dir = weight_file.parent.parent if weight_file.parent.name.lower() == "weights" else weight_file.parent

    if exp_dir is not None and exp_dir.exists():
        meta["实验目录"] = str(exp_dir)
        meta["exp_dir_path"] = str(exp_dir)

    if opt_yaml is not None:
        opt = _read_yaml(opt_yaml)
        if opt:
            data_cfg = opt.get("data")
            if isinstance(data_cfg, str) and data_cfg.strip():
                meta["数据集名称"] = Path(data_cfg).stem

            imgsz = opt.get("imgsz", opt.get("img"))
            if imgsz is not None:
                meta["输入尺寸"] = str(imgsz)

            epochs = opt.get("epochs")
            if epochs is not None:
                meta["训练轮次"] = str(epochs)

            batch = opt.get("batch_size", opt.get("batch"))
            if batch is not None:
                meta["batch size"] = str(batch)

            device = opt.get("device")
            if device is not None:
                meta["训练设备"] = str(device)

            hyp = opt.get("hyp")
            if isinstance(hyp, str) and hyp.strip():
                meta["超参数配置文件"] = Path(hyp).name

    parsed_fields = ["数据集名称", "最优权重文件名", "指标来源文件", "输入尺寸", "训练轮次", "batch size", "训练设备", "实验目录"]
    parsed_count = sum(meta[k] != "未解析到" for k in parsed_fields)

    if meta["results_csv_path"] and not meta["opt_yaml_path"]:
        meta["解析状态"] = "已解析（缺少 opt.yaml）"
    elif parsed_count >= 7:
        meta["解析状态"] = "已解析（完整）"
    elif parsed_count >= 3:
        meta["解析状态"] = "已解析（部分）"

    return meta


def _build_result_tables(results: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    count_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for item in results:
        file_name = item["file_name"]
        class_counts: dict[str, int] = item["class_counts"]

        if class_counts:
            for cls, count in class_counts.items():
                count_rows.append({"图片名称": file_name, "缺陷类别": cls, "数量": int(count)})
        else:
            count_rows.append({"图片名称": file_name, "缺陷类别": "无缺陷", "数量": 0})

        for det in item["detections"]:
            x1, y1, x2, y2 = det["bbox"]
            detail_rows.append(
                {
                    "图片名称": file_name,
                    "缺陷类别": det["class_name"],
                    "置信度": round(float(det["confidence"]), 6),
                    "xmin": int(x1),
                    "ymin": int(y1),
                    "xmax": int(x2),
                    "ymax": int(y2),
                }
            )

        summary_rows.append(
            {
                "图片名称": file_name,
                "数量": int(item["target_count"]),
                "缺陷类别": item["major_class"],
                "是否检测到缺陷": "是" if item["target_count"] > 0 else "否",
            }
        )

    return pd.DataFrame(count_rows), pd.DataFrame(detail_rows), pd.DataFrame(summary_rows)


def _build_class_chart(df_counts: pd.DataFrame):
    if df_counts.empty:
        return None
    chart_df = df_counts.groupby("缺陷类别", as_index=False)["数量"].sum()
    chart_df = chart_df[chart_df["数量"] > 0]
    if chart_df.empty:
        return None
    if alt is None:
        return chart_df
    return (
        alt.Chart(chart_df)
        .mark_bar(color="#3b82f6")
        .encode(
            x=alt.X("缺陷类别:N", sort="-y", title="缺陷类别"),
            y=alt.Y("数量:Q", title="数量"),
            tooltip=["缺陷类别", "数量"],
        )
        .properties(height=300, title="各类别缺陷数量统计")
    )


def _build_training_curve_chart(curve_df: pd.DataFrame):
    if curve_df.empty:
        return None
    value_cols = [c for c in ["mAP@0.5", "Precision", "Recall"] if c in curve_df.columns]
    if not value_cols:
        return None
    if alt is None:
        return curve_df[["epoch"] + value_cols].dropna(how="all", subset=value_cols)

    long_df = curve_df[["epoch"] + value_cols].melt(id_vars="epoch", var_name="指标", value_name="数值").dropna()
    if long_df.empty:
        return None
    return (
        alt.Chart(long_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("epoch:Q", title="epoch"),
            y=alt.Y("数值:Q", title="指标值"),
            color=alt.Color("指标:N", title="指标"),
            tooltip=["epoch", "指标", "数值"],
        )
        .properties(height=280, title="训练指标变化曲线")
    )

def _find_eval_assets(source_file: str | None, weights_path: str | None) -> dict[str, Path | None]:
    targets = {"pr": "PR_curve.png", "confusion": "confusion_matrix.png", "p_curve": "P_curve.png", "r_curve": "R_curve.png"}
    assets = {k: None for k in targets}
    roots: list[Path] = []
    seen: set[str] = set()

    def add_root(path_like: str | Path | None) -> None:
        if not path_like:
            return
        p = Path(path_like).expanduser()
        if p.is_file():
            p = p.parent
        try:
            p = p.resolve()
        except Exception:
            return
        if not p.exists() or not p.is_dir():
            return
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            roots.append(p)

    add_root(source_file)
    add_root(weights_path)
    add_root(APP_ROOT)
    add_root(APP_ROOT / "runs")
    add_root(APP_ROOT / "runs" / "train")
    add_root(APP_ROOT / "deploy")
    add_root(Path.cwd())

    groups: dict[Path, dict[str, Path]] = {}
    for root in roots:
        for key, filename in targets.items():
            try:
                for p in root.rglob(filename):
                    if not p.is_file():
                        continue
                    rp = p.resolve()
                    exp_dir = rp.parent.resolve()
                    groups.setdefault(exp_dir, {})
                    cur = groups[exp_dir].get(key)
                    if cur is None or rp.stat().st_mtime > cur.stat().st_mtime:
                        groups[exp_dir][key] = rp
            except Exception:
                continue

    if not groups:
        return assets

    best = max(groups.items(), key=lambda kv: (len(kv[1]), max((x.stat().st_mtime for x in kv[1].values()), default=0.0)))[1]
    for key in assets:
        assets[key] = best.get(key)
    return assets


def _render_single_result(result: dict[str, Any]) -> None:
    max_conf = result["max_confidence"]
    max_conf_text = f"{max_conf:.4f}" if isinstance(max_conf, float) else "无"
    st.markdown(
        f"""
        <div class="summary-card">
          <b>结果摘要</b><br/>
          图片名称：{result['file_name']}；检测目标数：{result['target_count']}；主要缺陷类别：{result['major_class']}；最高置信度：{max_conf_text}<br/>
          当前阈值：置信度 {result['conf_thres']:.2f}；IoU {result['iou_thres']:.2f}
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("#### 原始图像")
            st.image(result["image_original"], use_container_width=True)
    with c2:
        with st.container(border=True):
            st.markdown("#### 检测结果")
            st.image(result["image_result"], use_container_width=True)

    with st.container(border=True):
        st.markdown("#### 检测框明细（当前图片）")
        rows = [
            {
                "缺陷类别": d["class_name"],
                "置信度": round(float(d["confidence"]), 4),
                "边界框(xmin,ymin,xmax,ymax)": d["bbox"],
            }
            for d in result["detections"]
        ]
        if rows:
            st.dataframe(rows, use_container_width=True)
        else:
            st.info("当前图片未检测到缺陷目标。")
    return None


def _render_batch_grid(results: list[dict[str, Any]]) -> None:
    st.markdown("#### 批量检测结果")
    cols = st.columns(3)
    for i, item in enumerate(results):
        with cols[i % 3]:
            with st.container(border=True):
                st.image(item["image_result"], use_container_width=True)
                st.markdown(f"**{item['file_name']}**")
                st.markdown(f'<div class="mini-meta">目标数：<b>{item["target_count"]}</b></div>', unsafe_allow_html=True)
                st.markdown(f'<div class="mini-meta">主要缺陷类别：<b>{item["major_class"]}</b></div>', unsafe_allow_html=True)
                if item["max_confidence"] is not None:
                    st.markdown(f'<div class="mini-meta">最高置信度：<b>{item["max_confidence"]:.4f}</b></div>', unsafe_allow_html=True)
    return None


def run_detection(
    input_items: list[dict[str, Any]],
    weights_path: str,
    device: str,
    use_half: bool,
    conf_thres: float,
    iou_thres: float,
    imgsz: int,
    show_label: bool,
    show_conf: bool,
    batch_size: int = 3,
) -> list[dict[str, Any]]:
    detector = load_model(weights_path=weights_path, device=device, use_half=use_half)
    results: list[dict[str, Any]] = []

    total = len(input_items)
    progress = st.progress(0.0)
    done = 0
    step = max(1, batch_size)

    for start in range(0, total, step):
        for item in input_items[start : start + step]:
            image_result, detections = detector.predict(
                image_rgb=item["image_np"],
                conf_thres=conf_thres,
                iou_thres=iou_thres,
                imgsz=int(imgsz),
                show_label=show_label,
                show_conf=show_conf,
            )
            class_counter = Counter(det["class_name"] for det in detections)
            class_counts = dict(sorted(class_counter.items(), key=lambda x: (-x[1], x[0])))
            max_conf = max((float(det["confidence"]) for det in detections), default=None)
            results.append(
                {
                    "file_name": item["file_name"],
                    "image_original": item["image_np"],
                    "image_result": image_result,
                    "detections": detections,
                    "class_counts": class_counts,
                    "target_count": len(detections),
                    "major_class": next(iter(class_counts)) if class_counts else "无缺陷",
                    "max_confidence": max_conf,
                    "conf_thres": conf_thres,
                    "iou_thres": iou_thres,
                }
            )
            done += 1
            progress.progress(done / total if total else 1.0)

    return results


_init_state()
_style_page()

candidate_paths = [str(p) for p in find_best_pt_candidates()]
auto_metrics = load_training_metrics()
default_weight = candidate_paths[0] if candidate_paths else ""
model_name = Path(default_weight).stem if default_weight else "未指定"

_render_hero()
_render_metric_cards(model_name, auto_metrics)

with st.sidebar:
    st.markdown('<div class="side-group">检测模式</div>', unsafe_allow_html=True)
    mode = st.radio(" ", [MODE_SINGLE, MODE_MULTI, MODE_DIR], index=0, label_visibility="collapsed")

    st.markdown('<div class="side-group">模型配置</div>', unsafe_allow_html=True)
    if candidate_paths:
        selected_candidate = st.selectbox("自动识别权重", options=candidate_paths, index=0)
    else:
        selected_candidate = ""
        st.caption("未自动识别到 `best.pt`，请手动填写权重路径。")
    weights_path = st.text_input("权重路径 (.pt)", value=selected_candidate)

    st.markdown('<div class="side-group">推理参数</div>', unsafe_allow_html=True)
    if torch.cuda.is_available():
        device_ui = st.selectbox("推理设备", ["自动判断", "CUDA:0", "CPU"], index=0)
    else:
        st.markdown('<div class="cuda-info">当前环境未检测到 CUDA，系统将自动使用 CPU 推理。</div>', unsafe_allow_html=True)
        device_ui = st.selectbox("推理设备", ["自动判断", "CPU"], index=0)

    conf_thres = st.slider("置信度阈值", 0.05, 0.95, 0.15, 0.01)
    iou_thres = st.slider("IoU 阈值", 0.05, 0.95, 0.45, 0.01)
    imgsz = st.select_slider("输入尺寸", options=[320, 416, 512, 640, 768, 960, 1280], value=640)
    show_label = st.checkbox("显示类别标签", value=True)
    show_conf = st.checkbox("显示置信度", value=True)

    st.markdown('<div class="side-group">操作</div>', unsafe_allow_html=True)
    start_detect = st.button("开始检测", type="primary", use_container_width=True)
    clear_results = st.button("清空结果", use_container_width=True)

if clear_results:
    _clear_results()
    st.rerun()

resolved_device, use_half, deploy_device_label = _resolve_device(device_ui)
exp_meta = _load_experiment_metadata(weights_path, auto_metrics.get("source_file"), deploy_device_label)

tab_home, tab_stats, tab_eval, tab_details, tab_export = st.tabs(["系统主页 / 检测页面", "统计分析", "模型评估", "检测明细", "结果导出"])

uploaded_files: list[Any] = []
with tab_home:
    left_col, right_col = st.columns([1.35, 1], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown('<div class="section-title">图片上传与检测</div>', unsafe_allow_html=True)
            st.markdown('<div class="upload-tip">支持格式：jpg / jpeg / png / bmp / webp</div>', unsafe_allow_html=True)
            uploader = _render_uploader(mode, st.session_state["uploader_nonce"])

            if uploader is None:
                uploaded_files = []
            elif mode == MODE_SINGLE:
                uploaded_files = [uploader]
            else:
                uploaded_files = list(uploader)

            if uploaded_files:
                st.markdown("#### 上传预览")
                cols = st.columns(4)
                for i, file in enumerate(uploaded_files[:4]):
                    with cols[i % 4]:
                        st.image(_make_preview_image(file), caption=file.name, use_container_width=True)
                if len(uploaded_files) > 4:
                    st.caption(f"已上传 {len(uploaded_files)} 张图片，仅预览前 4 张。")

    with right_col:
        with st.container(border=True):
            st.markdown('<div class="section-title">系统流程说明</div>', unsafe_allow_html=True)
            st.markdown(
                """
                1. 上传钢材表面图像（单图/批量/文件夹）
                2. 设置推理参数（设备、阈值、输入尺寸、显示选项）
                3. 运行检测并输出可视化结果
                4. 查看统计分析、评估图与检测明细
                """
            )

        with st.container(border=True):
            st.markdown('<div class="section-title">实验配置概览</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                - 数据集名称：`{exp_meta['数据集名称']}`
                - 最优权重文件名：`{exp_meta['最优权重文件名']}`
                - 指标来源文件：`{exp_meta['指标来源文件']}`
                - 输入尺寸：`{exp_meta['输入尺寸']}`
                - 训练轮次：`{exp_meta['训练轮次']}`
                - batch size：`{exp_meta['batch size']}`
                - 训练设备：`{exp_meta['训练设备']}`
                - 部署设备：`{exp_meta['部署设备']}`
                - 超参数配置文件：`{exp_meta['超参数配置文件']}`
                - 实验目录：`{_short_path(exp_meta['实验目录'])}`
                - 解析状态：`{exp_meta['解析状态']}`
                """
            )

        with st.container(border=True):
            st.markdown('<div class="section-title">来源可追溯信息</div>', unsafe_allow_html=True)
            trace_assets = _find_eval_assets(auto_metrics.get("source_file"), weights_path)
            eval_dir = next((str(v.parent) for v in trace_assets.values() if v is not None), "未解析到")
            st.markdown(
                f"""
                <div class="trace-note">
                当前模型来源：{_short_path(weights_path)}<br/>
                当前评估目录：{_short_path(eval_dir)}<br/>
                指标来源：{_short_path(exp_meta.get('results_csv_path'))}<br/>
                当前部署设备：{deploy_device_label}<br/>
                当前检测批次图片数：{len(st.session_state['results'])}<br/>
                导出文件生成时间：{st.session_state['export_generated_at']}
                </div>
                """,
                unsafe_allow_html=True,
            )

if start_detect:
    if not weights_path.strip():
        st.session_state["last_error"] = "请先填写有效的 .pt 权重路径。"
    else:
        items = [{"file_name": f.name, "image_np": _read_uploaded_image(f)} for f in uploaded_files]
        if not items:
            st.session_state["last_error"] = "未获取到待检测图片，请先上传图片。"
        else:
            st.session_state["last_error"] = ""
            try:
                results = run_detection(
                    input_items=items,
                    weights_path=weights_path,
                    device=resolved_device,
                    use_half=use_half,
                    conf_thres=conf_thres,
                    iou_thres=iou_thres,
                    imgsz=int(imgsz),
                    show_label=show_label,
                    show_conf=show_conf,
                    batch_size=3,
                )
                st.session_state["results"] = results
                st.session_state["df_counts"], st.session_state["df_details"], st.session_state["df_summary"] = _build_result_tables(results)
                st.session_state["export_generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            except Exception as exc:
                st.session_state["last_error"] = str(exc)

if st.session_state["last_error"]:
    st.error(st.session_state["last_error"])

with tab_home:
    if st.session_state["results"]:
        st.markdown('<div class="section-title">检测结果展示</div>', unsafe_allow_html=True)
        if mode == MODE_SINGLE and len(st.session_state["results"]) == 1:
            _render_single_result(st.session_state["results"][0])
        else:
            _render_batch_grid(st.session_state["results"])
    else:
        st.info("请先上传图片，再点击“开始检测”。")

with tab_stats:
    st.markdown('<div class="section-title">统计分析</div>', unsafe_allow_html=True)
    results = st.session_state["results"]
    df_counts = st.session_state["df_counts"]
    df_summary = st.session_state["df_summary"]

    if not results:
        st.info("暂无统计数据，请先完成检测。")
    else:
        total_images = len(results)
        detected_images = sum(1 for x in results if x["target_count"] > 0)
        total_targets = int(sum(x["target_count"] for x in results))
        class_count = int(df_counts["缺陷类别"].nunique()) if not df_counts.empty else 0
        success_rate = detected_images / total_images if total_images else 0.0

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("图片总数", total_images)
        k2.metric("检测到缺陷图片数", detected_images)
        k3.metric("总目标数", total_targets)
        k4.metric("缺陷类别数", class_count)

        top_classes = "未识别到缺陷类别"
        if not df_counts.empty:
            cls = df_counts.groupby("缺陷类别", as_index=False)["数量"].sum().sort_values("数量", ascending=False)
            cls = cls[cls["数量"] > 0]
            if not cls.empty:
                top_classes = "、".join(cls.head(3)["缺陷类别"].tolist())

        st.info(
            f"批次统计摘要：共检测 {total_images} 张图片，其中 {detected_images} 张检测到缺陷，"
            f"共识别 {total_targets} 个目标，主要缺陷集中于：{top_classes}。"
        )
        st.caption(f"检测成功率：{detected_images}/{total_images} = {success_rate:.2%}")

        with st.container(border=True):
            chart = _build_class_chart(df_counts)
            if chart is None:
                st.info("当前批次未检测到有效缺陷类别。")
            elif alt is None:
                st.bar_chart(chart.set_index("缺陷类别")["数量"])
            else:
                st.altair_chart(chart, use_container_width=True)

        with st.container(border=True):
            st.markdown("#### 每张图片类别计数统计表")
            if df_counts.empty:
                st.info("暂无类别统计表。")
            else:
                pivot = df_counts.pivot_table(index="图片名称", columns="缺陷类别", values="数量", aggfunc="sum", fill_value=0).reset_index()
                st.dataframe(pivot, use_container_width=True)

        with st.container(border=True):
            st.markdown("#### 批次摘要")
            st.dataframe(df_summary, use_container_width=True)

with tab_eval:
    st.markdown('<div class="section-title">模型评估</div>', unsafe_allow_html=True)

    eval_assets = _find_eval_assets(exp_meta.get("results_csv_path"), weights_path)
    eval_dir = next((str(v.parent) for v in eval_assets.values() if v is not None), "未解析到")
    training_summary, curve_df = _load_training_results_summary(exp_meta.get("results_csv_path"))

    with st.container(border=True):
        st.markdown("#### 评估来源说明")
        parsed_ok = "是" if str(exp_meta.get("解析状态", "")).startswith("已解析") else "否"
        st.markdown(
            f"""
            - 当前评估目录：`{_short_path(eval_dir)}`
            - 当前指标来源文件：`{_short_path(exp_meta.get('results_csv_path'))}`
            - 当前权重文件路径：`{_short_path(weights_path)}`
            - 是否成功解析实验文件：`{parsed_ok}`
            """
        )

    with st.container(border=True):
        st.markdown("#### 训练结果摘要")
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("最终 Precision", _format_metric(training_summary["final_precision"], 4))
        s2.metric("最终 Recall", _format_metric(training_summary["final_recall"], 4))
        s3.metric("最终 mAP@0.5", _format_metric(training_summary["final_map50"], 4))
        s4.metric("最终 mAP@0.5:0.95", _format_metric(training_summary["final_map50_95"], 4))
        s5.metric("对应 epoch", str(training_summary["final_epoch"]) if training_summary["final_epoch"] is not None else "未解析到")

    with st.container(border=True):
        st.markdown("#### 训练指标变化曲线")
        curve_chart = _build_training_curve_chart(curve_df)
        if curve_chart is None:
            st.info("未解析到可用于绘制曲线的训练指标数据。")
        elif alt is None:
            st.line_chart(curve_chart.set_index("epoch"))
        else:
            st.altair_chart(curve_chart, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("#### PR 曲线")
            if eval_assets["pr"] and eval_assets["pr"].exists():
                st.image(str(eval_assets["pr"]), use_container_width=True)
                st.markdown(f'<div class="muted-text">文件路径：{eval_assets["pr"]}</div>', unsafe_allow_html=True)
            else:
                st.info("未找到 PR 曲线文件（PR_curve.png）。")
            st.markdown('<div class="eval-note">PR 曲线用于反映模型在不同召回率下的精确率变化。</div>', unsafe_allow_html=True)

    with c2:
        with st.container(border=True):
            st.markdown("#### 混淆矩阵")
            if eval_assets["confusion"] and eval_assets["confusion"].exists():
                st.image(str(eval_assets["confusion"]), use_container_width=True)
                st.markdown(f'<div class="muted-text">文件路径：{eval_assets["confusion"]}</div>', unsafe_allow_html=True)
            else:
                st.info("未找到混淆矩阵文件（confusion_matrix.png）。")
            st.markdown('<div class="eval-note">混淆矩阵用于分析各类别识别效果及误检漏检情况。</div>', unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            st.markdown("#### P 曲线（可选）")
            if eval_assets["p_curve"] and eval_assets["p_curve"].exists():
                st.image(str(eval_assets["p_curve"]), use_container_width=True)
                st.markdown(f'<div class="muted-text">文件路径：{eval_assets["p_curve"]}</div>', unsafe_allow_html=True)
            else:
                st.info("未找到 P 曲线文件（P_curve.png）。")

    with c4:
        with st.container(border=True):
            st.markdown("#### R 曲线（可选）")
            if eval_assets["r_curve"] and eval_assets["r_curve"].exists():
                st.image(str(eval_assets["r_curve"]), use_container_width=True)
                st.markdown(f'<div class="muted-text">文件路径：{eval_assets["r_curve"]}</div>', unsafe_allow_html=True)
            else:
                st.info("未找到 R 曲线文件（R_curve.png）。")

with tab_details:
    st.markdown('<div class="section-title">检测明细</div>', unsafe_allow_html=True)
    df_details = st.session_state["df_details"]

    if df_details.empty:
        st.info("暂无检测明细，请先完成检测。")
    else:
        with st.container(border=True):
            f1, f2 = st.columns(2)
            with f1:
                selected_image = st.selectbox("按图片名称筛选", options=["全部"] + sorted(df_details["图片名称"].unique().tolist()), index=0)
            with f2:
                selected_class = st.selectbox("按类别筛选", options=["全部"] + sorted(df_details["缺陷类别"].unique().tolist()), index=0)

            filtered = df_details.copy()
            if selected_image != "全部":
                filtered = filtered[filtered["图片名称"] == selected_image]
            if selected_class != "全部":
                filtered = filtered[filtered["缺陷类别"] == selected_class]

            st.dataframe(filtered, use_container_width=True)
            st.caption(f"当前筛选结果：{len(filtered)} 条检测框记录")

with tab_export:
    st.markdown('<div class="section-title">结果导出</div>', unsafe_allow_html=True)
    df_counts = st.session_state["df_counts"]
    df_details = st.session_state["df_details"]
    df_summary = st.session_state["df_summary"]

    if df_counts.empty and df_details.empty:
        st.info("暂无可导出数据，请先完成检测。")
    else:
        with st.container(border=True):
            st.markdown(
                """
                - `defect_counts.csv`：每张图片各缺陷类别数量统计
                - `detection_details.csv`：每个检测框坐标与置信度明细
                - `summary.csv`：批次摘要（图片名称、数量、缺陷类别、是否检测到缺陷）
                """
            )

            d1, d2, d3 = st.columns(3)
            with d1:
                if st.download_button("下载 defect_counts.csv", data=_to_csv_bytes(df_counts), file_name="defect_counts.csv", mime="text/csv", use_container_width=True):
                    st.session_state["export_generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with d2:
                if st.download_button("下载 detection_details.csv", data=_to_csv_bytes(df_details), file_name="detection_details.csv", mime="text/csv", use_container_width=True):
                    st.session_state["export_generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with d3:
                if st.download_button("下载 summary.csv", data=_to_csv_bytes(df_summary), file_name="summary.csv", mime="text/csv", use_container_width=True):
                    st.session_state["export_generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            st.caption(f"导出文件生成时间（本次会话）：{st.session_state['export_generated_at']}")
