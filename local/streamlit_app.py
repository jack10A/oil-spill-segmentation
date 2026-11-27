"""Oil Spill Segmentation Studio — a polished Streamlit UI for the trained models.

Run from the project root:
    streamlit run local/streamlit_app.py

UI stack:
    • streamlit-option-menu        — sidebar navigation
    • streamlit-image-comparison   — before/after image slider
    • Plotly                       — interactive metrics, confusion matrices, curves
    • Custom CSS + .streamlit/config.toml — dark "studio" theme

Pages:
    Overview · Analyze Image · Batch Evaluation · Model Comparison · About
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from PIL import Image

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))

import streamlit as st  # noqa: E402
from streamlit_image_comparison import image_comparison  # noqa: E402
from streamlit_option_menu import option_menu  # noqa: E402

from oilspill.config import (  # noqa: E402  # type: ignore[import]
    ALL_EXPERIMENTS,
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CLASSES,
    PALETTE,
    SHORT_NAMES,
    get_experiment,
    load_json,
    safe_torch_load,
)
from oilspill.data import (  # noqa: E402  # type: ignore[import]
    OilSpillDataset,
    colorize_labels,
    find_dataset_dirs,
    normalize_image,
    pair_files,
    read_image_rgb,
    read_mask_label,
)
from oilspill.inference import make_qualitative_grid, sliding_predict  # noqa: E402  # type: ignore[import]
from oilspill.metrics import (  # noqa: E402  # type: ignore[import]
    confusion_from_pixels,
    metrics_from_confusion,
    per_image_metrics,
)
from oilspill.models import build_model  # noqa: E402  # type: ignore[import]

# ---------------------------------------------------------------------------
# Page setup + theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Oil Spill Segmentation Studio",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
.stApp { background:
    radial-gradient(1100px 480px at 12% -8%, rgba(0,229,255,.10), transparent 60%),
    radial-gradient(900px 420px at 92% 0%, rgba(76,120,168,.12), transparent 55%),
    #0B1220;
}
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }

h1, h2, h3 { letter-spacing: -0.01em; }
h1 { font-weight: 800; }
h2 { font-weight: 700; margin-top: 1.4rem; }
h3 { font-weight: 600; }

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0C1526 0%, #0A111F 100%);
    border-right: 1px solid rgba(255,255,255,.06);
}
section[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }
.brand { display:flex; align-items:center; gap:12px; padding: 6px 4px 14px 4px; }
.brand-badge {
    width:44px; height:44px; border-radius:14px; display:flex; align-items:center; justify-content:center;
    background: linear-gradient(135deg, rgba(0,229,255,.22), rgba(37,99,235,.22));
    border: 1px solid rgba(0,229,255,.35); font-size: 22px;
}
.brand-title { font-weight: 800; font-size: 1.02rem; color:#F3F7FD; line-height:1.15; }
.brand-sub { font-size: .72rem; color:#8AA0BD; letter-spacing:.06em; text-transform:uppercase; }
.side-title {
    margin: 18px 0 6px 2px; font-size:.72rem; font-weight:700; letter-spacing:.14em;
    color:#7D93B2; text-transform:uppercase;
}

/* ---- Hero ---- */
.hero {
    position: relative; overflow: hidden; padding: 34px 36px 30px 36px; border-radius: 22px;
    background: linear-gradient(125deg, rgba(0,229,255,.13) 0%, rgba(37,99,235,.10) 45%, rgba(201,138,61,.12) 100%);
    border: 1px solid rgba(255,255,255,.09);
    box-shadow: 0 24px 60px rgba(0,0,0,.35);
}
.hero:after {
    content:""; position:absolute; right:-90px; top:-110px; width:320px; height:320px; border-radius:50%;
    background: radial-gradient(circle, rgba(0,229,255,.20), transparent 65%);
}
.hero-kicker { font-size:.72rem; font-weight:800; letter-spacing:.18em; color:#00E5FF; text-transform:uppercase; }
.hero h1 { font-size: 2.35rem; margin: 10px 0 10px 0; color:#FFFFFF; line-height:1.08; }
.hero p { color:#A9B8CF; font-size: 1.02rem; max-width: 860px; margin: 0; }
.hero-chips { margin-top: 18px; display:flex; flex-wrap:wrap; gap:8px; }
.hero-chips span {
    padding: 6px 13px; border-radius: 999px; font-size:.78rem; font-weight:600; color:#CFE0F5;
    background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.12);
}

/* ---- Class chips ---- */
.chip {
    display:inline-flex; align-items:center; gap:8px; padding:7px 13px; border-radius:999px;
    background: rgba(255,255,255,.045); border:1px solid rgba(255,255,255,.10);
    margin: 2px 6px 2px 0; font-size:.83rem; color:#D7E3F4;
}
.dot { width:11px; height:11px; border-radius:50%; box-shadow: 0 0 0 3px rgba(255,255,255,.06); }

/* ---- Cards ---- */
.card {
    background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.08);
    border-radius: 16px; padding: 18px 20px; height: 100%;
}
.card h3 { margin: 0 0 6px 0; font-size: 1rem; }
.card p { margin: 0; color:#9FB0C8; font-size:.88rem; }
.card .step {
    display:inline-flex; width:26px; height:26px; border-radius:8px; align-items:center; justify-content:center;
    background: rgba(0,229,255,.14); color:#00E5FF; font-weight:800; font-size:.8rem; margin-bottom:10px;
    border:1px solid rgba(0,229,255,.30);
}

/* ---- Metrics ---- */
div[data-testid="stMetric"] {
    background: linear-gradient(160deg, rgba(255,255,255,.05), rgba(255,255,255,.025));
    border: 1px solid rgba(255,255,255,.08); border-radius: 16px; padding: 15px 17px;
}
div[data-testid="stMetricLabel"] p { color:#8FA3BF !important; font-weight:600; font-size:.8rem; }
div[data-testid="stMetricValue"] { color:#FFFFFF !important; font-weight:800; }
div[data-testid="stMetricDelta"] { font-weight:600; }

/* ---- Tabs ---- */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid rgba(255,255,255,.08); }
.stTabs [data-baseweb="tab"] {
    height: 40px; border-radius: 10px 10px 0 0; padding: 0 16px; color:#8FA3BF; font-weight:600;
}
.stTabs [aria-selected="true"] { color:#00E5FF !important; background: rgba(0,229,255,.06); }

/* ---- Inputs ---- */
.stTextInput input, .stNumberInput input {
    background: rgba(255,255,255,.04) !important; color:#E6EDF7 !important;
    border-radius: 10px !important; border: 1px solid rgba(255,255,255,.12) !important;
}
div[data-baseweb="select"] > div {
    background: rgba(255,255,255,.04) !important; border-color: rgba(255,255,255,.12) !important;
    border-radius: 10px !important; color:#E6EDF7 !important;
}
section[data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,.025); border: 1.5px dashed rgba(0,229,255,.28); border-radius: 16px;
}
section[data-testid="stFileUploaderDropzone"]:hover { border-color: rgba(0,229,255,.55); }

/* ---- Buttons ---- */
.stButton > button, .stDownloadButton > button {
    border-radius: 11px; font-weight: 700; border: 1px solid rgba(255,255,255,.12);
}
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #00B8CC, #2563EB); border: none; color: #FFFFFF;
    box-shadow: 0 10px 26px rgba(37,99,235,.28);
}
.stButton > button[kind="primary"]:hover { filter: brightness(1.08); }

/* ---- Misc ---- */
hr { border-color: rgba(255,255,255,.08) !important; }
div[data-testid="stExpander"] {
    background: rgba(255,255,255,.025); border: 1px solid rgba(255,255,255,.08); border-radius: 14px;
}
div[data-testid="stAlert"] { border-radius: 14px; }
.stCaption, div[data-testid="stCaptionContainer"] { color:#8AA0BD; }
code { color:#7DE3F4; background: rgba(0,229,255,.07); padding: 2px 5px; border-radius: 5px; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,.14); border-radius: 6px; }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

CHART_COLORS = ["#4C78A8", "#00E5FF", "#FF5C5C", "#C98A3D", "#3DDC84"]
TMP_ROOT = Path(tempfile.gettempdir()) / "oilspill_studio"
TMP_ROOT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Cloud mode: trained checkpoints are too large for the repository, so they are
# published as GitHub Release assets and downloaded on first use.
# ---------------------------------------------------------------------------
REPO_SLUG = "jack10A/oil-spill-segmentation"
RELEASE_TAG = "artifacts-v1"
CLOUD_MODELS: Dict[str, str] = {
    exp: f"https://github.com/{REPO_SLUG}/releases/download/{RELEASE_TAG}/{exp}.pt"
    for exp in ALL_EXPERIMENTS
}
CLOUD_CACHE = TMP_ROOT / "cloud_models"
CLOUD_PATHS = {str(CLOUD_CACHE / f"{exp}.pt"): exp for exp in ALL_EXPERIMENTS}
# OILSPILL_FORCE_CLOUD=1 reproduces the hosted environment locally (used for testing).
CLOUD_ONLY = os.environ.get("OILSPILL_FORCE_CLOUD") == "1"
IS_CLOUD = CLOUD_ONLY or not any((ROOT / "oilspill_runs" / "experiments").glob("*/best.pt"))
_DEFAULT_EXP = "unet_ce_dice" if IS_CLOUD else ALL_EXPERIMENTS[-1]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def colorize(labels: np.ndarray) -> np.ndarray:
    return colorize_labels(labels, PALETTE)


def resolve_device(choice: str) -> str:
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return choice


def download_checkpoint(experiment_name: str) -> Path:
    """Download a release asset once and cache it on disk."""
    url = CLOUD_MODELS[experiment_name]
    CLOUD_CACHE.mkdir(parents=True, exist_ok=True)
    dest = CLOUD_CACHE / f"{experiment_name}.pt"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    part = dest.with_suffix(".part")
    with st.spinner(f"Downloading {experiment_name} weights (first use only)…"):
        with urllib.request.urlopen(url, timeout=300) as resp, open(part, "wb") as fh:
            shutil.copyfileobj(resp, fh)
    part.replace(dest)
    return dest


@st.cache_resource(show_spinner=False)
def load_model_cached(checkpoint_path: str, experiment_name: str, device_str: str):
    """Load a checkpoint once and cache it for the session."""
    exp = get_experiment(experiment_name)
    path = Path(checkpoint_path)
    if not path.exists() and experiment_name in CLOUD_MODELS:
        path = download_checkpoint(experiment_name)
    ckpt = safe_torch_load(path, map_location="cpu")
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    model = build_model(exp, pretrained=False)
    model.load_state_dict(state)
    model.to(torch.device(device_str)).eval()
    meta = {}
    if isinstance(ckpt, dict):
        meta = {k: ckpt.get(k) for k in ("epoch", "best_score", "stage", "timestamp") if k in ckpt}
    return model, exp, meta


def discover_checkpoints(root: Optional[Path]) -> List[Tuple[str, Path]]:
    found: List[Tuple[str, Path]] = []
    if root is not None and root.exists() and not CLOUD_ONLY:
        for p in sorted(root.rglob("best.pt")):
            found.append((p.parent.name, p))
        # Fall back to last.pt only if no best.pt was found
        if not found:
            for p in sorted(root.rglob("last.pt")):
                found.append((p.parent.name, p))
    if not found and IS_CLOUD:
        order = sorted(CLOUD_MODELS, key=lambda e: (e != "unet_ce_dice", e))
        found = [(exp, CLOUD_CACHE / f"{exp}.pt") for exp in order]
    return found


def experiment_for_path(path: Path) -> Optional[str]:
    return CLOUD_PATHS.get(str(path)) or infer_experiment(path)


def infer_experiment(ckpt: Path) -> Optional[str]:
    for part in [ckpt.parent.name, *[p.name for p in ckpt.parents]]:
        if part in ALL_EXPERIMENTS:
            return part
    return None


DEMO_DIR = ROOT / "demo_samples"


def load_demo_samples() -> List[Dict[str, Any]]:
    """Read the built-in sample manifest and keep only complete entries."""
    manifest = DEMO_DIR / "manifest.json"
    if not manifest.exists():
        return []
    data = load_json(manifest, {}) or {}
    samples: List[Dict[str, Any]] = []
    for entry in data.get("samples", []):
        image = DEMO_DIR / str(entry.get("image", ""))
        mask = DEMO_DIR / str(entry.get("mask", ""))
        if image.exists() and mask.exists():
            samples.append({**entry, "image_path": image, "mask_path": mask})
    return samples


def find_image_stats(ckpt: Optional[Path], artifacts_dir: Optional[Path]) -> Optional[Dict[str, Any]]:
    candidates: List[Path] = []
    if artifacts_dir is not None:
        candidates.append(artifacts_dir / "image_stats.json")
    if ckpt is not None:
        candidates.extend(parent / "image_stats.json" for parent in list(ckpt.parents)[:4])
    for cand in candidates:
        if cand.exists():
            return load_json(cand, None)
    return None


def normalization_for(exp: Dict[str, Any], ckpt: Optional[Path], artifacts_dir: Optional[Path], image: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, str]:
    if exp["normalization"] == "imagenet":
        return IMAGENET_MEAN, IMAGENET_STD, "ImageNet statistics"
    stats = find_image_stats(ckpt, artifacts_dir)
    if stats and "mean_rgb_01" in stats:
        return (
            np.asarray(stats["mean_rgb_01"], dtype=np.float32),
            np.asarray(stats["std_rgb_01"], dtype=np.float32),
            "training image_stats.json",
        )
    if image is not None:
        pixels = image.astype(np.float32).reshape(-1, 3) / 255.0
        return (
            pixels.mean(axis=0).astype(np.float32),
            np.maximum(pixels.std(axis=0), 1e-3).astype(np.float32),
            "estimated from the uploaded image",
        )
    return IMAGENET_MEAN, IMAGENET_STD, "ImageNet statistics (fallback)"


def style_fig(fig: go.Figure, height: int = 420, title: Optional[str] = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#C9D6EA", size=13),
        margin=dict(l=12, r=12, t=56 if title else 24, b=12),
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=17, color="#F3F7FD")))
    return fig


def confusion_figure(cm: np.ndarray, title: str = "Confusion matrix (row-normalised)") -> go.Figure:
    cm = np.asarray(cm, dtype=np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
    fig = go.Figure(
        go.Heatmap(
            z=norm,
            x=CLASS_NAMES,
            y=CLASS_NAMES,
            colorscale=[[0, "#0B1220"], [0.5, "#155E75"], [1, "#00E5FF"]],
            zmin=0,
            zmax=1,
            text=np.vectorize(lambda v: f"{v:.1%}")(norm),
            texttemplate="%{text}",
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>%{z:.2%}<extra></extra>",
            colorbar=dict(title="fraction", tickformat=".0%"),
        )
    )
    fig.update_layout(xaxis_title="Predicted class", yaxis_title="True class", yaxis=dict(autorange="reversed"))
    return style_fig(fig, height=480, title=title)


def per_class_figure(metrics: Dict[str, Any], title: str = "Per-class metrics") -> go.Figure:
    fig = go.Figure()
    for key, label, color in [
        ("iou", "IoU", CHART_COLORS[0]),
        ("dice", "Dice", CHART_COLORS[1]),
        ("precision", "Precision", CHART_COLORS[3]),
        ("recall", "Recall", CHART_COLORS[4]),
    ]:
        values = [metrics.get(key, {}).get(k) or 0 for k in SHORT_NAMES]
        fig.add_bar(name=label, x=CLASS_NAMES, y=values, marker_color=color)
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 1], title="score", gridcolor="rgba(255,255,255,.06)"))
    return style_fig(fig, height=420, title=title)


def class_chips_html() -> str:
    chips = []
    for i, name in enumerate(CLASS_NAMES):
        rgb = tuple(int(v) for v in PALETTE[i])
        css = f"rgb({rgb[0]},{rgb[1]},{rgb[2]})" if i != 0 else "#5B6B82"
        chips.append(f'<span class="chip"><span class="dot" style="background:{css}"></span>{name}</span>')
    return "".join(chips)


def metric_cards(metrics: Dict[str, Any], prefix: str = "test_") -> None:
    dice_values = [v for v in (metrics.get("dice") or {}).values() if v is not None]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("mIoU", f"{metrics.get('miou', 0):.4f}")
    c2.metric("Pixel accuracy", f"{metrics.get('pixel_accuracy', 0):.4f}")
    c3.metric("Mean Dice", f"{np.mean(dice_values):.4f}" if dice_values else "n/a")
    c4.metric("Rare-class Dice", f"{metrics.get('rare_dice', 0):.4f}")


def metrics_table(metrics: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for i, key in enumerate(SHORT_NAMES):
        rows.append(
            {
                "Class": CLASS_NAMES[i],
                "IoU": metrics.get("iou", {}).get(key),
                "Dice / F1": metrics.get("dice", {}).get(key),
                "Precision": metrics.get("precision", {}).get(key),
                "Recall": metrics.get("recall", {}).get(key),
                "GT pixels": metrics.get("gt_pixels", {}).get(key, 0),
                "Predicted pixels": metrics.get("pred_pixels", {}).get(key, 0),
            }
        )
    return pd.DataFrame(rows)


def img_to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def upload_to_image(uploaded) -> np.ndarray:
    img = Image.open(uploaded).convert("RGB")
    return np.array(img)


def overlay_prediction(image: np.ndarray, pred: np.ndarray, alpha: float) -> np.ndarray:
    gray = image.astype(np.float32).mean(axis=2)
    lo, hi = np.percentile(gray, [2, 98])
    if hi <= lo:
        lo, hi = 0, 255
    base = np.clip((gray - lo) / (hi - lo), 0, 1)
    base = np.stack([base] * 3, axis=-1)
    colour = colorize(pred).astype(np.float32) / 255.0
    return (base * (1 - alpha) + colour * alpha).clip(0, 1)


def error_overlay(image: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    gray = image.astype(np.float32).mean(axis=2)
    lo, hi = np.percentile(gray, [2, 98])
    if hi <= lo:
        lo, hi = 0, 255
    base = np.clip((gray - lo) / (hi - lo), 0, 1)
    base = np.stack([base] * 3, axis=-1)
    errors = pred != gt
    out = base.copy()
    out[errors] = out[errors] * 0.35 + np.array([1.0, 0.15, 0.15]) * 0.65
    return out


def active_model():
    ckpt = st.session_state.get("_ckpt_path")
    exp_name = st.session_state.get("_exp_name")
    device = st.session_state.get("_device", "cpu")
    if not ckpt or not exp_name:
        return None
    if not Path(ckpt).exists() and exp_name not in CLOUD_MODELS:
        return None
    return load_model_cached(ckpt, exp_name, device)


def require_model():
    model_bundle = None
    if not st.session_state.get("_ckpt_path"):
        st.info("Select a checkpoint in the sidebar (Model section) to enable inference.")
        return None
    try:
        with st.spinner("Loading checkpoint…"):
            model_bundle = active_model()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load the checkpoint: {exc}")
        return None
    if model_bundle is None:
        st.error("Checkpoint path is invalid. Fix it in the sidebar.")
    return model_bundle


DEFAULT_ARTIFACTS_DIR = ROOT / "oilspill_runs"


def sidebar_model_config():
    st.markdown('<div class="side-title">Model</div>', unsafe_allow_html=True)

    if "exp_name" not in st.session_state:
        st.session_state["exp_name"] = _DEFAULT_EXP
    if "artifacts_dir" not in st.session_state and DEFAULT_ARTIFACTS_DIR.exists():
        st.session_state["artifacts_dir"] = str(DEFAULT_ARTIFACTS_DIR)

    def _clear_ckpt_choice():
        st.session_state.pop("ckpt_choice", None)

    def _sync_exp_from_choice():
        raw = st.session_state.get("ckpt_choice")
        if raw:
            inferred = experiment_for_path(Path(raw))
            if inferred:
                st.session_state["exp_name"] = inferred

    artifacts = st.text_input(
        "Artifacts folder (oilspill_runs)",
        placeholder=r"C:\...\oilspill_runs",
        key="artifacts_dir",
        on_change=_clear_ckpt_choice,
    )
    artifacts_dir = Path(artifacts) if artifacts.strip() else None
    if artifacts_dir is not None and not artifacts_dir.exists():
        st.caption("⚠️ Folder does not exist yet.")

    found = discover_checkpoints(artifacts_dir)
    source = st.radio("Checkpoint source", ["Auto-discover", "Manual path", "Upload"], horizontal=True, key="ckpt_source")

    ckpt_path: Optional[Path] = None
    auto_exp: Optional[str] = None

    if source == "Auto-discover":
        if found:
            labels: Dict[str, str] = {}
            for exp, p in found:
                if p.exists():
                    labels[str(p)] = f"{exp}  ·  {p.stat().st_size / 1e6:.0f} MB"
                else:
                    labels[str(p)] = f"{exp}  ·  cloud download"
            paths = [str(p) for _, p in found]
            chosen = st.selectbox(
                "Checkpoint",
                paths,
                format_func=lambda s: labels.get(s, Path(s).name),
                key="ckpt_choice",
                on_change=_sync_exp_from_choice,
            )
            ckpt_path = Path(chosen)
            auto_exp = experiment_for_path(ckpt_path)
            if IS_CLOUD:
                st.caption("Cloud demo: weights stream from GitHub Releases on first use.")
        else:
            st.caption("No `best.pt` found. Enter the extracted runs folder above, or use Manual path.")
    elif source == "Manual path":
        manual = st.text_input("Path to best.pt", key="manual_ckpt", placeholder=r"C:\...\experiments\deeplab_full_focal_dice\best.pt")
        if manual.strip():
            ckpt_path = Path(manual.strip())
            auto_exp = infer_experiment(ckpt_path)
            if not ckpt_path.exists():
                st.caption("⚠️ File not found.")
    else:
        uploaded = st.file_uploader("Upload checkpoint (.pt)", type=["pt", "pth"], key="ckpt_upload")
        if uploaded is not None:
            digest = hashlib.md5(uploaded.getvalue()).hexdigest()[:10]
            tmp = TMP_ROOT / f"upload_{digest}.pt"
            if not tmp.exists():
                tmp.write_bytes(uploaded.getvalue())
            ckpt_path = tmp
            auto_exp = infer_experiment(tmp)

    ckpt_str = str(ckpt_path) if ckpt_path is not None else None
    if ckpt_str != st.session_state.get("_last_ckpt_seen"):
        st.session_state["_last_ckpt_seen"] = ckpt_str
        if auto_exp:
            st.session_state["exp_name"] = auto_exp

    exp_name = st.selectbox("Experiment", ALL_EXPERIMENTS, key="exp_name")

    device_choice = st.radio("Device", ["auto", "cuda", "cpu"], horizontal=True, key="device_choice")
    device = resolve_device(device_choice)
    if device == "cuda" and not torch.cuda.is_available():
        st.caption("⚠️ CUDA unavailable; falling back to CPU.")
        device = "cpu"

    if ckpt_path is not None:
        st.session_state["_ckpt_path"] = str(ckpt_path)
        st.session_state["_exp_name"] = exp_name
        st.session_state["_device"] = device
        st.markdown(
            f'<div class="card" style="padding:12px 14px;margin-top:8px">'
            f'<p style="margin:0;color:#CFE0F5;font-weight:600">{ckpt_path.name}</p>'
            f'<p style="margin:2px 0 0 0">{exp_name} · {device.upper()}</p></div>',
            unsafe_allow_html=True,
        )
    else:
        st.session_state["_ckpt_path"] = None
        st.session_state["_exp_name"] = None
        st.session_state["_device"] = device


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
PAGES = ["Overview", "Analyze Image", "Batch Evaluation", "Model Comparison", "About"]
_requested_page = st.query_params.get("page", "Overview")
if _requested_page not in PAGES:
    _requested_page = "Overview"

with st.sidebar:
    st.markdown(
        '<div class="brand">'
        '<div class="brand-badge">🛢️</div>'
        '<div><div class="brand-title">Oil Spill Studio</div>'
        '<div class="brand-sub">SAR segmentation</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    page = option_menu(
        None,
        PAGES,
        icons=["house", "image", "grid-3x3-gap", "bar-chart-line", "info-circle"],
        default_index=PAGES.index(_requested_page),
        styles={
            "container": {"padding": "0!important", "background-color": "transparent"},
            "icon": {"color": "#8AA0BD", "font-size": "16px"},
            "nav-link": {
                "font-size": "14.5px",
                "text-align": "left",
                "margin": "2px 0",
                "padding": "9px 12px",
                "border-radius": "10px",
                "color": "#C9D6EA",
            },
            "nav-link-selected": {
                "background": "linear-gradient(90deg, rgba(0,229,255,.16), rgba(37,99,235,.18))",
                "color": "#FFFFFF",
                "font-weight": "600",
            },
        },
    )
    if st.query_params.get("page") != page:
        st.query_params["page"] = page
    sidebar_model_config()
    st.markdown("---")
    st.caption("U-Net · DeepLabV3+ · PyTorch")
    st.caption("Official test split is never used for tuning.")

# ---------------------------------------------------------------------------
# Page: Overview
# ---------------------------------------------------------------------------


def page_overview() -> None:
    st.markdown(
        '<div class="hero">'
        '<div class="hero-kicker">Assignment 2 · Semantic Segmentation</div>'
        "<h1>Oil Spill Segmentation Studio</h1>"
        "<p>Load a trained U-Net or DeepLabV3+ checkpoint, run full-resolution SAR inference, "
        "and inspect per-class metrics, confusion matrices and failure cases — all locally.</p>"
        '<div class="hero-chips"><span>5 classes</span><span>U-Net from scratch</span>'
        "<span>DeepLabV3+ · ResNet-50</span><span>Sliding-window 384</span>"
        "<span>1250 × 650</span></div>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("### Model performance at a glance")
    artifacts = st.session_state.get("artifacts_dir", "")
    summary_path = Path(artifacts) / "summary.csv" if artifacts and Path(artifacts).exists() else None

    if summary_path is not None and summary_path.exists():
        summary = pd.read_csv(summary_path)
        best = summary.sort_values("test_miou", ascending=False).iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best test mIoU", f"{best['test_miou']:.4f}", help=str(best["experiment"]))
        c2.metric("Pixel accuracy", f"{best['test_pixel_accuracy']:.4f}")
        c3.metric("Rare-class Dice", f"{best['test_rare_dice']:.4f}")
        c4.metric("Experiments", f"{len(summary)}", help="Documented runs in this artifacts folder")
        st.caption(f"Best checkpoint: **{best['experiment']}** · status: {best['status']}")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best test mIoU", "—")
        c2.metric("Pixel accuracy", "—")
        c3.metric("Rare-class Dice", "—")
        c4.metric("Experiments", "—")
        st.caption("Point the sidebar **Artifacts folder** at your extracted `oilspill_runs` folder to load real results.")

    st.markdown("### Classes")
    st.markdown(class_chips_html(), unsafe_allow_html=True)

    st.markdown("### Workflow")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="card"><div class="step">1</div><h3>Pick a checkpoint</h3>'
            "<p>Choose a <code>best.pt</code> from the extracted runs folder, a manual path, "
            "or upload one directly.</p></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="card"><div class="step">2</div><h3>Analyze a scene</h3>'
            "<p>Drop in a SAR image or pick a built-in sample. The app runs full-resolution "
            "sliding-window inference and renders an interactive before/after comparison.</p></div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="card"><div class="step">3</div><h3>Measure & compare</h3>'
            "<p>Evaluate the official test split, inspect IoU/Dice, confusion matrices, "
            "failure cases, and compare all experiments.</p></div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page: Analyze Image
# ---------------------------------------------------------------------------


def page_analyze() -> None:
    st.markdown("## Analyze a SAR image")
    st.caption(
        "Upload your own scene, or try one of the built-in samples "
        "(real test scenes with their official ground-truth masks)."
    )

    bundle = require_model()
    if bundle is None:
        return
    model, exp, meta = bundle

    source = st.radio(
        "Input source",
        ["Built-in sample", "Upload image"],
        horizontal=True,
        key="input_source",
        help="Built-in samples are real test scenes extracted from the saved qualitative panels.",
    )

    image_arr = None
    sample: Optional[Dict[str, Any]] = None
    image_file = None
    mask_file = None

    if source == "Upload image":
        left, right = st.columns([1.0, 1.0])
        with left:
            image_file = st.file_uploader(
                "SAR image",
                type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
                key="single_image",
                help="Any SAR scene; it does not need to be 1250×650.",
            )
        with right:
            mask_file = st.file_uploader(
                "Ground-truth mask (optional)",
                type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
                key="single_mask",
                help="RGB mask using the dataset palette — enables metrics and error overlays.",
            )
        if image_file is not None:
            image_arr = upload_to_image(image_file)
            st.image(image_arr, caption="Input SAR", width=420)
    else:
        samples = load_demo_samples()
        if not samples:
            st.info("No built-in samples found. Add images to `demo_samples/` or switch to Upload image.")
        else:
            gallery = st.columns(3)
            for i, item in enumerate(samples):
                with gallery[i % 3]:
                    st.image(str(item["image_path"]), width="stretch")
                    label = item["id"] + (f" · {item['note']}" if item.get("note") else "")
                    st.caption(label)

            labels = {s["id"]: (f"{s['id']} — {s['note']}" if s.get("note") else s["id"]) for s in samples}
            chosen_id = st.selectbox(
                "Sample scene",
                [s["id"] for s in samples],
                format_func=lambda key: labels[key],
                key="sample_choice",
            )
            sample = next(s for s in samples if s["id"] == chosen_id)
            image_arr = read_image_rgb(sample["image_path"])
            st.image(image_arr, caption=f"Sample {sample['id']}", width=520)

    with st.expander("Inference settings", expanded=False):
        s1, s2 = st.columns(2)
        quality = s1.selectbox(
            "Quality",
            ["Accurate (384 / stride 288)", "Fast (256 / stride 192)"],
            index=0,
            help="Accurate matches the Kaggle evaluation; Fast is quicker on CPU.",
        )
        alpha = s2.slider("Overlay opacity", 0.2, 0.9, 0.55, 0.05)

    run = st.button("Run inference", type="primary", width="stretch", disabled=image_arr is None)
    if run and image_arr is not None:
        tile, stride = (384, 288) if quality.startswith("Accurate") else (256, 192)
        mean, std, norm_source = normalization_for(exp, Path(st.session_state["_ckpt_path"]), Path(st.session_state["artifacts_dir"]) if st.session_state.get("artifacts_dir") else None, image_arr)
        device = torch.device(st.session_state["_device"])

        tensor = torch.from_numpy(normalize_image(image_arr, mean, std))
        progress = st.progress(0.0, text="Running sliding-window inference…")
        try:
            with torch.inference_mode():
                pred, _ = sliding_predict(
                    model,
                    tensor,
                    num_classes=NUM_CLASSES,
                    tile_size=tile,
                    stride=stride,
                    batch_size=min(int(exp.get("val_batch_size", 8)), 2) if IS_CLOUD else int(exp.get("val_batch_size", 8)),
                    device=device,
                    amp=(device.type == "cuda"),
                )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Inference failed: {exc}")
            return
        progress.progress(1.0, text="Inference complete.")

        run_dir = TMP_ROOT / f"single_{datetime.now():%Y%m%d_%H%M%S}"
        run_dir.mkdir(parents=True, exist_ok=True)
        input_path = run_dir / "input.png"
        pred_color_path = run_dir / "prediction_color.png"
        Image.fromarray(image_arr).save(input_path)
        Image.fromarray(colorize(pred)).save(pred_color_path)

        gt = None
        gt_metrics = None
        if sample is not None:
            gt, _ = read_mask_label(sample["mask_path"], min_match=0.0)
            if gt.shape != pred.shape:
                st.warning(
                    f"Sample mask size {gt.shape[::-1]} differs from image size {pred.shape[::-1]}; metrics skipped."
                )
                gt = None
            else:
                gt_metrics = metrics_from_confusion(confusion_from_pixels(pred, gt))
        elif mask_file is not None:
            tmp_mask = run_dir / "mask.png"
            tmp_mask.write_bytes(mask_file.getvalue())
            gt, info = read_mask_label(tmp_mask, min_match=0.0)
            if gt.shape != pred.shape:
                st.warning(f"Mask size {gt.shape[::-1]} differs from image size {pred.shape[::-1]}; metrics skipped.")
                gt = None
            else:
                gt_metrics = metrics_from_confusion(confusion_from_pixels(pred, gt))

        st.session_state["single_result"] = {
            "pred": pred,
            "gt": gt,
            "metrics": gt_metrics,
            "image": image_arr,
            "input_path": str(input_path),
            "pred_color_path": str(pred_color_path),
            "alpha": alpha,
            "norm_source": norm_source,
            "experiment": st.session_state["_exp_name"],
            "sample_id": sample["id"] if sample is not None else None,
            "tile": tile,
            "stride": stride,
        }

    result = st.session_state.get("single_result")
    if result is None:
        return

    st.markdown("### Results")
    sample_tag = f" · sample {result['sample_id']}" if result.get("sample_id") else ""
    st.caption(
        f"Model **{result['experiment']}**{sample_tag} · tiles {result['tile']} / stride {result['stride']} · "
        f"normalisation: {result['norm_source']}"
    )

    tab_pred, tab_overlay, tab_classes, tab_metrics = st.tabs(
        ["Prediction", "Overlay", "Class distribution", "Metrics"]
    )

    with tab_pred:
        image_comparison(
            img1=result["input_path"],
            img2=result["pred_color_path"],
            label1="SAR input",
            label2="Prediction",
            width=760,
            starting_position=50,
            make_responsive=True,
        )
        st.caption("Drag the handle to compare the input scene with the predicted class map.")

    with tab_overlay:
        alpha = st.slider("Opacity", 0.2, 0.9, float(result["alpha"]), 0.05, key="overlay_alpha")
        over = overlay_prediction(result["image"], result["pred"], alpha)
        st.image((over * 255).astype(np.uint8), caption="Prediction blended over the SAR image", width="stretch")

    with tab_classes:
        counts = np.bincount(result["pred"].reshape(-1), minlength=NUM_CLASSES)
        nonempty = [(CLASS_NAMES[i], int(counts[i])) for i in range(NUM_CLASSES) if counts[i] > 0]
        fig = go.Figure(
            go.Pie(
                labels=[c[0] for c in nonempty],
                values=[c[1] for c in nonempty],
                hole=0.58,
                marker=dict(colors=[CHART_COLORS[CLASS_NAMES.index(c[0])] for c in nonempty]),
                textinfo="label+percent",
            )
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig, height=430), width="stretch", theme=None, config={"displayModeBar": False})

    with tab_metrics:
        gt = result["gt"]
        metrics = result["metrics"]
        if gt is None or metrics is None:
            st.info(
                "Pick a built-in sample or upload the ground-truth mask to compute IoU, Dice, "
                "precision, recall and a confusion matrix."
            )
        else:
            metric_cards(metrics)
            st.markdown("#### Per-class metrics")
            st.dataframe(metrics_table(metrics), width="stretch", hide_index=True)
            left, right = st.columns(2)
            with left:
                fig = per_class_figure(metrics, title="Per-class scores")
                st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
            with right:
                fig = confusion_figure(confusion_from_pixels(result["pred"], gt), title="Single-image confusion")
                st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
            st.image(
                error_overlay(result["image"], gt, result["pred"]),
                caption="Error map (red = misclassified pixels)",
                width="stretch",
            )

    st.markdown("### Download")
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Prediction mask (PNG)",
        data=img_to_png_bytes(colorize(result["pred"])),
        file_name="prediction_color.png",
        mime="image/png",
        width="stretch",
    )
    d2.download_button(
        "Prediction labels (PNG)",
        data=img_to_png_bytes(result["pred"]),
        file_name="prediction_labels.png",
        mime="image/png",
        width="stretch",
    )
    if result["metrics"] is not None:
        d3.download_button(
            "Metrics (JSON)",
            data=json.dumps(result["metrics"], indent=2),
            file_name="single_image_metrics.json",
            mime="application/json",
            width="stretch",
        )


# ---------------------------------------------------------------------------
# Page: Batch Evaluation
# ---------------------------------------------------------------------------


def page_batch() -> None:
    st.markdown("## Batch evaluation")
    st.caption("Evaluate the model on the official test split (or any folder with images + masks).")

    bundle = require_model()
    if bundle is None:
        return
    model, exp, meta = bundle

    c1, c2, c3 = st.columns([2.2, 1.0, 1.0])
    data_root = c1.text_input(
        "Dataset root",
        placeholder=r"C:\...\oil-spill  (contains test/images and test/labels)",
        key="batch_data_root",
    )
    max_images = c2.number_input("Max images", min_value=1, max_value=110, value=20, step=1, key="batch_max")
    quality = c3.selectbox("Quality", ["Accurate", "Fast"], index=0, key="batch_quality")

    run = st.button("Run test evaluation", type="primary", width="stretch", disabled=not data_root.strip())
    if run:
        try:
            dirs = find_dataset_dirs(Path(data_root))
            pairs = pair_files(dirs["test"]["images"], dirs["test"]["masks"])[: int(max_images)]
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read the dataset: {exc}")
            return

        tile, stride = (384, 288) if quality == "Accurate" else (256, 192)
        image_arr_example = read_image_rgb(pairs[0].image)
        mean, std, norm_source = normalization_for(
            exp, Path(st.session_state["_ckpt_path"]),
            Path(st.session_state["artifacts_dir"]) if st.session_state.get("artifacts_dir") else None,
            image_arr_example,
        )
        device = torch.device(st.session_state["_device"])
        run_dir = TMP_ROOT / f"batch_{datetime.now():%Y%m%d_%H%M%S}"
        pred_dir = run_dir / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)

        cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        rows: List[Dict[str, Any]] = []
        progress = st.progress(0.0, text="Starting…")
        for i, pair in enumerate(pairs):
            img = read_image_rgb(pair.image)
            mask, _ = read_mask_label(pair.mask, min_match=0.5)
            if mask.shape != img.shape[:2]:
                import cv2

                mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            tensor = torch.from_numpy(normalize_image(img, mean, std))
            with torch.inference_mode():
                pred, _ = sliding_predict(
                    model,
                    tensor,
                    num_classes=NUM_CLASSES,
                    tile_size=tile,
                    stride=stride,
                    batch_size=min(int(exp.get("val_batch_size", 8)), 2) if IS_CLOUD else int(exp.get("val_batch_size", 8)),
                    device=device,
                    amp=(device.type == "cuda"),
                )
            cm += confusion_from_pixels(pred, mask)
            rows.append(per_image_metrics(pred, mask, pair.stem))
            Image.fromarray(colorize(pred)).save(pred_dir / f"{pair.stem}.png")
            progress.progress((i + 1) / len(pairs), text=f"{i + 1}/{len(pairs)} · {pair.stem}")

        metrics = metrics_from_confusion(cm)
        progress.progress(1.0, text="Evaluation complete.")
        st.session_state["batch_result"] = {
            "metrics": metrics,
            "rows": rows,
            "cm": cm,
            "pairs": [(p.stem, str(p.image), str(p.mask)) for p in pairs],
            "run_dir": str(run_dir),
            "pred_dir": str(pred_dir),
            "experiment": st.session_state["_exp_name"],
            "norm_source": norm_source,
            "tile": tile,
            "stride": stride,
        }

    result = st.session_state.get("batch_result")
    if result is None:
        st.info("Choose a dataset root and press **Run test evaluation**. Use Max images to keep CPU runs quick.")
        return

    metrics = result["metrics"]
    df = pd.DataFrame(result["rows"])
    st.markdown("### Summary")
    st.caption(
        f"Model **{result['experiment']}** · {len(df)} images · tiles {result['tile']} / stride {result['stride']}"
    )
    metric_cards(metrics)

    tab_cm, tab_class, tab_fail, tab_all = st.tabs(
        ["Confusion matrix", "Per class", "Failure cases", "All images"]
    )

    with tab_cm:
        st.plotly_chart(
            confusion_figure(np.asarray(result["cm"])),
            width="stretch",
            theme=None,
            config={"displayModeBar": False},
        )

    with tab_class:
        left, right = st.columns([1.1, 1.0])
        with left:
            st.plotly_chart(
                per_class_figure(metrics),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )
        with right:
            st.dataframe(metrics_table(metrics), width="stretch", hide_index=True)

    with tab_fail:
        if "dice_oil" not in df.columns:
            st.info("No per-image metrics available.")
        else:
            show = df.copy()
            show = show.sort_values("dice_oil")
            cols = [c for c in ["name", "miou", "dice_oil", "dice_lookalike", "dice_ships", "oil_fn", "lookalike_to_oil", "ship_fn"] if c in show.columns]
            st.markdown("**Worst oil-spill Dice**")
            st.dataframe(show[cols].head(15), width="stretch", hide_index=True)

            worst = show.head(6)
            gallery_dir = Path(result["run_dir"]) / "gallery"
            gallery_dir.mkdir(exist_ok=True)
            pair_map = {name: (img, mask) for name, img, mask in result["pairs"]}
            for _, row in worst.iterrows():
                name = row["name"]
                if name not in pair_map:
                    continue
                img_path, mask_path = pair_map[name]
                pred_path = Path(result["pred_dir"]) / f"{name}.png"
                if not pred_path.exists():
                    continue
                pred = np.array(Image.open(pred_path))
                mask, _ = read_mask_label(Path(mask_path), min_match=0.0)
                img = read_image_rgb(Path(img_path))
                if mask.shape != pred.shape:
                    continue
                title = f"{name} · mIoU {row['miou']:.3f} · oil Dice {row['dice_oil']:.3f}"
                make_qualitative_grid(img, mask, pred, title, gallery_dir / f"{name}.png")
            galleries = sorted(gallery_dir.glob("*.png"))
            if galleries:
                st.markdown("**Qualitative failure panels**")
                cols = st.columns(2)
                for i, path in enumerate(galleries[:6]):
                    cols[i % 2].image(str(path), width="stretch")

    with tab_all:
        st.dataframe(df, width="stretch", hide_index=True)

    st.markdown("### Download")
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("metrics.json", json.dumps(metrics, indent=2))
        zf.writestr("per_image.csv", df.to_csv(index=False))
        for png in sorted(Path(result["pred_dir"]).glob("*.png")):
            zf.write(png, arcname=f"predictions/{png.name}")
    zip_buf.seek(0)
    st.download_button(
        "Download evaluation bundle (ZIP)",
        data=zip_buf.read(),
        file_name="oilspill_evaluation.zip",
        mime="application/zip",
        width="stretch",
    )


# ---------------------------------------------------------------------------
# Page: Model Comparison
# ---------------------------------------------------------------------------


def page_compare() -> None:
    st.markdown("## Model comparison")
    st.caption("Compare every documented experiment from the saved Kaggle summary.")

    artifacts = st.text_input(
        "Artifacts folder",
        value=st.session_state.get("artifacts_dir") or (str(DEFAULT_ARTIFACTS_DIR) if DEFAULT_ARTIFACTS_DIR.exists() else ""),
        placeholder=r"C:\...\oilspill_runs",
        key="compare_dir",
    )
    summary_path = Path(artifacts) / "summary.csv" if artifacts.strip() else None
    if summary_path is None or not summary_path.exists():
        st.info("Point to the extracted `oilspill_runs` folder that contains `summary.csv`.")
        return

    summary = pd.read_csv(summary_path)
    for col in ["test_miou", "test_rare_dice", "test_pixel_accuracy", "val_miou", "val_rare_dice", "val_pixel_accuracy"]:
        if col in summary.columns:
            summary[col] = pd.to_numeric(summary[col], errors="coerce")

    best = summary.sort_values("test_miou", ascending=False).iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best experiment", str(best["experiment"]))
    c2.metric("Test mIoU", f"{best['test_miou']:.4f}")
    c3.metric("Rare-class Dice", f"{best['test_rare_dice']:.4f}")
    c4.metric("Pixel accuracy", f"{best['test_pixel_accuracy']:.4f}")

    st.markdown("### Test scores by experiment")
    fig = go.Figure()
    for col, label, color in [
        ("test_miou", "Test mIoU", CHART_COLORS[0]),
        ("test_rare_dice", "Rare-class Dice", CHART_COLORS[1]),
        ("test_pixel_accuracy", "Pixel accuracy", CHART_COLORS[3]),
    ]:
        if col in summary.columns:
            fig.add_bar(name=label, x=summary["experiment"], y=summary[col], marker_color=color)
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 1], title="score", gridcolor="rgba(255,255,255,.06)"))
    st.plotly_chart(style_fig(fig, height=440), width="stretch", theme=None, config={"displayModeBar": False})

    st.markdown("### Experiment table")
    cols = [
        "experiment", "status", "model", "loss", "augmentation", "fine_tuning",
        "best_epoch", "val_miou", "test_miou", "test_rare_dice", "test_pixel_accuracy",
        "parameters", "train_minutes",
    ]
    show = summary[[c for c in cols if c in summary.columns]].copy()
    st.dataframe(show, width="stretch", hide_index=True)

    per_class_path = Path(artifacts) / "per_class_test.csv"
    if per_class_path.exists():
        st.markdown("### Per-class IoU heatmap")
        pc = pd.read_csv(per_class_path)
        pivot = pc.pivot_table(index="experiment", columns="class_name", values="test_iou")
        order = [c for c in CLASS_NAMES if c in pivot.columns]
        pivot = pivot[order]
        fig = go.Figure(
            go.Heatmap(
                z=pivot.values,
                x=pivot.columns,
                y=pivot.index,
                colorscale=[[0, "#0B1220"], [0.5, "#155E75"], [1, "#00E5FF"]],
                zmin=0,
                zmax=1,
                text=np.vectorize(lambda v: f"{v:.3f}")(pivot.values.astype(float)),
                texttemplate="%{text}",
                hovertemplate="Experiment: %{y}<br>Class: %{x}<br>IoU: %{z:.4f}<extra></extra>",
                colorbar=dict(title="IoU"),
            )
        )
        st.plotly_chart(style_fig(fig, height=430, title="Test IoU per class"), width="stretch", theme=None, config={"displayModeBar": False})

    st.markdown("### Training curves")
    experiments = [e for e in summary["experiment"].tolist()]
    chosen = st.selectbox("Experiment", experiments, index=len(experiments) - 1, key="compare_exp")
    history_path = Path(artifacts) / "experiments" / chosen / "history.json"
    if history_path.exists():
        history = load_json(history_path, []) or []
        if history:
            epochs = [int(h.get("epoch", i + 1)) for i, h in enumerate(history)]
            loss_fig = go.Figure()
            loss_fig.add_scatter(x=epochs, y=[h.get("train_loss") for h in history], name="Train loss", line=dict(color=CHART_COLORS[1], width=2.5))
            loss_fig.add_scatter(x=epochs, y=[h.get("val_loss") for h in history], name="Validation loss", line=dict(color=CHART_COLORS[2], width=2.5))
            loss_fig.update_layout(xaxis_title="Epoch", yaxis_title="Loss", yaxis=dict(gridcolor="rgba(255,255,255,.06)"))
            st.plotly_chart(style_fig(loss_fig, height=380, title="Loss"), width="stretch", theme=None, config={"displayModeBar": False})

            score_fig = go.Figure()
            score_fig.add_scatter(x=epochs, y=[h.get("val_miou") for h in history], name="Val mIoU", line=dict(color=CHART_COLORS[3], width=2.5))
            score_fig.add_scatter(x=epochs, y=[h.get("val_rare_dice") for h in history], name="Val rare Dice", line=dict(color=CHART_COLORS[4], width=2.5))
            score_fig.update_layout(xaxis_title="Epoch", yaxis_title="Score", yaxis=dict(range=[0, 1], gridcolor="rgba(255,255,255,.06)"))
            st.plotly_chart(style_fig(score_fig, height=380, title="Validation scores"), width="stretch", theme=None, config={"displayModeBar": False})
        else:
            st.info("No history records for this experiment.")
    else:
        st.info("Training history not found for this experiment.")


# ---------------------------------------------------------------------------
# Page: About
# ---------------------------------------------------------------------------


def page_about() -> None:
    st.markdown("## About")
    st.markdown(
        "**Oil Spill Segmentation Studio** is a local UI for the Assignment 2 models. "
        "It runs the same sliding-window inference used for the Kaggle evaluation."
    )

    st.markdown("### Classes and palette")
    st.markdown(class_chips_html(), unsafe_allow_html=True)

    st.markdown("### Built-in samples")
    st.markdown(
        "The `demo_samples/` folder ships nine real test scenes with their official ground-truth "
        "masks, so the app can be tried without uploading anything. They were extracted from the "
        "saved qualitative panels of the Kaggle runs."
    )

    st.markdown("### Metrics")
    st.markdown(
        "- **mIoU** — mean intersection-over-union across present classes.\n"
        "- **Dice / F1** — harmonic mean of precision and recall per class.\n"
        "- **Rare-class Dice** — mean Dice over oil, look-alike and ships (the classes that matter most).\n"
        "- **Pixel accuracy** — fraction of correctly classified pixels (supplementary; sea-dominated)."
    )

    st.markdown("### Checkpoint selection")
    st.markdown(
        "Best checkpoints maximise `0.5 × validation mIoU + 0.5 × mean Dice(oil, look-alike, ships)`, "
        "with early stopping. The official test split is never used for tuning."
    )

    st.markdown("### Artifacts layout")
    st.code(
        "oilspill_runs/\n"
        "├── summary.csv\n"
        "├── per_class_test.csv\n"
        "├── image_stats.json\n"
        "└── experiments/\n"
        "    └── <experiment>/\n"
        "        ├── best.pt\n"
        "        ├── history.json\n"
        "        ├── metrics_test.json\n"
        "        └── qualitative/",
        language="text",
    )

    st.markdown("### UI stack")
    st.markdown(
        "- `streamlit` — app framework\n"
        "- `streamlit-option-menu` — sidebar navigation\n"
        "- `streamlit-image-comparison` — before/after slider\n"
        "- `plotly` — interactive charts\n"
        "- `torch` / `torchvision` — inference"
    )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if page == "Overview":
    page_overview()
elif page == "Analyze Image":
    page_analyze()
elif page == "Batch Evaluation":
    page_batch()
elif page == "Model Comparison":
    page_compare()
else:
    page_about()
