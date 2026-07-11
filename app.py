from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from scipy import stats

register_heif_opener()


st.set_page_config(page_title="Leaf Freshness Lab", page_icon="🌿", layout="wide")

# Increment whenever cached image outputs or calibration logic changes.
ANALYSIS_VERSION = "2026-07-10-perspective-24patch-v5"


@dataclass(frozen=True)
class Settings:
    green_h_low: int
    green_h_high: int
    yellow_h_low: int
    yellow_h_high: int
    brown_h_low: int
    brown_h_high: int
    min_saturation: int
    weight_influence: float


FILENAME_RE = re.compile(
    r"^(?P<day>D\d+)[_-](?P<system>S[^_-]+)[_-](?P<sample>[^_-]+)[_-](?P<treatment>[CN])(?:[_-].*)?$",
    re.IGNORECASE,
)


def normalize_name(name: str) -> str:
    return Path(str(name)).stem.strip().lower()


class MemoryUpload(io.BytesIO):
    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name = name

    def getvalue(self) -> bytes:
        return super().getvalue()


def images_from_zip(uploaded) -> list[MemoryUpload]:
    supported = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic", ".heif"}
    with zipfile.ZipFile(io.BytesIO(uploaded.getvalue())) as archive:
        members = [m for m in archive.infolist() if not m.is_dir() and Path(m.filename).suffix.lower() in supported]
        return [MemoryUpload(archive.read(member), Path(member.filename).name) for member in members]


def local_demo_images(folder_name: str = "images") -> list[MemoryUpload]:
    folder = Path(__file__).parent / "demo_data" / folder_name
    return [MemoryUpload(path.read_bytes(), path.name) for path in sorted(folder.glob("*")) if path.is_file()]


def parse_filename(filename: str) -> dict[str, object]:
    stem = Path(filename).stem
    match = FILENAME_RE.match(stem)
    if not match:
        return {
            "day": np.nan,
            "day_number": np.nan,
            "system": "Unparsed",
            "sample": "Unparsed",
            "treatment_code": "?",
            "treatment": "Unparsed",
            "parsed_ok": False,
        }
    values = match.groupdict()
    code = values["treatment"].upper()
    return {
        "day": values["day"].upper(),
        "day_number": int(values["day"][1:]),
        "system": values["system"].upper(),
        "sample": values["sample"],
        "treatment_code": code,
        "treatment": "Coated" if code == "C" else "Non-coated",
        "parsed_ok": True,
    }


def order_quad(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).ravel()
    ordered[0], ordered[2] = points[np.argmin(sums)], points[np.argmax(sums)]
    ordered[1], ordered[3] = points[np.argmin(diffs)], points[np.argmax(diffs)]
    return ordered


def full_colorchecker_calibration(rgb: np.ndarray) -> tuple[np.ndarray, dict[str, object]] | None:
    """Perspective-rectify the image plane and fit a Macbeth 24-patch 3x3 CCM."""
    if not hasattr(cv2, "mcc") or not hasattr(cv2, "ccm"):
        return None
    height, width = rgb.shape[:2]
    detect_scale = min(1.0, 1400 / max(height, width))
    detection_image = cv2.resize(rgb, None, fx=detect_scale, fy=detect_scale, interpolation=cv2.INTER_AREA) if detect_scale < 1 else rgb
    detector = cv2.mcc.CCheckerDetector_create()
    if not detector.process(cv2.cvtColor(detection_image, cv2.COLOR_RGB2BGR), cv2.mcc.MCC24, 1):
        return None
    checker = detector.getBestColorChecker()
    box = order_quad(checker.getBox() / detect_scale)

    top_width = np.linalg.norm(box[1] - box[0])
    bottom_width = np.linalg.norm(box[2] - box[3])
    canonical_width = max(120, int(round((top_width + bottom_width) / 2)))
    canonical_height = max(70, int(round(canonical_width * 6.3 / 10.8)))
    destination = np.array([[0, 0], [canonical_width, 0], [canonical_width, canonical_height], [0, canonical_height]], dtype=np.float32)
    base_h = cv2.getPerspectiveTransform(box, destination)
    image_corners = np.array([[[0, 0], [width, 0], [width, height], [0, height]]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(image_corners, base_h)[0]
    min_xy, max_xy = np.floor(transformed.min(axis=0)), np.ceil(transformed.max(axis=0))
    out_width, out_height = int(max_xy[0] - min_xy[0]), int(max_xy[1] - min_xy[1])
    if out_width <= 0 or out_height <= 0 or out_width * out_height > width * height * 4:
        return None
    translation = np.array([[1, 0, -min_xy[0]], [0, 1, -min_xy[1]], [0, 0, 1]], dtype=np.float64)
    homography = translation @ base_h
    rectified = cv2.warpPerspective(rgb, homography, (out_width, out_height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    card_left, card_top = int(round(-min_xy[0])), int(round(-min_xy[1]))
    card_right, card_bottom = card_left + canonical_width, card_top + canonical_height

    charts = checker.getChartsRGB()
    measured = charts[:, 1].copy().reshape(24, 1, 3).astype(np.float64) / 255.0
    model = cv2.ccm.ColorCorrectionModel(measured, cv2.ccm.COLORCHECKER_Macbeth)
    model.setColorSpace(cv2.ccm.COLOR_SPACE_sRGB)
    model.setCCM_TYPE(cv2.ccm.CCM_3x3)
    model.setDistance(cv2.ccm.DISTANCE_CIE2000)
    model.setLinear(cv2.ccm.LINEARIZATION_COLORPOLYFIT)
    model.setLinearDegree(3)
    model.setSaturatedThreshold(0, 0.98)
    model.run()
    corrected = np.clip(model.infer(rectified.astype(np.float64) / 255.0) * 255.0, 0, 255).astype(np.uint8)
    ccm = np.asarray(model.getCCM(), dtype=float).reshape(3, 3)
    card_area_px = float(canonical_width * canonical_height)
    diagnostics: dict[str, object] = {
        "card_detected": True,
        "calibration_confidence": "High (24 patches)",
        "leaf_scale_available": True,
        "perspective_corrected": True,
        "color_transform": "Macbeth 24-patch CCM 3x3",
        "color_correction_loss": float(model.getLoss()),
        "card_left": card_left, "card_top": card_top, "card_right": card_right, "card_bottom": card_bottom,
        "card_area_px": card_area_px,
        "pixels_per_cm2": card_area_px / (10.8 * 6.3),
        "rectified_width_px": out_width, "rectified_height_px": out_height,
        "_segmentation_image": rectified,
    }
    for row in range(3):
        for col in range(3):
            diagnostics[f"ccm_{row}{col}"] = ccm[row, col]
    return corrected, diagnostics


def calibrate_from_color_card(rgb: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
    """Use full 24-patch calibration; fall back to neutral-patch normalization."""
    try:
        full = full_colorchecker_calibration(rgb)
        if full is not None:
            return full
    except (cv2.error, ValueError, TypeError, FloatingPointError):
        pass
    height, width = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    candidate = ((hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 45)).astype(np.uint8) * 255
    # The card is positioned in the upper-left acquisition zone.
    candidate[int(height * 0.48):, :] = 0
    candidate[:, int(width * 0.68):] = 0
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    components = []
    image_area = height * width
    for idx in range(1, count):
        x, y, w, h, area = stats[idx]
        aspect = w / max(h, 1)
        rectangularity = area / max(w * h, 1)
        if image_area * 0.00015 <= area <= image_area * 0.012 and 0.45 <= aspect <= 2.2 and rectangularity >= 0.45:
            components.append((x, y, w, h, area))
    if len(components) < 8:
        return rgb, {"card_detected": False, "calibration_confidence": "Not detected", "leaf_scale_available": False}

    x_min = min(x for x, y, w, h, area in components)
    x_max = max(x + w for x, y, w, h, area in components)
    y_min = min(y for x, y, w, h, area in components)
    y_max = max(y + h for x, y, w, h, area in components)
    colored_width = x_max - x_min
    # The six colored columns occupy approximately 90% of the card width.
    card_width = colored_width / 0.90
    card_height = card_width * (6.3 / 10.8)
    left = int(max(0, x_min - 0.05 * card_width))
    top = int(max(0, y_min - 0.06 * card_height))
    right = int(min(width, left + card_width))
    bottom = int(min(height, top + card_height))
    if right - left < 50 or bottom - top < 30:
        return rgb, {"card_detected": False, "calibration_confidence": "Not detected", "leaf_scale_available": False}

    # Sample the six neutral patches in the bottom row. A robust aggregate of
    # the mid-gray patches estimates per-channel illumination imbalance.
    neutral_samples = []
    for col in range(6):
        cx = left + (col + 0.5) * (right - left) / 6
        cy = top + 0.875 * (bottom - top)
        rx = max(2, int((right - left) / 6 * 0.18))
        ry = max(2, int((bottom - top) / 4 * 0.18))
        patch = rgb[max(0, int(cy - ry)):min(height, int(cy + ry)), max(0, int(cx - rx)):min(width, int(cx + rx))]
        if patch.size:
            neutral_samples.append(np.median(patch.reshape(-1, 3), axis=0))
    gains = np.ones(3, dtype=float)
    if len(neutral_samples) >= 4:
        neutral = np.asarray(neutral_samples[1:5], dtype=float)
        channel_means = np.median(neutral, axis=0)
        target = channel_means.mean()
        gains = np.clip(target / np.maximum(channel_means, 1), 0.75, 1.30)
    corrected = np.clip(rgb.astype(np.float32) * gains.reshape(1, 1, 3), 0, 255).astype(np.uint8)

    card_area_px = float((right - left) * (bottom - top))
    pixels_per_cm2 = card_area_px / (10.8 * 6.3)
    detected_count = len(components)
    confidence = "High" if detected_count >= 14 else "Moderate"
    return corrected, {
        "card_detected": True,
        "calibration_confidence": confidence,
        "perspective_corrected": False,
        "color_transform": "Neutral-patch white balance fallback",
        "leaf_scale_available": True,
        "card_left": left,
        "card_top": top,
        "card_right": right,
        "card_bottom": bottom,
        "card_area_px": card_area_px,
        "pixels_per_cm2": pixels_per_cm2,
        "wb_gain_r": gains[0],
        "wb_gain_g": gains[1],
        "wb_gain_b": gains[2],
    }


def segment_leaf(rgb: np.ndarray, exclusion_box: tuple[int, int, int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return leaf mask and a visualization. Designed for plain/light backgrounds."""
    small = rgb
    scale = 1.0
    if max(rgb.shape[:2]) > 1200:
        scale = 1200 / max(rgb.shape[:2])
        small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    saturation = hsv[:, :, 1]
    lightness = lab[:, :, 0]
    # Chromatic pixels plus darker, non-neutral pixels capture green, yellow, and brown tissue.
    # The experiment uses a dark background and an off-white paper backing. Chroma
    # separates living/damaged tissue from both more reliably than brightness alone.
    border_pixels = np.concatenate([
        lab[int(lab.shape[0] * 0.90):, :, :].reshape(-1, 3),
        lab[:, int(lab.shape[1] * 0.92):, :].reshape(-1, 3),
    ])
    background_lab = np.median(border_pixels, axis=0)
    background_distance = np.linalg.norm(lab.astype(np.float32) - background_lab.reshape(1, 1, 3), axis=2)
    chromatic_or_darker = (saturation > 38) | (lightness.astype(np.float32) < float(background_lab[0]) - 8)
    mask = (chromatic_or_darker & (lightness < 248) & (background_distance > 8)).astype(np.uint8) * 255
    if exclusion_box:
        left, top, right, bottom = exclusion_box
        left, top, right, bottom = (int(left * scale), int(top * scale), int(right * scale), int(bottom * scale))
        mask[max(0, top):min(mask.shape[0], bottom), max(0, left):min(mask.shape[1], right)] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count > 1:
        min_area = small.shape[0] * small.shape[1] * 0.002
        valid = []
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            touches_border = x <= 1 or y <= 1 or x + w >= small.shape[1] - 1 or y + h >= small.shape[0] - 1
            fills_image = area >= small.shape[0] * small.shape[1] * 0.60
            if area >= min_area and not touches_border and not fills_image:
                valid.append(i)
        if valid:
            # Retain substantial components (useful when several leaves share one photo).
            largest = max(stats[i, cv2.CC_STAT_AREA] for i in valid)
            keep = [i for i in valid if stats[i, cv2.CC_STAT_AREA] >= largest * 0.08]
            mask = np.isin(labels, keep).astype(np.uint8) * 255
        else:
            mask = np.zeros_like(mask)

    foreground_fraction = float(np.count_nonzero(mask)) / mask.size
    if foreground_fraction < 0.08 or foreground_fraction > 0.60:
        # Low-chroma or unusually tinted sessions need a spatial color model.
        # GrabCut learns foreground/background distributions within the image and
        # is used only as a fallback when threshold segmentation is implausible.
        gc_scale = min(1.0, 600 / max(small.shape[:2]))
        gc_image = cv2.resize(small, None, fx=gc_scale, fy=gc_scale, interpolation=cv2.INTER_AREA) if gc_scale < 1 else small
        grab_mask = np.zeros(gc_image.shape[:2], dtype=np.uint8)
        rect = (
            int(gc_image.shape[1] * 0.16),
            int(gc_image.shape[0] * 0.10),
            int(gc_image.shape[1] * 0.72),
            int(gc_image.shape[0] * 0.86),
        )
        bg_model = np.zeros((1, 65), np.float64)
        fg_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(cv2.cvtColor(gc_image, cv2.COLOR_RGB2BGR), grab_mask, rect, bg_model, fg_model, 2, cv2.GC_INIT_WITH_RECT)
        mask = np.where((grab_mask == cv2.GC_FGD) | (grab_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        if gc_scale < 1:
            mask = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
        # Remove neutral paper that GrabCut may group with the leaf; the final
        # external contour fill restores pale veins inside the chromatic outline.
        mask[(saturation <= 35) | (lightness >= 135)] = 0
        if exclusion_box:
            left, top, right, bottom = exclusion_box
            left, top, right, bottom = (int(left * scale), int(top * scale), int(right * scale), int(bottom * scale))
            mask[max(0, top):min(mask.shape[0], bottom), max(0, left):min(mask.shape[1], right)] = 0
        fallback_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if fallback_contours:
            leaf_contour = max(fallback_contours, key=cv2.contourArea)
            mask = np.zeros_like(mask)
            cv2.drawContours(mask, [leaf_contour], -1, 255, thickness=cv2.FILLED)

    # Fill low-saturation veins/highlights inside retained leaf silhouettes.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
        mask = filled

    if scale != 1.0:
        mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    overlay = rgb.copy()
    overlay[mask == 0] = (overlay[mask == 0] * 0.18).astype(np.uint8)
    return mask > 0, overlay


def analyze_image(rgb: np.ndarray, settings: Settings) -> tuple[dict[str, float], np.ndarray]:
    corrected, calibration = calibrate_from_color_card(rgb)
    segmentation_image = calibration.pop("_segmentation_image", corrected)
    exclusion = None
    if calibration.get("card_detected"):
        exclusion = (calibration["card_left"], calibration["card_top"], calibration["card_right"], calibration["card_bottom"])
    mask, _ = segment_leaf(segmentation_image, exclusion)
    overlay = corrected.copy()
    overlay[mask == 0] = (overlay[mask == 0] * 0.18).astype(np.uint8)
    pixels = int(mask.sum())
    if pixels < 100:
        raise ValueError("Leaf segmentation found too little foreground. Try a clearer, plain background.")

    hsv = cv2.cvtColor(corrected, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    chromatic = s >= settings.min_saturation
    green = mask & chromatic & (h >= settings.green_h_low) & (h <= settings.green_h_high)
    yellow = mask & chromatic & (h >= settings.yellow_h_low) & (h <= settings.yellow_h_high)
    brown = mask & chromatic & (h >= settings.brown_h_low) & (h <= settings.brown_h_high) & (v < 205)
    # Very dark tissue is considered damaged regardless of hue.
    damaged = brown | (mask & (v < 55))

    green_ratio = green.sum() / pixels
    yellow_ratio = yellow.sum() / pixels
    brown_ratio = damaged.sum() / pixels
    degradation = np.clip(0.55 * yellow_ratio + 1.0 * brown_ratio, 0, 1)
    image_freshness = np.clip(100 * (0.65 * green_ratio + 0.35 * (1 - degradation)), 0, 100)
    leaf_area_cm2 = pixels / calibration["pixels_per_cm2"] if calibration.get("leaf_scale_available") else np.nan
    return {
        "leaf_area_px": pixels,
        "leaf_area_pct": 100 * pixels / mask.size,
        "leaf_area_cm2": leaf_area_cm2,
        "green_ratio": green_ratio,
        "yellow_ratio": yellow_ratio,
        "brown_damaged_ratio": brown_ratio,
        "color_degradation_index": degradation,
        "image_freshness_score": image_freshness,
        **calibration,
    }, overlay


def compact_preview(rgb: np.ndarray, max_side: int = 640) -> bytes:
    image = Image.fromarray(rgb)
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=82, optimize=True)
    return buffer.getvalue()


@st.cache_data(show_spinner=False, max_entries=1200)
def analyze_file(data: bytes, filename: str, settings: Settings, analysis_version: str) -> tuple[dict[str, object], bytes, bytes]:
    _ = analysis_version  # Explicit cache-key component.
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    rgb = np.asarray(image)
    metrics, overlay = analyze_image(rgb, settings)
    return {"filename": filename, **parse_filename(filename), **metrics}, compact_preview(rgb), compact_preview(overlay)


def load_weight_file(uploaded) -> pd.DataFrame:
    raw = uploaded.getvalue()
    suffix = Path(uploaded.name).suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        frame = pd.read_excel(io.BytesIO(raw))
    else:
        frame = pd.read_csv(io.BytesIO(raw), sep=None, engine="python")
    frame.columns = [str(c).strip().lower().replace(" ", "_") for c in frame.columns]
    return frame


def attach_weights(results: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "filename": ["filename", "file", "image", "image_name", "name"],
        "weight": ["weight", "current_weight", "weight_g", "mass", "mass_g"],
        "initial_weight": ["initial_weight", "initial_weight_g", "day0_weight", "baseline_weight"],
        "weight_retention": ["weight_retention", "retention", "weight_retention_pct", "retention_pct"],
    }
    found = {key: next((c for c in names if c in weights.columns), None) for key, names in aliases.items()}
    if not found["filename"]:
        raise ValueError("Weight file needs a filename column (for example: filename or image_name).")
    w = weights.copy()
    w["_key"] = w[found["filename"]].map(normalize_name)
    for target in ("weight", "initial_weight", "weight_retention"):
        if found[target]:
            w[target] = pd.to_numeric(w[found[target]], errors="coerce")
    if "weight_retention" not in w and {"weight", "initial_weight"}.issubset(w.columns):
        w["weight_retention"] = 100 * w["weight"] / w["initial_weight"].replace(0, np.nan)
    if "weight_retention" not in w and "weight" in w:
        # Derive each leaf's baseline from its D1 record using filename metadata.
        parsed = pd.DataFrame([parse_filename(str(name)) for name in w[found["filename"]]])
        for column in ["day_number", "system", "sample", "treatment_code"]:
            w[f"_parsed_{column}"] = parsed[column].to_numpy()
        identity = ["_parsed_system", "_parsed_sample", "_parsed_treatment_code"]
        baselines = (
            w.loc[w["_parsed_day_number"] == 1, identity + ["weight"]]
            .dropna(subset=["weight"])
            .drop_duplicates(identity, keep="last")
            .rename(columns={"weight": "initial_weight"})
        )
        w = w.merge(baselines, on=identity, how="left")
        w["weight_retention"] = 100 * w["weight"] / w["initial_weight"].replace(0, np.nan)
    if "weight_retention" not in w:
        raise ValueError("Provide relative weight, or daily weights containing a D1 baseline for each leaf.")
    # Accept retention represented as 0–1 or 0–100.
    if w["weight_retention"].dropna().median() <= 1.5:
        w["weight_retention"] *= 100
    w["weight_retention"] = w["weight_retention"].where(w["weight_retention"].notna(), np.nan)
    keep = ["_key", "weight_retention"] + [c for c in ("weight", "initial_weight") if c in w]
    w = w[keep].drop_duplicates("_key", keep="last")
    out = results.assign(_key=results["filename"].map(normalize_name)).merge(w, on="_key", how="left").drop(columns="_key")
    return out


def final_score(frame: pd.DataFrame, influence: float) -> pd.Series:
    retention_score = frame.get("weight_retention", pd.Series(np.nan, index=frame.index)).clip(0, 100)
    combined = (1 - influence) * frame["image_freshness_score"] + influence * retention_score
    return combined.where(retention_score.notna(), frame["image_freshness_score"])


def summary_table(frame: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    return (
        frame.groupby(groups, dropna=False)["freshness_score"]
        .agg(mean="mean", std="std", sample_size="count")
        .reset_index()
        .round({"mean": 2, "std": 2})
    )


def styled_metric(value: float) -> str:
    if value >= 75:
        return "Fresh"
    if value >= 50:
        return "Moderate"
    return "Degraded"


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm family-wise error correction without an extra statistics dependency."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(values), np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    if not len(valid):
        return adjusted.tolist()
    order = valid[np.argsort(values[valid])]
    running = 0.0
    m = len(order)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * values[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted.tolist()


def hedges_g(a: pd.Series, b: pd.Series) -> float:
    x, y = a.dropna().to_numpy(float), b.dropna().to_numpy(float)
    if len(x) < 2 or len(y) < 2:
        return np.nan
    pooled = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
    if pooled == 0:
        return 0.0
    d = (x.mean() - y.mean()) / pooled
    correction = 1 - 3 / (4 * (len(x) + len(y)) - 9)
    return d * correction


st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {background:#f4f8f3; border:1px solid #dce8d8; padding:14px; border-radius:14px;}
    .hero {padding:1.3rem 1.5rem; border-radius:18px; background:linear-gradient(120deg,#edf7e8,#f7f4e8); margin-bottom:1rem;}
    .hero h1 {margin:0; color:#244a2a; font-size:2.15rem;}
    .hero p {margin:.45rem 0 0; color:#526154;}
    </style>
    <div class="hero"><h1>🌿 Leaf Freshness Lab</h1><p>Image-based postharvest quality screening for research and demonstration.</p></div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Analysis settings")
    if not hasattr(cv2, "mcc") or not hasattr(cv2, "ccm"):
        st.warning("Full 24-patch calibration is unavailable in this Python environment. Run the app with the project .venv or install opencv-contrib-python-headless.")
    st.caption("Hue ranges use OpenCV's 0–179 scale.")
    green_range = st.slider("Green hue", 0, 179, (35, 90))
    yellow_range = st.slider("Yellow hue", 0, 179, (18, 34))
    brown_range = st.slider("Brown hue", 0, 179, (3, 17))
    min_saturation = st.slider("Minimum color saturation", 0, 255, 35)
    weight_influence = st.slider("Weight contribution", 0.0, 0.7, 0.25, 0.05, help="Applied only where retention data is matched.")
    exclude_day1 = st.checkbox("Exclude D1 baseline from statistical analysis", value=True, help="D1 is still used to calculate relative weight = 100%, but is omitted from summaries and hypothesis tests.")
    settings = Settings(*green_range, *yellow_range, *brown_range, min_saturation, weight_influence)
    st.divider()
    st.caption("Prototype scoring: 65% greenness + 35% absence of color degradation. Optional weight retention is then blended at the selected contribution.")
    if st.button("Clear image-analysis cache", use_container_width=True, help="Use after changing calibration or segmentation code."):
        st.cache_data.clear()
        st.success("Cache cleared. Images will be recalculated.")

upload_col, weight_col = st.columns([2, 1])
with upload_col:
    image_files = st.file_uploader("Upload leaf images", type=["jpg", "jpeg", "png", "tif", "tiff", "heic", "heif"], accept_multiple_files=True)
    zip_file = st.file_uploader("Or upload an image ZIP", type=["zip"])
    st.caption("Expected name: `D1_S1_1_C` → day, system, sample, coated/non-coated")
with weight_col:
    weight_file = st.file_uploader("Optional weight data", type=["csv", "tsv", "xlsx", "xls"])
    st.caption("Match by filename. Daily weights are normalized to each leaf's D1 weight = 100%.")

demo_available = (Path(__file__).parent / "demo_data" / "images").exists()
use_demo = st.toggle("Use built-in research demo", value=False, disabled=not demo_available, help="Loads research images and matched D1-relative weights without an upload.")
demo_dataset = "Compact multi-system demo"
if use_demo:
    demo_dataset = st.selectbox(
        "Built-in dataset",
        ["S1 complete 21-day demo", "Compact multi-system demo"],
        help="The S1 demo contains eight leaves per day from D1 through D21 (168 images).",
    )
    demo_folder = "system_s1_21days" if demo_dataset.startswith("S1") else "images"
    image_files = local_demo_images(demo_folder)
    st.caption(f"Loaded {len(image_files)} images from {demo_dataset}.")
elif zip_file:
    try:
        image_files = images_from_zip(zip_file)
        st.caption(f"Loaded {len(image_files)} supported images from ZIP.")
    except Exception as exc:
        st.error(f"Could not read image ZIP: {exc}")
        image_files = []

if not image_files:
    st.info("Upload two or more leaf images to begin. Results and charts will appear here.")
    with st.expander("Weight file format example"):
        st.code("filename,weight\nD1_S1_1_C.jpg,10.0\nD2_S1_1_C.jpg,9.4\nD1_S1_1_N.jpg,10.1\nD2_S1_1_N.jpg,8.7", language="csv")
    st.stop()

rows: list[dict[str, object]] = []
previews: dict[str, tuple[bytes, bytes]] = {}
errors: list[str] = []
progress = st.progress(0, text="Analyzing images…")
for index, uploaded in enumerate(image_files):
    try:
        row, original_preview, overlay_preview = analyze_file(uploaded.getvalue(), uploaded.name, settings, ANALYSIS_VERSION)
        rows.append(row)
        previews[uploaded.name] = (original_preview, overlay_preview)
    except Exception as exc:
        errors.append(f"{uploaded.name}: {exc}")
    progress.progress((index + 1) / len(image_files), text=f"Analyzed {index + 1} of {len(image_files)}")
progress.empty()

if errors:
    st.warning("Some files could not be analyzed:\n\n" + "\n\n".join(f"- {e}" for e in errors))
if not rows:
    st.error("No images could be analyzed.")
    st.stop()

results = pd.DataFrame(rows)
weight_message = None
if use_demo:
    demo_weights = pd.read_csv(Path(__file__).parent / "demo_data" / "weights_long.csv")
    results = attach_weights(results, demo_weights)
    matched = int(results["weight_retention"].notna().sum())
    weight_message = f"{demo_dataset}: relative weight matched to {matched} of {len(results)} images (each leaf's D1 = 100%)."
elif weight_file:
    try:
        results = attach_weights(results, load_weight_file(weight_file))
        matched = int(results["weight_retention"].notna().sum())
        weight_message = f"Weight data matched to {matched} of {len(results)} images."
    except Exception as exc:
        st.error(f"Weight data was not integrated: {exc}")
results["freshness_score"] = final_score(results, settings.weight_influence).round(2)
results["freshness_class"] = results["freshness_score"].map(styled_metric)
results["analysis_included"] = ~(exclude_day1 & (results["day_number"] == 1))
analysis_results = results[results["analysis_included"]].copy()

if weight_message:
    st.success(weight_message)
unparsed = int((~results["parsed_ok"]).sum())
if unparsed:
    st.warning(f"{unparsed} filename(s) did not match `D#_S#_sample_C/N`; they remain available under Unparsed.")

st.subheader("Study overview")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Images analyzed", len(results))
m2.metric("Mean freshness", f"{analysis_results['freshness_score'].mean():.1f} / 100", help="Calculated from the statistical analysis set; D1 is excluded when the sidebar option is selected.")
m3.metric("Coated samples", int((results["treatment"] == "Coated").sum()))
m4.metric("Systems", results.loc[results["system"] != "Unparsed", "system"].nunique())

tab_results, tab_time, tab_study, tab_charts, tab_summary, tab_method = st.tabs(["Image results", "Freshness over time", "Six-treatment study", "Visual analysis", "Summary statistics", "Method & export"])

with tab_results:
    filters = st.columns(3)
    selected_days = filters[0].multiselect("Day", sorted(results["day"].dropna().unique()), default=[])
    selected_systems = filters[1].multiselect("System", sorted(results["system"].unique()), default=[])
    selected_treatments = filters[2].multiselect("Treatment", sorted(results["treatment"].unique()), default=[])
    shown = results.copy()
    if selected_days:
        shown = shown[shown["day"].isin(selected_days)]
    if selected_systems:
        shown = shown[shown["system"].isin(selected_systems)]
    if selected_treatments:
        shown = shown[shown["treatment"].isin(selected_treatments)]

    for _, row in shown.iterrows():
        with st.container(border=True):
            image_col, info_col = st.columns([1, 2])
            original, overlay = previews[row["filename"]]
            image_col.image([original, overlay], caption=["Original", "Segmented leaf"], width=230)
            info_col.markdown(f"### {row['filename']}")
            score_col, meta_col = info_col.columns([1, 2])
            score_col.metric("Freshness", f"{row['freshness_score']:.1f}", row["freshness_class"])
            meta_col.write(f"**Day:** {row['day']}  ·  **System:** {row['system']}  ·  **Sample:** {row['sample']}  ·  **Treatment:** {row['treatment']}")
            metric_cols = info_col.columns(5)
            metric_cols[0].metric("Green", f"{row['green_ratio']:.1%}")
            metric_cols[1].metric("Yellow", f"{row['yellow_ratio']:.1%}")
            metric_cols[2].metric("Brown/damaged", f"{row['brown_damaged_ratio']:.1%}")
            metric_cols[3].metric("Degradation", f"{row['color_degradation_index']:.3f}")
            area_text = f"{row['leaf_area_cm2']:.1f} cm²" if pd.notna(row.get("leaf_area_cm2")) else "Unavailable"
            calibration_status = row.get("calibration_confidence", "Not recalculated")
            metric_cols[4].metric("Leaf area", area_text, calibration_status, help="Estimated from the detected 10.8 × 6.3 cm reference card. If unavailable, clear the image-analysis cache and verify that the full card is visible.")

with tab_time:
    st.markdown("#### Longitudinal leaf freshness")
    st.caption("Images sharing system, sample number, and treatment are treated as repeated observations of the same leaf across storage days.")
    longitudinal = results.dropna(subset=["day_number"]).copy()
    if longitudinal.empty:
        st.info("Parsed day information is required for time-series analysis.")
    else:
        f1, f2, f3 = st.columns(3)
        time_system = f1.selectbox("System", sorted(longitudinal["system"].unique()), key="time_system")
        available_treatments = sorted(longitudinal.loc[longitudinal["system"] == time_system, "treatment"].unique())
        time_treatment = f2.selectbox("Treatment", available_treatments, key="time_treatment")
        candidates = longitudinal[(longitudinal["system"] == time_system) & (longitudinal["treatment"] == time_treatment)]
        sample_options = ["Group mean"] + sorted(candidates["sample"].astype(str).unique(), key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x))
        time_sample = f3.selectbox("Leaf/sample", sample_options, key="time_sample")

        if time_sample != "Group mean":
            series = candidates[candidates["sample"].astype(str) == time_sample].sort_values("day_number")
            series_label = f"{time_system} · sample {time_sample} · {time_treatment}"
        else:
            numeric_cols = ["freshness_score", "image_freshness_score", "leaf_area_cm2", "green_ratio", "yellow_ratio", "brown_damaged_ratio", "color_degradation_index"]
            if "weight_retention" in candidates:
                numeric_cols.append("weight_retention")
            series = candidates.groupby("day_number", as_index=False)[numeric_cols].mean().sort_values("day_number")
            series["day"] = "D" + series["day_number"].astype(int).astype(str)
            series_label = f"{time_system} · {time_treatment} group mean"

        if series.empty:
            st.info("No observations match this selection.")
        else:
            day_min, day_max = int(series["day_number"].min()), int(series["day_number"].max())
            observed_days = sorted(series["day_number"].astype(int).unique())
            expected_days = set(range(day_min, day_max + 1))
            missing_days = sorted(expected_days - set(observed_days))
            k1, k2, k3, k4 = st.columns(4)
            first_score = float(series.iloc[0]["freshness_score"])
            latest_score = float(series.iloc[-1]["freshness_score"])
            k1.metric("Observed period", f"D{day_min}–D{day_max}")
            k2.metric("Latest freshness", f"{latest_score:.1f} / 100", f"{latest_score - first_score:+.1f} from first")
            k3.metric("Observed days", len(observed_days))
            if "weight_retention" in series and series["weight_retention"].notna().any():
                k4.metric("Latest relative weight", f"{series['weight_retention'].dropna().iloc[-1]:.1f}%", help="Relative to this leaf's D1 weight = 100%")
            else:
                k4.metric("Weight observations", "Not available")

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=series["day_number"], y=series["freshness_score"], name="Integrated freshness", mode="lines+markers", line={"color": "#2f7d43", "width": 3}, marker={"size": 8}))
            fig.add_trace(go.Scatter(x=series["day_number"], y=series["image_freshness_score"], name="Image-only freshness", mode="lines+markers", line={"color": "#86ad62", "dash": "dot"}))
            if "weight_retention" in series and series["weight_retention"].notna().any():
                fig.add_trace(go.Scatter(x=series["day_number"], y=series["weight_retention"], name="Relative weight (D1 = 100%)", mode="lines+markers", yaxis="y2", line={"color": "#7b61a8", "width": 2}))
            fig.update_layout(
                title=series_label,
                xaxis={"title": "Storage day", "dtick": 1},
                yaxis={"title": "Freshness score", "range": [0, 100]},
                yaxis2={"title": "Relative weight, D1 = 100%", "overlaying": "y", "side": "right", "range": [0, max(105, float(series.get('weight_retention', pd.Series([100])).max()) * 1.08)]},
                hovermode="x unified",
                legend={"orientation": "h", "y": 1.12},
                margin={"t": 90},
            )
            st.plotly_chart(fig, use_container_width=True)
            if missing_days:
                st.warning("Missing image days within this interval: " + ", ".join(f"D{x}" for x in missing_days))

            indicator_fig = go.Figure()
            indicator_fig.add_trace(go.Scatter(x=series["day_number"], y=100 * series["green_ratio"], name="Green", stackgroup="one", line={"color": "#3b8f4e"}))
            indicator_fig.add_trace(go.Scatter(x=series["day_number"], y=100 * series["yellow_ratio"], name="Yellow", stackgroup="one", line={"color": "#e3b341"}))
            indicator_fig.add_trace(go.Scatter(x=series["day_number"], y=100 * series["brown_damaged_ratio"], name="Brown/damaged", stackgroup="one", line={"color": "#8b5a3c"}))
            indicator_fig.update_layout(title="Color indicators through time", xaxis={"title": "Storage day", "dtick": 1}, yaxis={"title": "Leaf area (%)"}, hovermode="x unified")
            st.plotly_chart(indicator_fig, use_container_width=True)

            if "leaf_area_cm2" in series and series["leaf_area_cm2"].notna().any():
                area_fig = px.line(series, x="day_number", y="leaf_area_cm2", markers=True, title="Estimated projected leaf area through time", labels={"day_number": "Storage day", "leaf_area_cm2": "Leaf area (cm²)"})
                area_fig.update_xaxes(dtick=1)
                st.plotly_chart(area_fig, use_container_width=True)

            time_columns = ["day_number", "freshness_score", "image_freshness_score", "leaf_area_cm2", "green_ratio", "yellow_ratio", "brown_damaged_ratio"]
            if "weight_retention" in series:
                time_columns.append("weight_retention")
            time_table = series[time_columns].rename(columns={"day_number": "storage_day"}).copy()
            for col in ["green_ratio", "yellow_ratio", "brown_damaged_ratio"]:
                time_table[col] = (100 * time_table[col]).round(2)
            st.dataframe(time_table.round(2), use_container_width=True, hide_index=True)

with tab_study:
    st.markdown("#### Six treatments across 21 storage days")
    study = analysis_results[(analysis_results["system"] != "Unparsed") & analysis_results["day_number"].notna()].copy()
    systems = sorted(study["system"].unique(), key=lambda x: int(re.sub(r"\D", "", x) or 0))
    days = sorted(study["day_number"].astype(int).unique())
    expected_systems = ["S1", "S2", "S3", "S5", "S6", "S7"]
    missing_systems = [s for s in expected_systems if s not in systems]
    expected_days = list(range(2, 22)) if exclude_day1 else list(range(1, 22))
    missing_study_days = [d for d in expected_days if d not in days]

    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Treatments represented", f"{len(systems)} / 6")
    q2.metric("Storage days represented", f"{len(days)} / {len(expected_days)}")
    q3.metric("Study observations", len(study))
    q4.metric("Biological samples", study[["system", "sample", "treatment"]].drop_duplicates().shape[0])
    if missing_systems:
        st.warning("Missing treatments in the currently loaded images: " + ", ".join(missing_systems))
    if missing_study_days:
        st.info("Days not represented in the current image set: " + ", ".join(f"D{d}" for d in missing_study_days))

    treatment_daily = (
        study.groupby(["day_number", "system"], as_index=False)["freshness_score"]
        .agg(mean="mean", std="std", n="count")
    )
    treatment_daily["se"] = treatment_daily["std"] / np.sqrt(treatment_daily["n"])
    treatment_daily["ci95"] = 1.96 * treatment_daily["se"]
    fig = px.line(
        treatment_daily,
        x="day_number",
        y="mean",
        color="system",
        markers=True,
        error_y="ci95",
        category_orders={"system": expected_systems},
        title="Freshness trajectories by treatment (mean ± 95% CI)",
        labels={"day_number": "Storage day", "mean": "Mean freshness", "system": "Treatment"},
    )
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(range=[0, 100])
    st.plotly_chart(fig, use_container_width=True)

    chart_left, chart_right = st.columns([1.35, 1])
    heat = treatment_daily.pivot(index="system", columns="day_number", values="mean").reindex(expected_systems)
    heat_fig = px.imshow(heat, aspect="auto", color_continuous_scale="RdYlGn", zmin=0, zmax=100, text_auto=".0f", title="Mean freshness heatmap", labels={"x": "Storage day", "y": "Treatment", "color": "Freshness"})
    chart_left.plotly_chart(heat_fig, use_container_width=True)
    overall_system = study.groupby("system", as_index=False)["freshness_score"].agg(mean="mean", std="std", n="count")
    overall_system["ci95"] = 1.96 * overall_system["std"] / np.sqrt(overall_system["n"])
    bar_fig = px.bar(overall_system, x="system", y="mean", error_y="ci95", color="system", title="Overall treatment means", labels={"mean": "Freshness", "system": "Treatment"}, category_orders={"system": expected_systems})
    bar_fig.update_yaxes(range=[0, 100])
    chart_right.plotly_chart(bar_fig, use_container_width=True)

    st.markdown("#### Statistical results")
    st.caption("Exploratory tests use image observations as independent units. For publication, consider a repeated-measures or mixed-effects model keyed by leaf/sample.")
    system_groups = [group["freshness_score"].dropna().to_numpy() for _, group in study.groupby("system") if len(group) >= 2]
    if len(system_groups) >= 2:
        f_stat, p_anova = stats.f_oneway(*system_groups)
        h_stat, p_kw = stats.kruskal(*system_groups)
        s1, s2, s3 = st.columns(3)
        s1.metric("One-way ANOVA", f"F = {f_stat:.2f}", f"p = {p_anova:.3g}")
        s2.metric("Kruskal–Wallis", f"H = {h_stat:.2f}", f"p = {p_kw:.3g}")
        s3.metric("Interpretation", "Treatment differences" if p_anova < 0.05 else "No overall difference")

    pairwise_rows = []
    for i, first in enumerate(systems):
        for second in systems[i + 1:]:
            a = study.loc[study["system"] == first, "freshness_score"]
            b = study.loc[study["system"] == second, "freshness_score"]
            if len(a) >= 2 and len(b) >= 2:
                test = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
                pairwise_rows.append({"treatment_1": first, "treatment_2": second, "mean_difference": a.mean() - b.mean(), "hedges_g": hedges_g(a, b), "p_value": test.pvalue})
    pairwise = pd.DataFrame(pairwise_rows)
    if not pairwise.empty:
        pairwise["p_holm"] = holm_adjust(pairwise["p_value"].tolist())
        pairwise["significant_0.05"] = pairwise["p_holm"] < 0.05

    day_rows = []
    for day, day_frame in study.groupby("day_number"):
        groups = [g["freshness_score"].dropna().to_numpy() for _, g in day_frame.groupby("system") if len(g) >= 2]
        if len(groups) >= 2:
            test = stats.f_oneway(*groups)
            day_rows.append({"storage_day": int(day), "treatments": len(groups), "sample_size": sum(map(len, groups)), "F_statistic": test.statistic, "p_value": test.pvalue})
    day_tests = pd.DataFrame(day_rows)
    if not day_tests.empty:
        day_tests["p_holm"] = holm_adjust(day_tests["p_value"].tolist())
        day_tests["significant_0.05"] = day_tests["p_holm"] < 0.05

    coating_rows = []
    for system, system_frame in study.groupby("system"):
        coated = system_frame.loc[system_frame["treatment"] == "Coated", "freshness_score"]
        noncoated = system_frame.loc[system_frame["treatment"] == "Non-coated", "freshness_score"]
        if len(coated) >= 2 and len(noncoated) >= 2:
            test = stats.ttest_ind(coated, noncoated, equal_var=False, nan_policy="omit")
            coating_rows.append({"system": system, "coated_mean": coated.mean(), "noncoated_mean": noncoated.mean(), "mean_difference": coated.mean() - noncoated.mean(), "hedges_g": hedges_g(coated, noncoated), "p_value": test.pvalue})
    coating_tests = pd.DataFrame(coating_rows)
    if not coating_tests.empty:
        coating_tests["p_holm"] = holm_adjust(coating_tests["p_value"].tolist())
        coating_tests["significant_0.05"] = coating_tests["p_holm"] < 0.05

    stat_tab1, stat_tab2, stat_tab3, stat_tab4 = st.tabs(["Treatment summary", "Pairwise treatments", "Tests by day", "Coating within treatment"])
    with stat_tab1:
        st.dataframe(overall_system.round(3), use_container_width=True, hide_index=True)
    with stat_tab2:
        st.dataframe(pairwise.round(4), use_container_width=True, hide_index=True) if not pairwise.empty else st.info("More treatment observations are needed.")
    with stat_tab3:
        st.dataframe(day_tests.round(4), use_container_width=True, hide_index=True) if not day_tests.empty else st.info("At least two treatments with replicates are needed per day.")
    with stat_tab4:
        st.dataframe(coating_tests.round(4), use_container_width=True, hide_index=True) if not coating_tests.empty else st.info("Both coating groups need replicates within each treatment.")

    study_export = io.BytesIO()
    with pd.ExcelWriter(study_export, engine="openpyxl") as writer:
        treatment_daily.to_excel(writer, sheet_name="Daily Summary", index=False)
        overall_system.to_excel(writer, sheet_name="Treatment Summary", index=False)
        pairwise.to_excel(writer, sheet_name="Pairwise Tests", index=False)
        day_tests.to_excel(writer, sheet_name="Day Tests", index=False)
        coating_tests.to_excel(writer, sheet_name="Coating Tests", index=False)
    st.download_button("Download six-treatment statistical report (Excel)", study_export.getvalue(), "six_treatment_freshness_statistics.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)

with tab_charts:
    c1, c2 = st.columns(2)
    fig = px.histogram(analysis_results, x="freshness_score", color="treatment", nbins=15, barmode="overlay", marginal="box", title="Freshness score distribution", color_discrete_map={"Coated": "#3a7d44", "Non-coated": "#c58a36"})
    c1.plotly_chart(fig, use_container_width=True)
    fig = px.box(analysis_results, x="treatment", y="freshness_score", color="treatment", points="all", title="Coated vs. non-coated", color_discrete_map={"Coated": "#3a7d44", "Non-coated": "#c58a36"})
    c2.plotly_chart(fig, use_container_width=True)
    valid_days = analysis_results.dropna(subset=["day_number"])
    fig = px.line(valid_days.groupby(["day_number", "treatment"], as_index=False)["freshness_score"].mean(), x="day_number", y="freshness_score", color="treatment", markers=True, title="Mean freshness across storage days", labels={"day_number": "Storage day", "freshness_score": "Mean freshness"})
    st.plotly_chart(fig, use_container_width=True)
    system_means = analysis_results[analysis_results["system"] != "Unparsed"].groupby(["system", "treatment"], as_index=False)["freshness_score"].mean()
    fig = px.bar(system_means, x="system", y="freshness_score", color="treatment", barmode="group", title="System-level mean freshness", labels={"freshness_score": "Mean freshness"}, color_discrete_map={"Coated": "#3a7d44", "Non-coated": "#c58a36"})
    st.plotly_chart(fig, use_container_width=True)

with tab_summary:
    st.markdown("#### Group summaries")
    group_choice = st.selectbox("Group by", ["Day + system + treatment", "Day + treatment", "System + treatment", "Treatment"])
    group_map = {
        "Day + system + treatment": ["day", "system", "treatment"],
        "Day + treatment": ["day", "treatment"],
        "System + treatment": ["system", "treatment"],
        "Treatment": ["treatment"],
    }
    st.dataframe(summary_table(analysis_results, group_map[group_choice]), use_container_width=True, hide_index=True)
    st.markdown("#### Coated minus non-coated comparison")
    comparison = analysis_results[analysis_results["treatment"].isin(["Coated", "Non-coated"])].pivot_table(index=["day", "system"], columns="treatment", values="freshness_score", aggfunc=["mean", "count"])
    if not comparison.empty:
        comparison.columns = [f"{a}_{b}" for a, b in comparison.columns]
        comparison = comparison.reset_index()
        for col in ["mean_Coated", "mean_Non-coated"]:
            if col not in comparison:
                comparison[col] = np.nan
        comparison["coated_minus_noncoated"] = comparison["mean_Coated"] - comparison["mean_Non-coated"]
        st.dataframe(comparison.round(2), use_container_width=True, hide_index=True)
        st.caption("Positive differences favor coated leaves. Descriptive comparison only; no inferential test is applied.")
    else:
        st.info("Both treatment groups are needed for a comparison.")

with tab_method:
    st.markdown("""
    #### How the prototype works
    1. The filename is parsed into storage day, system, sample, and coating treatment.
    2. The 24-patch Macbeth/ColorChecker grid is detected automatically and its four corners define a planar homography for perspective rectification.
    3. All 24 measured patches fit a 3 × 3 color-correction matrix in sRGB using a CIEDE2000 loss. Neutral-patch white balance is retained only as a fallback when the full grid cannot be fitted.
    4. The rectified 10.8 × 6.3 cm card provides the physical scale: `pixels per cm² = card pixels ÷ 68.04`. Leaf area is then reported in cm².
    5. Saturation, morphology, connected components, and explicit removal of the card region isolate leaf tissue.
    6. HSV hue ranges estimate green, yellow, and brown/damaged proportions within the calibrated leaf mask.
    7. Color degradation = `0.55 × yellow ratio + brown/damaged ratio` (clipped to 0–1).
    8. Image freshness = `100 × [0.65 × green ratio + 0.35 × (1 − degradation)]`.
    9. Relative weight = `100 × weight on day n ÷ weight on D1` for the same system, sample, and treatment. Thus D1 is exactly 100%.
    10. When matched relative weight exists, the selected sidebar contribution blends it with image freshness.

    Scores are screening indicators, not a validated biological assay. Calibrate segmentation, hue thresholds, and scoring weights against expert ratings for each crop, camera, and lighting setup.
    """)
    export_columns = [c for c in results.columns if c != "parsed_ok"]
    csv = results[export_columns].to_csv(index=False).encode("utf-8")
    st.download_button("Download processed results (CSV)", csv, "leaf_freshness_results.csv", "text/csv", use_container_width=True)
    st.dataframe(results[export_columns], use_container_width=True, hide_index=True)
