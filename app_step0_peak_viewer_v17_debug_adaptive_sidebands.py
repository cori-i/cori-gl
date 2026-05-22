#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
app_step0_peak_viewer.py

Visualizador interactivo para el PASO 0 de auditoría espectral GOLEM.

Objetivo:
- Revisar shot/espectrómetro/frame de forma interactiva.
- Usar calibración propia para el eje de longitud de onda.
- Detectar peaks automáticamente en el frame actual.
- Comparar esos peaks con spectral_lines_timeseries.csv.
- Distinguir:
    gris    = peak detectado automáticamente, no usado por el pipeline final
    verde   = peak usado como línea pura
    naranja = peak usado como blend / blend_mixto / blend_band / ambiguo
    rojo    = línea del timeseries final que no tuvo peak automático cercano
- Ver zoom peak a peak con ajuste gaussiano.
- Exportar CSV/PNG de auditoría.

Carpeta esperada:
golem_step0_viewer/
├── app_step0_peak_viewer.py
├── custom_calibration_from_uploaded_coeffs.csv
├── data/
│   └── shot_<SHOT>/
│       └── spectrometers/
│           ├── Halpha_0.h5
│           ├── VIS_0.h5
│           ├── UV_0.h5
│           ├── IR_0.h5
│           └── IRVISUV_0.h5
└── outputs/
    └── lines_family_bands_v5/
        └── lines_shot_<SHOT>/
            └── spectral_lines_timeseries.csv

Ejecución:
streamlit run app_step0_peak_viewer.py
"""

from __future__ import annotations

import io
import json
import math
import re
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
try:
    from scipy.signal import savgol_filter
except Exception:
    savgol_filter = None
import streamlit as st

try:
    from scipy.signal import find_peaks, savgol_filter
    from scipy.optimize import curve_fit
except Exception:
    find_peaks = None
    savgol_filter = None
    curve_fit = None


# -----------------------------
# Constantes
# -----------------------------

SPECTROMETERS: Dict[str, str] = {
    "Halpha": "Halpha_0.h5",
    "VIS": "VIS_0.h5",
    "UV": "UV_0.h5",
    "IR": "IR_0.h5",
    "IRVISUV": "IRVISUV_0.h5",
}

LAMBDA_PRIORITY = [
    "lambda_obs_nm",
    "lambda_center_nm",
    "lambda_peak_nm",
    "peak_lambda_nm",
    "measured_lambda_nm",
    "lambda_plot_nm",
    "lambda_nm",
    "lambda_ref_nm",
    "nist_wavelength_nm",
    "recommended_lambda_nm",
    "wavelength_nm",
]

AREA_PRIORITY = ["area", "peak_area", "integrated_area", "total_area"]
QUALITY_COLS = ["quality_flag", "quality", "flag"]
BLEND_HINT_COLS = ["use_mode", "family", "classification", "line_type", "match_type"]

STATUS_COLOR = {
    "detected_only": "#8c8c8c",
    "nist_candidate": "#1f77b4",
    "used_pure": "#2ca02c",
    "used_blend": "#ff7f0e",
    "final_without_auto_peak": "#d62728",
}

STATUS_LABEL = {
    "detected_only": "detectado sin match NIST",
    "nist_candidate": "match NIST nuevo",
    "used_pure": "usado puro pipeline anterior",
    "used_blend": "blend / banda pipeline anterior",
    "final_without_auto_peak": "final anterior sin match auto",
}


# -----------------------------
# Utilidades de archivos
# -----------------------------

def get_root() -> Path:
    return Path.cwd()


def safe_path_text(path: Path) -> str:
    try:
        return str(path.resolve())
    except Exception:
        return str(path)


def file_mtime_token(path: Path) -> float:
    """Token para invalidar caché cuando el archivo cambia."""
    try:
        return float(path.stat().st_mtime)
    except Exception:
        return 0.0


def make_json_safe(obj):
    """Convierte objetos numpy/pandas a tipos JSON serializables."""
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, float):
        return None if not np.isfinite(obj) else obj
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if obj is pd.NA:
        return None
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return obj


def ensure_dir(path: Path) -> None:
    """Crea una carpeta si no existe."""
    path.mkdir(parents=True, exist_ok=True)


def list_shots(data_dir: Path) -> List[int]:
    if not data_dir.exists():
        return []
    shots = []
    for p in data_dir.glob("shot_*"):
        if p.is_dir():
            m = re.search(r"shot_(\d+)$", p.name)
            if m:
                shots.append(int(m.group(1)))
    return sorted(shots)


def find_h5_path(root: Path, data_dir: Path, shot: int, spectrometer: str) -> Optional[Path]:
    fname = SPECTROMETERS.get(spectrometer)
    if fname is None:
        return None
    candidates = [
        data_dir / f"shot_{shot}" / "spectrometers" / fname,
        data_dir / f"shot_{shot}" / fname,
        root / f"shot_{shot}" / "spectrometers" / fname,
        root / f"shot_{shot}" / fname,
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def find_timeseries_path(root: Path, outputs_dir: Path, shot: int) -> Optional[Path]:
    candidates = [
        outputs_dir / "lines_family_bands_v5" / f"lines_shot_{shot}" / "spectral_lines_timeseries.csv",
        outputs_dir / f"lines_shot_{shot}" / "spectral_lines_timeseries.csv",
        root / "outputs" / "lines_family_bands_v5" / f"lines_shot_{shot}" / "spectral_lines_timeseries.csv",
        root / "outputs" / f"lines_shot_{shot}" / "spectral_lines_timeseries.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def first_existing_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lower_to_real = {str(c).strip().lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower_to_real:
            return lower_to_real[c.lower()]
    return None


# -----------------------------
# Carga y calibración
# -----------------------------

@st.cache_data(show_spinner=False)
def read_h5_cached(path_str: str) -> Tuple[np.ndarray, np.ndarray]:
    with h5py.File(path_str, "r") as h5:
        keys = list(h5.keys())
        if "Wavelengths" not in h5 or "Spectra" not in h5:
            raise ValueError(f"El H5 debe contener Wavelengths y Spectra. Keys encontradas: {keys}")
        wl = np.asarray(h5["Wavelengths"][:], dtype=float)
        spectra = np.asarray(h5["Spectra"][:], dtype=float)
    return wl, spectra


@st.cache_data(show_spinner=False)
def read_calibration_cached(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


def apply_custom_calibration(wl_h5: np.ndarray, spectrometer: str, cal: Optional[pd.DataFrame]) -> Tuple[np.ndarray, str]:
    if cal is None or cal.empty:
        return wl_h5, "h5_wavelengths"

    if "spectrometer" not in cal.columns:
        return wl_h5, "custom_invalid_missing_spectrometer_fallback_h5"

    sub = cal[cal["spectrometer"].astype(str).eq(str(spectrometer))].copy()
    if sub.empty:
        return wl_h5, "custom_missing_for_spec_fallback_h5"

    row = sub.iloc[0]
    px = np.arange(len(wl_h5), dtype=float)
    lam = np.zeros_like(px)
    found = False

    for power in range(12):
        col = f"c{power}"
        if col in sub.columns and pd.notna(row.get(col, np.nan)):
            lam += float(row[col]) * px ** power
            found = True

    if not found:
        return wl_h5, "custom_no_coefficients_fallback_h5"

    return lam, "custom_polynomial"


@st.cache_data(show_spinner=False)
def read_timeseries_cached(path_str: str, mtime_token: float = 0.0) -> pd.DataFrame:
    # engine python es más robusto ante líneas raras.
    # mtime_token invalida caché si se sobrescribe el CSV con el mismo path.
    return pd.read_csv(path_str, engine="python", on_bad_lines="skip")


@st.cache_data(show_spinner=False)
def read_generic_csv_cached(path_str: str, mtime_token: float = 0.0) -> pd.DataFrame:
    # mtime_token invalida caché si se sobrescribe el CSV con el mismo path.
    return pd.read_csv(path_str, engine="python", on_bad_lines="skip")


@st.cache_data(show_spinner=False)
def read_nist_cached(path_str: str) -> pd.DataFrame:
    # Muchos CSV NIST vienen con ;. Si queda una sola columna, reintenta con coma.
    try:
        d = pd.read_csv(path_str, sep=";", engine="python", on_bad_lines="skip")
        if len(d.columns) == 1:
            d = pd.read_csv(path_str, engine="python", on_bad_lines="skip")
    except Exception:
        d = pd.read_csv(path_str, engine="python", on_bad_lines="skip")
    return d


def prepare_nist_lines(nist_raw: pd.DataFrame) -> pd.DataFrame:
    if nist_raw is None or nist_raw.empty:
        return pd.DataFrame()

    d = nist_raw.copy()
    colmap = {}

    for c in d.columns:
        cl = str(c).strip().lower()
        if cl in {
            "wavelength", "wavelength_nm", "lambda", "lambda_nm",
            "obs. wavelength", "ritz wavelength",
            "obs_wl_air(nm)", "obs_wl_air_nm",
            "obs. wavelength (nm)", "ritz wavelength (nm)",
            "vacuum wavelength", "air wavelength"
        }:
            colmap[c] = "nist_lambda_nm"
        elif cl in {"ion", "species", "element", "spectrum"}:
            colmap[c] = "nist_ion"
        elif cl in {"rel.", "rel", "relative_intensity", "intensity", "rel_intensity"}:
            colmap[c] = "nist_rel_intensity"
        elif cl in {"acc.", "acc", "accuracy", "accuracy_code"}:
            colmap[c] = "nist_accuracy"

    d = d.rename(columns=colmap)

    if "nist_lambda_nm" not in d.columns:
        # intento más laxo
        for c in d.columns:
            cl = str(c).lower()
            if "lambda" in cl or "wavelength" in cl or "wl" in cl:
                d["nist_lambda_nm"] = d[c]
                break

    if "nist_ion" not in d.columns:
        for c in d.columns:
            cl = str(c).lower()
            if "ion" in cl or "species" in cl or "element" in cl:
                d["nist_ion"] = d[c]
                break

    if "nist_lambda_nm" not in d.columns or "nist_ion" not in d.columns:
        return pd.DataFrame()

    d["nist_lambda_nm"] = pd.to_numeric(d["nist_lambda_nm"], errors="coerce")
    d = d.dropna(subset=["nist_lambda_nm"]).copy()
    d["nist_ion"] = d["nist_ion"].astype(str).str.strip()
    d["nist_species"] = d["nist_ion"].map(normalize_species)

    if "nist_rel_intensity" in d.columns:
        d["nist_rel_intensity"] = pd.to_numeric(d["nist_rel_intensity"], errors="coerce")
    else:
        d["nist_rel_intensity"] = np.nan

    if "nist_accuracy" not in d.columns:
        d["nist_accuracy"] = ""

    return d.reset_index(drop=True)


def filter_nist_species(nist: pd.DataFrame, species_list: List[str]) -> pd.DataFrame:
    if nist is None or nist.empty:
        return pd.DataFrame()
    if not species_list:
        return nist.copy()
    species_set = {str(s).strip() for s in species_list if str(s).strip()}
    if not species_set:
        return nist.copy()
    return nist[nist["nist_species"].isin(species_set)].copy()


def match_peaks_to_nist(peaks: pd.DataFrame, nist: pd.DataFrame, nist_tol_nm: float, top_n: int) -> pd.DataFrame:
    peaks = peaks.copy()
    if peaks.empty:
        return peaks

    peaks["matched_nist"] = False
    peaks["nist_best_ion"] = ""
    peaks["nist_best_species"] = ""
    peaks["nist_best_lambda_nm"] = np.nan
    peaks["nist_best_delta_nm"] = np.nan
    peaks["nist_candidates"] = ""

    if nist is None or nist.empty:
        return peaks

    nlam = nist["nist_lambda_nm"].astype(float).to_numpy()
    for i, p in peaks.iterrows():
        if str(p.get("auto_quality", "")) in ["likely_noise", "rejected"]:
            continue
        lam = float(p["lambda_peak_nm"])
        delta = np.abs(nlam - lam)
        idx = np.where(delta <= float(nist_tol_nm))[0]
        if len(idx) == 0:
            continue

        cand = nist.iloc[idx].copy()
        cand["delta_nm"] = np.abs(cand["nist_lambda_nm"].astype(float) - lam)
        # prioriza cercanía; si hay intensidad relativa, ayuda como desempate
        if "nist_rel_intensity" in cand.columns:
            cand["_rel_sort"] = pd.to_numeric(cand["nist_rel_intensity"], errors="coerce").fillna(-1)
            cand = cand.sort_values(["delta_nm", "_rel_sort"], ascending=[True, False])
        else:
            cand = cand.sort_values("delta_nm")

        best = cand.iloc[0]
        peaks.at[i, "matched_nist"] = True
        peaks.at[i, "nist_best_ion"] = str(best.get("nist_ion", ""))
        peaks.at[i, "nist_best_species"] = str(best.get("nist_species", ""))
        peaks.at[i, "nist_best_lambda_nm"] = float(best["nist_lambda_nm"])
        peaks.at[i, "nist_best_delta_nm"] = float(best["delta_nm"])

        labels = []
        for _, r in cand.head(int(top_n)).iterrows():
            labels.append(f"{r.get('nist_ion','?')} {float(r['nist_lambda_nm']):.3f} Δ={float(r['delta_nm']):.3f}")
        peaks.at[i, "nist_candidates"] = " | ".join(labels)

    # En modo desde cero, si hay match NIST y no fue usado por el pipeline anterior, se colorea azul.
    mask = peaks["matched_nist"].astype(bool) & peaks["status"].astype(str).eq("detected_only")
    peaks.loc[mask, "status"] = "nist_candidate"
    peaks.loc[mask, "label"] = peaks.loc[mask, "nist_best_ion"].astype(str) + " " + peaks.loc[mask, "nist_best_lambda_nm"].round(3).astype(str)

    return peaks


def normalize_species(text: object) -> str:
    s = str(text).strip()
    sl = s.lower()
    if "blend" in sl or "mixto" in sl or "mixed" in sl:
        return "Blend"
    for sp in ["He", "Fe", "Mo", "H", "O", "N", "C"]:
        if s == sp or s.startswith(sp + " ") or s.startswith(sp + "_") or s.startswith(sp + "I"):
            return sp
    out = ""
    for ch in s:
        if ch.isalpha():
            out += ch
        else:
            break
    return out if out else "Unknown"


def is_blend_row(row: pd.Series) -> bool:
    texts = []
    for col in BLEND_HINT_COLS + ["species", "ion", "line_id"]:
        if col in row.index:
            texts.append(str(row[col]).lower())
    joined = " | ".join(texts)
    return bool(re.search(r"blend|mixto|mixed|ambig|uncertain_blend|blend_band", joined))


def classify_final_row(row: pd.Series) -> str:
    if is_blend_row(row):
        for c in ["family", "use_mode", "classification", "line_type", "match_type"]:
            if c in row.index and pd.notna(row[c]):
                val = str(row[c]).strip()
                if val and re.search(r"blend|mixto|mixed|band|ambig", val, re.I):
                    return val
        return "blend"
    return "used_pure"


def build_final_label(row: pd.Series) -> str:
    status = str(row.get("final_status", ""))
    lam = row.get("lambda_final_nm", np.nan)

    if status != "used_pure":
        return f"{status} {lam:.2f}" if pd.notna(lam) else status

    sp = str(row.get("species", "Unknown"))
    ion = str(row.get("ion", sp)) if "ion" in row.index else sp
    return f"{ion} {lam:.2f}" if pd.notna(lam) else ion


def prepare_final_timeseries(
    df: pd.DataFrame,
    shot: int,
    spectrometer: str,
    allowed_quality: List[str],
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    d = df.copy()

    if "shot" in d.columns:
        d = d[pd.to_numeric(d["shot"], errors="coerce").fillna(shot).astype(int).eq(shot)]

    if "spectrometer" in d.columns:
        d = d[d["spectrometer"].astype(str).eq(str(spectrometer))]

    lam_col = first_existing_column(d, LAMBDA_PRIORITY)
    if lam_col is None:
        return pd.DataFrame()

    d["lambda_final_nm"] = pd.to_numeric(d[lam_col], errors="coerce")
    d = d.dropna(subset=["lambda_final_nm"]).copy()

    q_col = first_existing_column(d, QUALITY_COLS)
    if q_col is not None and allowed_quality:
        allowed = {q.lower() for q in allowed_quality}
        d = d[d[q_col].astype(str).str.lower().isin(allowed)].copy()

    area_col = first_existing_column(d, AREA_PRIORITY)
    if area_col is not None:
        d["area_final"] = pd.to_numeric(d[area_col], errors="coerce")
    else:
        d["area_final"] = np.nan

    if "species" not in d.columns:
        if "ion" in d.columns:
            d["species"] = d["ion"].map(normalize_species)
        elif "line_id" in d.columns:
            d["species"] = d["line_id"].map(normalize_species)
        else:
            d["species"] = "Unknown"
    else:
        d["species"] = d["species"].astype(str).map(normalize_species)

    d["final_status"] = d.apply(classify_final_row, axis=1)
    d["final_label"] = d.apply(build_final_label, axis=1)

    return d.reset_index(drop=True)


# -----------------------------
# Detección automática de peaks
# -----------------------------

def robust_sigma(y: np.ndarray) -> float:
    finite = y[np.isfinite(y)]
    if len(finite) < 10:
        s = np.nanstd(finite) if len(finite) else 1.0
        return float(s if s > 0 else 1.0)

    med = np.nanmedian(finite)
    mad = np.nanmedian(np.abs(finite - med))
    if mad > 0:
        return float(1.4826 * mad)

    s = np.nanstd(finite)
    return float(s if s > 0 else 1.0)


def smooth_for_detection(y: np.ndarray, window: int, poly: int) -> np.ndarray:
    if savgol_filter is None or window <= 3:
        return y

    window = int(window)
    if window % 2 == 0:
        window += 1

    if window >= len(y):
        window = len(y) - 1 if len(y) % 2 == 0 else len(y)

    if window <= poly + 2:
        return y

    try:
        return savgol_filter(y, window_length=window, polyorder=int(poly), mode="interp")
    except Exception:
        return y


def simple_find_peaks_fallback(y: np.ndarray, min_distance_px: int, prominence: float) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    idx = []
    prominences = []
    n = len(y)

    last_kept = -10**9
    for i in range(1, n - 1):
        if i - last_kept < min_distance_px:
            continue
        if y[i] > y[i - 1] and y[i] >= y[i + 1]:
            left = max(0, i - min_distance_px)
            right = min(n, i + min_distance_px + 1)
            local_base = min(np.nanmedian(y[left:i+1]), np.nanmedian(y[i:right]))
            prom = y[i] - local_base
            if prom >= prominence:
                idx.append(i)
                prominences.append(prom)
                last_kept = i

    return np.asarray(idx, dtype=int), {"prominences": np.asarray(prominences, dtype=float)}



def estimate_local_peak_metrics(
    wl: np.ndarray,
    y: np.ndarray,
    y_smooth: np.ndarray,
    idx: int,
    local_window_px: int,
    min_distance_px: int,
    spike_width_px: int,
    spike_density_window_px: int,
) -> Dict[str, object]:
    """Métricas locales para decidir si un máximo parece peak real o spike/ruido."""
    n = len(y)
    idx = int(idx)
    half = max(int(local_window_px) // 2, max(10, min_distance_px * 3))
    a = max(0, idx - half)
    b = min(n, idx + half + 1)

    xctx = wl[a:b]
    yctx = y[a:b]
    ysctx = y_smooth[a:b]

    finite = np.isfinite(xctx) & np.isfinite(yctx) & np.isfinite(ysctx)
    xctx = xctx[finite]
    yctx = yctx[finite]
    ysctx = ysctx[finite]

    if len(yctx) < 7:
        return {
            "metric_ok": False,
            "metric_reason": "too_few_context_points",
        }

    local_pos = nearest_index(xctx, wl[idx])
    # Excluir el núcleo del peak para estimar baseline/ruido local.
    core = max(2, int(min_distance_px))
    mask_side = np.ones(len(yctx), dtype=bool)
    mask_side[max(0, local_pos - core):min(len(yctx), local_pos + core + 1)] = False
    side = yctx[mask_side]
    if len(side) < 5:
        side = yctx

    baseline = float(np.nanpercentile(side, 25))
    noise = robust_sigma(side - np.nanmedian(side))
    noise = max(float(noise), 1e-12)

    height = float(y[idx] - baseline)

    # Prominencia local aproximada: altura sobre el peor de los valles izquierdo/derecho.
    left = yctx[:local_pos + 1]
    right = yctx[local_pos:]
    left_min = float(np.nanmin(left)) if len(left) else baseline
    right_min = float(np.nanmin(right)) if len(right) else baseline
    local_base_prom = max(left_min, right_min)
    local_prominence = float(y[idx] - local_base_prom)

    snr_height = height / noise
    snr_prominence = local_prominence / noise

    # Anchura a media altura usando señal suavizada para evitar que el ruido corte la ROI.
    half_level = baseline + 0.5 * max(height, 0.0)
    li = local_pos
    ri = local_pos
    while li > 0 and ysctx[li] > half_level:
        li -= 1
    while ri < len(ysctx) - 1 and ysctx[ri] > half_level:
        ri += 1
    width_px = int(max(1, ri - li))
    width_nm = float(abs(xctx[ri] - xctx[li])) if ri > li else np.nan

    # Densidad de spikes/máximos en la vecindad.
    sd_half = max(int(spike_density_window_px) // 2, half // 2)
    aa = max(0, idx - sd_half)
    bb = min(n, idx + sd_half + 1)
    ysd = y_smooth[aa:bb]
    rawsd = y[aa:bb]
    local_noise_sd = robust_sigma(rawsd - np.nanmedian(rawsd))
    local_noise_sd = max(float(local_noise_sd), 1e-12)

    if find_peaks is not None and len(ysd) >= 5:
        small_peaks, _ = find_peaks(ysd, prominence=1.5 * local_noise_sd, distance=max(1, min_distance_px // 2))
        spike_density = float(len(small_peaks) / max(1, len(ysd)))
    else:
        # fallback: cambios de signo de derivada
        dy = np.diff(ysd)
        sign_changes = np.sum(np.diff(np.sign(dy)) != 0) if len(dy) > 2 else 0
        spike_density = float(sign_changes / max(1, len(ysd)))

    # Rugosidad local: cambios de signo normalizados, útil para zonas como UV muy ruidosas.
    dy = np.diff(yctx)
    sign_changes = int(np.sum(np.diff(np.sign(dy)) != 0)) if len(dy) > 2 else 0
    sign_change_density = float(sign_changes / max(1, len(yctx)))

    # Ruido de contexto respecto a la señal del peak.
    context_iqr = float(np.nanpercentile(yctx, 75) - np.nanpercentile(yctx, 25))
    noise_zone_score = 0.0
    noise_zone_score += min(2.0, spike_density * 18.0)
    noise_zone_score += min(2.0, sign_change_density * 4.0)
    if height > 0:
        noise_zone_score += min(2.0, context_iqr / max(height, 1e-12))

    spike_like = bool(width_px <= int(spike_width_px) and snr_height < 12)
    if spike_density > 0.11 and width_px <= int(spike_width_px) + 1:
        spike_like = True
    if sign_change_density > 0.55 and snr_height < 8:
        spike_like = True

    return {
        "metric_ok": True,
        "baseline_local": baseline,
        "noise_sigma_local": noise,
        "height_above_baseline": height,
        "prominence_local": local_prominence,
        "snr_height": float(snr_height),
        "snr_prominence": float(snr_prominence),
        "width_px": int(width_px),
        "width_nm": width_nm,
        "spike_density": float(spike_density),
        "sign_change_density": float(sign_change_density),
        "context_iqr": context_iqr,
        "noise_zone_score": float(noise_zone_score),
        "spike_like": bool(spike_like),
    }


def classify_peak_from_metrics(
    m: Dict[str, object],
    adaptive_min_snr_clean: float,
    adaptive_min_snr_noisy: float,
    max_noise_zone_score: float,
    min_width_px: int,
    max_width_px: int,
) -> Tuple[str, float, str]:
    """Clasifica el peak antes de persistencia temporal."""
    if not m.get("metric_ok", False):
        return "rejected", -999.0, str(m.get("metric_reason", "bad_metrics"))

    snr_h = float(m.get("snr_height", 0.0))
    snr_p = float(m.get("snr_prominence", 0.0))
    width_px = int(m.get("width_px", 0))
    noise_score = float(m.get("noise_zone_score", 999.0))
    spike_like = bool(m.get("spike_like", False))
    height = float(m.get("height_above_baseline", 0.0))

    if height <= 0:
        return "rejected", -50.0, "non_positive_height"

    width_ok = (width_px >= int(min_width_px)) and (width_px <= int(max_width_px))
    clean_zone = noise_score <= float(max_noise_zone_score)
    required_snr = float(adaptive_min_snr_clean) if clean_zone else float(adaptive_min_snr_noisy)

    # Score continuo para ordenar.
    score = 0.0
    score += min(4.0, snr_p / max(required_snr, 1e-12) * 2.0)
    score += min(2.0, snr_h / max(required_snr, 1e-12))
    score += 1.0 if width_ok else -1.5
    score += 1.0 if clean_zone else -1.0
    score += -2.0 if spike_like else 0.5

    if spike_like and snr_p < 2.5 * required_snr:
        return "likely_noise", score, "spike_like_in_noisy_context"

    if snr_p >= required_snr and width_ok and not spike_like:
        if clean_zone:
            return "accepted", score, "clear_peak_clean_context"
        return "uncertain", score, "peak_in_noisy_context"

    if snr_p >= 0.65 * required_snr and width_ok and not spike_like:
        return "weak_candidate", score, "below_adaptive_threshold_but_shape_ok"

    return "likely_noise", score, "below_adaptive_threshold"


def detect_frame_peaks_adaptive(
    wl: np.ndarray,
    y: np.ndarray,
    wl_min: Optional[float],
    wl_max: Optional[float],
    smooth_window: int,
    smooth_poly: int,
    min_distance_px: int,
    max_peaks: int,
    local_window_px: int = 81,
    spike_width_px: int = 2,
    spike_density_window_px: int = 101,
    adaptive_min_snr_clean: float = 3.5,
    adaptive_min_snr_noisy: float = 7.0,
    max_noise_zone_score: float = 2.8,
    min_width_px: int = 2,
    max_width_px: int = 80,
    show_noise_candidates: bool = False,
) -> pd.DataFrame:
    """Detector adaptativo: no decide por 'cantidad de peaks', sino por contexto local, ruido, ancho y spikes."""
    mask = np.isfinite(wl) & np.isfinite(y)
    if wl_min is not None:
        mask &= wl >= wl_min
    if wl_max is not None:
        mask &= wl <= wl_max

    valid_idx = np.where(mask)[0]
    if len(valid_idx) < 5:
        return pd.DataFrame()

    y_smooth = smooth_for_detection(y, smooth_window, smooth_poly)
    local = y_smooth[valid_idx]
    sigma_global = robust_sigma(local)
    sigma_global = max(float(sigma_global), 1e-12)

    # Paso 1: candidatos muy inclusivos, pero no aceptados todavía.
    # No usamos "si hay pocos baja umbral"; usamos un umbral base laxo para candidatos y luego clasificación.
    base_prom = max(1.0 * sigma_global, 1e-12)
    if find_peaks is not None:
        peaks_local, props = find_peaks(
            local,
            prominence=base_prom,
            distance=max(1, int(min_distance_px)),
        )
        prominences_global = props.get("prominences", np.full(len(peaks_local), np.nan))
    else:
        peaks_local, props = simple_find_peaks_fallback(local, max(1, int(min_distance_px)), base_prom)
        prominences_global = props.get("prominences", np.full(len(peaks_local), np.nan))

    peaks_global = valid_idx[peaks_local]
    if len(peaks_global) == 0:
        return pd.DataFrame()

    rows = []
    for j, idx in enumerate(peaks_global):
        metrics = estimate_local_peak_metrics(
            wl=wl,
            y=y,
            y_smooth=y_smooth,
            idx=int(idx),
            local_window_px=int(local_window_px),
            min_distance_px=int(min_distance_px),
            spike_width_px=int(spike_width_px),
            spike_density_window_px=int(spike_density_window_px),
        )
        quality, score, reason = classify_peak_from_metrics(
            metrics,
            adaptive_min_snr_clean=float(adaptive_min_snr_clean),
            adaptive_min_snr_noisy=float(adaptive_min_snr_noisy),
            max_noise_zone_score=float(max_noise_zone_score),
            min_width_px=int(min_width_px),
            max_width_px=int(max_width_px),
        )

        if quality == "likely_noise" and not show_noise_candidates:
            continue
        if quality == "rejected" and not show_noise_candidates:
            continue

        row = {
            "peak_id": int(j),
            "pixel": int(idx),
            "lambda_peak_nm": float(wl[idx]),
            "intensity_peak": float(y[idx]),
            "prominence": float(prominences_global[j]) if j < len(prominences_global) else np.nan,
            "detector_mode": "adaptive_context",
            "auto_quality": quality,
            "auto_score": float(score),
            "auto_reason": reason,
            "sigma_global": float(sigma_global),
        }
        row.update(metrics)
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    # Ordena por calidad y score, no solo por altura.
    quality_rank = {"accepted": 0, "uncertain": 1, "weak_candidate": 2, "likely_noise": 3, "rejected": 4}
    out["_quality_rank"] = out["auto_quality"].map(quality_rank).fillna(9)
    out = out.sort_values(["_quality_rank", "auto_score", "prominence"], ascending=[True, False, False]).head(int(max_peaks))
    out = out.sort_values("lambda_peak_nm").reset_index(drop=True)
    out["peak_id"] = np.arange(len(out), dtype=int)
    out = out.drop(columns=["_quality_rank"], errors="ignore")
    return out


def add_temporal_persistence(
    peaks: pd.DataFrame,
    wl: np.ndarray,
    spectra: np.ndarray,
    frame: int,
    smooth_window: int,
    smooth_poly: int,
    min_distance_px: int,
    persistence_window: int,
    persistence_tol_nm: float,
    persistence_min_snr: float,
) -> pd.DataFrame:
    """Evalúa si un peak aparece en frames vecinos cerca de la misma lambda."""
    if peaks is None or peaks.empty or spectra is None:
        return peaks

    peaks = peaks.copy()
    n_frames = spectra.shape[0]
    frame = int(frame)
    frames_check = [
        fr for fr in range(max(0, frame - int(persistence_window)), min(n_frames - 1, frame + int(persistence_window)) + 1)
        if fr != frame
    ]

    persistence_counts = []
    persistence_frames_all = []
    persistence_best_snr = []

    for _, r in peaks.iterrows():
        lam = float(r["lambda_peak_nm"])
        count = 0
        frames_found = []
        best_snr = 0.0

        for fr in frames_check:
            yy = spectra[fr].astype(float)
            y_smooth = smooth_for_detection(yy, smooth_window, smooth_poly)
            idx_near = np.where(np.isfinite(wl) & np.isfinite(yy) & (wl >= lam - persistence_tol_nm) & (wl <= lam + persistence_tol_nm))[0]
            if len(idx_near) < 3:
                continue
            idx_peak = idx_near[int(np.nanargmax(y_smooth[idx_near]))]
            metrics = estimate_local_peak_metrics(
                wl=wl,
                y=yy,
                y_smooth=y_smooth,
                idx=int(idx_peak),
                local_window_px=81,
                min_distance_px=min_distance_px,
                spike_width_px=2,
                spike_density_window_px=101,
            )
            snr = float(metrics.get("snr_prominence", 0.0)) if metrics.get("metric_ok", False) else 0.0
            if snr >= float(persistence_min_snr):
                count += 1
                frames_found.append(fr)
                best_snr = max(best_snr, snr)

        persistence_counts.append(count)
        persistence_frames_all.append(",".join(map(str, frames_found)))
        persistence_best_snr.append(best_snr)

    peaks["persistence_count"] = persistence_counts
    peaks["persistence_frames"] = persistence_frames_all
    peaks["persistence_best_neighbor_snr"] = persistence_best_snr

    # Ajuste final de calidad con persistencia temporal:
    # No aceptamos solo por persistencia, pero sí elevamos/downgradeamos casos ambiguos.
    for i, r in peaks.iterrows():
        q = str(r.get("auto_quality", "accepted"))
        count = int(r.get("persistence_count", 0))
        snr = float(r.get("snr_prominence", 0.0))
        noise_score = float(r.get("noise_zone_score", 0.0))
        spike_like = bool(r.get("spike_like", False))

        if q == "accepted" and count == 0 and noise_score > 2.8 and snr < 10:
            peaks.at[i, "auto_quality"] = "uncertain"
            peaks.at[i, "auto_reason"] = str(r.get("auto_reason", "")) + "|downgraded_no_persistence_noisy_zone"
        elif q == "weak_candidate" and count >= 1 and not spike_like:
            peaks.at[i, "auto_quality"] = "uncertain"
            peaks.at[i, "auto_reason"] = str(r.get("auto_reason", "")) + "|upgraded_by_persistence"
        elif q == "uncertain" and count >= 2 and not spike_like:
            peaks.at[i, "auto_quality"] = "accepted"
            peaks.at[i, "auto_reason"] = str(r.get("auto_reason", "")) + "|upgraded_by_strong_persistence"

    return peaks


def detect_frame_peaks(
    wl: np.ndarray,
    y: np.ndarray,
    wl_min: Optional[float],
    wl_max: Optional[float],
    smooth_window: int,
    smooth_poly: int,
    prom_mult: float,
    min_distance_px: int,
    max_peaks: int,
    detector_mode: str = "simple_prominence",
    local_window_px: int = 81,
    spike_width_px: int = 2,
    spike_density_window_px: int = 101,
    adaptive_min_snr_clean: float = 3.5,
    adaptive_min_snr_noisy: float = 7.0,
    max_noise_zone_score: float = 2.8,
    min_width_px: int = 2,
    max_width_px: int = 80,
    show_noise_candidates: bool = False,
) -> pd.DataFrame:
    """Detector principal. simple_prominence mantiene el método antiguo; adaptive_context usa contexto/ruido/spikes."""
    if str(detector_mode) == "adaptive_context":
        return detect_frame_peaks_adaptive(
            wl=wl,
            y=y,
            wl_min=wl_min,
            wl_max=wl_max,
            smooth_window=smooth_window,
            smooth_poly=smooth_poly,
            min_distance_px=min_distance_px,
            max_peaks=max_peaks,
            local_window_px=local_window_px,
            spike_width_px=spike_width_px,
            spike_density_window_px=spike_density_window_px,
            adaptive_min_snr_clean=adaptive_min_snr_clean,
            adaptive_min_snr_noisy=adaptive_min_snr_noisy,
            max_noise_zone_score=max_noise_zone_score,
            min_width_px=min_width_px,
            max_width_px=max_width_px,
            show_noise_candidates=show_noise_candidates,
        )

    # Método antiguo por prominencia global.
    mask = np.isfinite(wl) & np.isfinite(y)

    if wl_min is not None:
        mask &= wl >= wl_min
    if wl_max is not None:
        mask &= wl <= wl_max

    valid_idx = np.where(mask)[0]
    if len(valid_idx) < 5:
        return pd.DataFrame()

    y_smooth = smooth_for_detection(y, smooth_window, smooth_poly)
    local = y_smooth[valid_idx]
    sigma = robust_sigma(local)
    prominence = max(float(prom_mult) * sigma, 1e-12)

    if find_peaks is not None:
        peaks_local, props = find_peaks(
            local,
            prominence=prominence,
            distance=max(1, int(min_distance_px)),
        )
    else:
        peaks_local, props = simple_find_peaks_fallback(
            local,
            max(1, int(min_distance_px)),
            prominence,
        )

    peaks_global = valid_idx[peaks_local]
    if len(peaks_global) == 0:
        return pd.DataFrame()

    prominences = props.get("prominences", np.full(len(peaks_global), np.nan))

    rows = []
    for j, idx in enumerate(peaks_global):
        rows.append({
            "peak_id": int(j),
            "pixel": int(idx),
            "lambda_peak_nm": float(wl[idx]),
            "intensity_peak": float(y[idx]),
            "prominence": float(prominences[j]) if j < len(prominences) else np.nan,
            "detector_mode": "simple_prominence",
            "auto_quality": "accepted",
            "auto_score": np.nan,
            "auto_reason": "simple_prominence_detector",
        })

    out = pd.DataFrame(rows)
    out = out.sort_values("prominence", ascending=False).head(int(max_peaks))
    out = out.sort_values("lambda_peak_nm").reset_index(drop=True)
    out["peak_id"] = np.arange(len(out), dtype=int)
    return out


def match_peaks_to_final(
    peaks: pd.DataFrame,
    final_rows_frame: pd.DataFrame,
    match_tol_nm: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    peaks = peaks.copy()

    if peaks.empty:
        missing = final_rows_frame.copy() if not final_rows_frame.empty else pd.DataFrame()
        return peaks, missing

    peaks["status"] = "detected_only"
    peaks["matched_final"] = False
    peaks["label"] = ""
    peaks["matched_lambda_final_nm"] = np.nan
    peaks["matched_delta_nm"] = np.nan
    peaks["matched_line_id"] = ""

    if final_rows_frame is None or final_rows_frame.empty:
        return peaks, pd.DataFrame()

    used_final = set()

    for i, p in peaks.iterrows():
        lam = float(p["lambda_peak_nm"])
        diffs = np.abs(final_rows_frame["lambda_final_nm"].astype(float) - lam)
        if diffs.empty:
            continue

        j = diffs.idxmin()
        delta = float(diffs.loc[j])

        if delta <= float(match_tol_nm):
            row = final_rows_frame.loc[j]
            final_status = str(row.get("final_status", "used_pure"))
            plot_status = "used_blend" if re.search(r"blend|mixto|mixed|band|ambig", final_status, re.I) else "used_pure"

            peaks.at[i, "status"] = plot_status
            peaks.at[i, "matched_final"] = True
            peaks.at[i, "label"] = str(row.get("final_label", plot_status))
            peaks.at[i, "matched_lambda_final_nm"] = float(row["lambda_final_nm"])
            peaks.at[i, "matched_delta_nm"] = delta
            peaks.at[i, "matched_line_id"] = str(row.get("line_id", ""))
            used_final.add(j)

    missing = final_rows_frame.drop(index=list(used_final), errors="ignore").copy()
    return peaks, missing


# -----------------------------
# Ajuste gaussiano local
# -----------------------------

def gaussian_with_baseline(x, amp, mu, sigma, base, slope):
    return base + slope * (x - mu) + amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def lorentzian_with_baseline(x, amp, mu, gamma, base, slope):
    gamma = np.maximum(np.abs(gamma), 1e-12)
    return base + slope * (x - mu) + amp / (1.0 + ((x - mu) / gamma) ** 2)


def pseudo_voigt_with_baseline(x, amp, mu, sigma, eta, base, slope):
    sigma = np.maximum(np.abs(sigma), 1e-12)
    gamma = sigma
    gaussian_part = np.exp(-0.5 * ((x - mu) / sigma) ** 2)
    lorentzian_part = 1.0 / (1.0 + ((x - mu) / gamma) ** 2)
    return base + slope * (x - mu) + amp * ((1.0 - eta) * gaussian_part + eta * lorentzian_part)


def _fit_score(y_true: np.ndarray, y_pred: np.ndarray, n_params: int) -> Tuple[float, float]:
    resid = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    rss = float(np.nansum(resid ** 2))
    n = max(int(np.isfinite(resid).sum()), 1)
    rmse = float(np.sqrt(rss / n))
    aic = float(n * np.log(max(rss / n, 1e-30)) + 2 * n_params)
    return rmse, aic


def direct_integral_fit(wl: np.ndarray, y: np.ndarray, center_nm: float, window_nm: float) -> Dict[str, object]:
    idx = np.where(
        np.isfinite(wl)
        & np.isfinite(y)
        & (wl >= center_nm - window_nm)
        & (wl <= center_nm + window_nm)
    )[0]
    if len(idx) < 2:
        return {"fit_ok": False, "fit_reason": "integral_too_few_points", "fit_model": "direct_integral"}

    x = wl[idx].astype(float)
    yy = y[idx].astype(float)
    base = float(np.nanpercentile(yy, 15))
    yy_corr = np.maximum(yy - base, 0.0)
    area = float(np.trapz(yy_corr, x))
    if np.nansum(yy_corr) > 0:
        centroid = float(np.nansum(x * yy_corr) / np.nansum(yy_corr))
    else:
        centroid = float(x[np.nanargmax(yy)])

    return {
        "fit_ok": True,
        "fit_reason": "direct_integral",
        "fit_model": "direct_integral",
        "fit_amp": float(np.nanmax(yy) - base),
        "fit_mu_nm": centroid,
        "fit_sigma_nm": np.nan,
        "fit_fwhm_nm": np.nan,
        "fit_base": base,
        "fit_slope": np.nan,
        "fit_area": area,
        "fit_eta": np.nan,
        "fit_rmse": np.nan,
        "fit_aic": np.nan,
        "x_fit": x,
        "y_fit": None,
        "x_data": x,
        "y_data": yy,
    }


def parabolic_vertex_fit(wl: np.ndarray, y: np.ndarray, center_nm: float, window_nm: float) -> Dict[str, object]:
    idx = np.where(
        np.isfinite(wl)
        & np.isfinite(y)
        & (wl >= center_nm - window_nm)
        & (wl <= center_nm + window_nm)
    )[0]
    if len(idx) < 3:
        return {"fit_ok": False, "fit_reason": "parabolic_too_few_points", "fit_model": "parabolic"}

    x = wl[idx].astype(float)
    yy = y[idx].astype(float)
    try:
        coeff = np.polyfit(x, yy, deg=2)
        a, b, c = coeff
        if abs(a) < 1e-20:
            mu = float(x[np.nanargmax(yy)])
            ok = False
            reason = "parabolic_flat"
        else:
            mu = float(-b / (2 * a))
            if mu < float(np.nanmin(x)) or mu > float(np.nanmax(x)):
                mu = float(x[np.nanargmax(yy)])
                ok = False
                reason = "parabolic_vertex_outside_window"
            else:
                ok = bool(a < 0)
                reason = "ok" if ok else "parabolic_opens_up"

        xx = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 300)
        yyfit = np.polyval(coeff, xx)
        ypred = np.polyval(coeff, x)
        rmse, aic = _fit_score(yy, ypred, n_params=3)

        base = float(np.nanpercentile(yy, 15))
        area = float(np.trapz(np.maximum(yy - base, 0), x))
        amp = float(np.polyval(coeff, mu) - base)

        return {
            "fit_ok": ok,
            "fit_reason": reason,
            "fit_model": "parabolic",
            "fit_amp": amp,
            "fit_mu_nm": mu,
            "fit_sigma_nm": np.nan,
            "fit_fwhm_nm": np.nan,
            "fit_base": base,
            "fit_slope": np.nan,
            "fit_area": area,
            "fit_eta": np.nan,
            "fit_rmse": rmse,
            "fit_aic": aic,
            "x_fit": xx,
            "y_fit": yyfit,
            "x_data": x,
            "y_data": yy,
        }
    except Exception as exc:
        return {"fit_ok": False, "fit_reason": f"parabolic_failed: {exc}", "fit_model": "parabolic"}


def fit_peak_model_curve(
    model_name: str,
    model_func,
    x: np.ndarray,
    yy: np.ndarray,
    center_nm: float,
    window_nm: float,
) -> Dict[str, object]:
    if curve_fit is None:
        return {"fit_ok": False, "fit_reason": "scipy_not_available", "fit_model": model_name}

    base0 = float(np.nanpercentile(yy, 15))
    amp0 = float(np.nanmax(yy) - base0)
    mu0 = float(x[np.nanargmax(yy)])
    sigma0 = max(float(window_nm) / 5.0, 1e-4)

    try:
        if model_name == "gaussian":
            p0 = [amp0, mu0, sigma0, base0, 0.0]
            bounds = (
                [0, center_nm - window_nm, 1e-6, -np.inf, -np.inf],
                [np.inf, center_nm + window_nm, max(window_nm * 2, 1e-4), np.inf, np.inf],
            )
            n_params = 5
        elif model_name == "lorentzian":
            p0 = [amp0, mu0, sigma0, base0, 0.0]
            bounds = (
                [0, center_nm - window_nm, 1e-6, -np.inf, -np.inf],
                [np.inf, center_nm + window_nm, max(window_nm * 2, 1e-4), np.inf, np.inf],
            )
            n_params = 5
        elif model_name == "pseudo_voigt":
            p0 = [amp0, mu0, sigma0, 0.5, base0, 0.0]
            bounds = (
                [0, center_nm - window_nm, 1e-6, 0.0, -np.inf, -np.inf],
                [np.inf, center_nm + window_nm, max(window_nm * 2, 1e-4), 1.0, np.inf, np.inf],
            )
            n_params = 6
        else:
            return {"fit_ok": False, "fit_reason": f"unknown_model_{model_name}", "fit_model": model_name}

        popt, _ = curve_fit(model_func, x, yy, p0=p0, bounds=bounds, maxfev=20000)
        ypred = model_func(x, *popt)
        rmse, aic = _fit_score(yy, ypred, n_params=n_params)

        if model_name == "pseudo_voigt":
            amp, mu, sigma, eta, base, slope = popt
            eta = float(eta)
        else:
            amp, mu, sigma, base, slope = popt
            eta = np.nan

        sigma = abs(float(sigma))
        if model_name == "lorentzian":
            fwhm = 2.0 * sigma
            area = float(abs(amp) * np.pi * sigma)
        else:
            fwhm = 2.354820045 * sigma
            area = float(abs(amp) * sigma * np.sqrt(2 * np.pi))

        xx = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 400)
        yyfit = model_func(xx, *popt)

        return {
            "fit_ok": True,
            "fit_reason": "ok",
            "fit_model": model_name,
            "fit_amp": float(amp),
            "fit_mu_nm": float(mu),
            "fit_sigma_nm": sigma,
            "fit_fwhm_nm": float(fwhm),
            "fit_base": float(base),
            "fit_slope": float(slope),
            "fit_area": area,
            "fit_eta": eta,
            "fit_rmse": rmse,
            "fit_aic": aic,
            "x_fit": xx,
            "y_fit": yyfit,
            "x_data": x,
            "y_data": yy,
        }
    except Exception as exc:
        return {"fit_ok": False, "fit_reason": f"{model_name}_failed: {exc}", "fit_model": model_name}



def integration_baseline(x: np.ndarray, y: np.ndarray, method: str = "linear_edges", edge_fraction: float = 0.18) -> np.ndarray:
    """Baseline local dentro de la ROI. Devuelve baseline evaluada en x."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0:
        return np.asarray([], dtype=float)

    method = str(method)
    n = len(x)
    edge_n = max(1, int(np.ceil(n * float(edge_fraction))))
    edge_n = min(edge_n, max(1, n // 2))

    if method == "percentile_10":
        base = float(np.nanpercentile(y, 10))
        return np.full_like(y, base, dtype=float)

    if method == "min_local":
        base = float(np.nanmin(y))
        return np.full_like(y, base, dtype=float)

    if method == "median_edges":
        left = float(np.nanmedian(y[:edge_n]))
        right = float(np.nanmedian(y[-edge_n:]))
        base = 0.5 * (left + right)
        return np.full_like(y, base, dtype=float)

    # default: linear_edges
    left = float(np.nanmedian(y[:edge_n]))
    right = float(np.nanmedian(y[-edge_n:]))
    if np.nanmax(x) == np.nanmin(x):
        return np.full_like(y, 0.5 * (left + right), dtype=float)
    return left + (right - left) * (x - x[0]) / (x[-1] - x[0])


def nearest_index(x: np.ndarray, value: float) -> int:
    return int(np.nanargmin(np.abs(np.asarray(x, dtype=float) - float(value))))


def estimate_roi_indices(
    wl: np.ndarray,
    y: np.ndarray,
    center_nm: float,
    fit: Dict[str, object],
    roi_method: str,
    fixed_half_width_nm: float,
    max_half_width_nm: float,
    threshold_fraction: float,
    fwhm_scale: float,
    min_points: int = 3,
) -> np.ndarray:
    """ROI adaptativa alrededor de un peak."""
    wl = np.asarray(wl, dtype=float)
    y = np.asarray(y, dtype=float)

    center_fit = fit.get("fit_mu_nm", np.nan)
    center = float(center_fit) if np.isfinite(center_fit) else float(center_nm)

    # fwhm estimate
    fwhm = fit.get("fit_fwhm_nm", np.nan)
    if not np.isfinite(fwhm) or float(fwhm) <= 0:
        fwhm = max(float(fixed_half_width_nm) / 1.5, 1e-6)

    roi_method = str(roi_method)

    if roi_method == "fixed_window":
        half = float(fixed_half_width_nm)
        return np.where(np.isfinite(wl) & np.isfinite(y) & (wl >= center - half) & (wl <= center + half))[0]

    if roi_method == "fwhm_scaled":
        half = min(float(max_half_width_nm), max(float(fixed_half_width_nm) * 0.35, float(fwhm_scale) * float(fwhm)))
        return np.where(np.isfinite(wl) & np.isfinite(y) & (wl >= center - half) & (wl <= center + half))[0]

    # threshold/local minima methods work in a max search window
    search_idx = np.where(np.isfinite(wl) & np.isfinite(y) & (wl >= center - max_half_width_nm) & (wl <= center + max_half_width_nm))[0]
    if len(search_idx) < min_points:
        half = float(fixed_half_width_nm)
        return np.where(np.isfinite(wl) & np.isfinite(y) & (wl >= center - half) & (wl <= center + half))[0]

    j0_global = search_idx[nearest_index(wl[search_idx], center)]
    # allow center to snap to local maximum near center, but not too far
    local_peak_window = np.where(np.isfinite(wl) & np.isfinite(y) & (wl >= center - fixed_half_width_nm) & (wl <= center + fixed_half_width_nm))[0]
    if len(local_peak_window):
        j0_global = local_peak_window[int(np.nanargmax(y[local_peak_window]))]

    yy = y[search_idx]
    base = float(np.nanpercentile(yy, 15))
    peak_height = float(y[j0_global] - base)
    if peak_height <= 0 or not np.isfinite(peak_height):
        half = float(fixed_half_width_nm)
        return np.where(np.isfinite(wl) & np.isfinite(y) & (wl >= center - half) & (wl <= center + half))[0]

    threshold = base + float(threshold_fraction) * peak_height

    pos = int(np.where(search_idx == j0_global)[0][0])
    left_pos = pos
    right_pos = pos

    if roi_method == "local_minima":
        # Expand until local valley or threshold crossing. This is deliberately conservative.
        while left_pos > 1:
            if yy[left_pos] <= threshold:
                break
            if yy[left_pos - 1] > yy[left_pos] and yy[left_pos] < yy[left_pos + 1]:
                break
            left_pos -= 1
        while right_pos < len(search_idx) - 2:
            if yy[right_pos] <= threshold:
                break
            if yy[right_pos - 1] > yy[right_pos] and yy[right_pos] < yy[right_pos + 1]:
                break
            right_pos += 1
    else:
        # threshold_prominence default
        while left_pos > 0 and yy[left_pos] > threshold:
            left_pos -= 1
        while right_pos < len(search_idx) - 1 and yy[right_pos] > threshold:
            right_pos += 1

    roi = search_idx[left_pos:right_pos + 1]
    if len(roi) < min_points:
        half = max(float(fixed_half_width_nm) * 0.5, float(fwhm))
        roi = np.where(np.isfinite(wl) & np.isfinite(y) & (wl >= center - half) & (wl <= center + half))[0]
    return roi


def integrate_peak_adaptive(
    wl: np.ndarray,
    y: np.ndarray,
    center_nm: float,
    fit: Dict[str, object],
    roi_method: str = "threshold_prominence",
    baseline_method: str = "linear_edges",
    fixed_half_width_nm: float = 0.35,
    max_half_width_nm: float = 1.50,
    threshold_fraction: float = 0.12,
    fwhm_scale: float = 2.5,
) -> Dict[str, object]:
    """Calcula área con ROI adaptativa y baseline local."""
    roi_idx = estimate_roi_indices(
        wl=wl,
        y=y,
        center_nm=center_nm,
        fit=fit,
        roi_method=roi_method,
        fixed_half_width_nm=fixed_half_width_nm,
        max_half_width_nm=max_half_width_nm,
        threshold_fraction=threshold_fraction,
        fwhm_scale=fwhm_scale,
    )
    if len(roi_idx) < 2:
        return {
            "integration_ok": False,
            "integration_reason": "too_few_points_roi",
            "roi_method": roi_method,
            "baseline_method": baseline_method,
            "n_points_roi": int(len(roi_idx)),
        }

    x = np.asarray(wl[roi_idx], dtype=float)
    yy = np.asarray(y[roi_idx], dtype=float)
    base = integration_baseline(x, yy, baseline_method)
    corrected = yy - base
    corrected_positive = np.maximum(corrected, 0.0)

    area_signed = float(np.trapz(corrected, x))
    area_positive = float(np.trapz(corrected_positive, x))

    if np.nansum(corrected_positive) > 0:
        centroid = float(np.nansum(x * corrected_positive) / np.nansum(corrected_positive))
    else:
        centroid = float(x[np.nanargmax(yy)])

    height = float(np.nanmax(yy - base))
    baseline_at_peak = float(base[nearest_index(x, center_nm)])

    return {
        "integration_ok": True,
        "integration_reason": "ok",
        "roi_method": roi_method,
        "baseline_method": baseline_method,
        "roi_min_nm": float(np.nanmin(x)),
        "roi_max_nm": float(np.nanmax(x)),
        "n_points_roi": int(len(x)),
        "area_signed": area_signed,
        "area_positive": area_positive,
        "centroid_area_nm": centroid,
        "height_above_baseline": height,
        "baseline_at_peak": baseline_at_peak,
        "x_roi": x,
        "y_roi": yy,
        "baseline_roi": base,
        "y_corrected": corrected,
    }


def fit_peak_selected_model(
    wl: np.ndarray,
    y: np.ndarray,
    center_nm: float,
    window_nm: float,
    model_choice: str,
) -> Dict[str, object]:
    """Permite elegir modelo manualmente o usar modo adaptativo."""
    model_choice = str(model_choice)

    if model_choice == "auto_adaptativo":
        return fit_peak_adaptive(wl, y, center_nm, window_nm)

    idx = np.where(
        np.isfinite(wl)
        & np.isfinite(y)
        & (wl >= center_nm - window_nm)
        & (wl <= center_nm + window_nm)
    )[0]

    if len(idx) < 3:
        return {"fit_ok": False, "fit_reason": "too_few_points", "fit_model": model_choice}

    x = wl[idx].astype(float)
    yy = y[idx].astype(float)

    if model_choice == "gaussian":
        out = fit_peak_model_curve("gaussian", gaussian_with_baseline, x, yy, center_nm, window_nm)
    elif model_choice == "lorentzian":
        out = fit_peak_model_curve("lorentzian", lorentzian_with_baseline, x, yy, center_nm, window_nm)
    elif model_choice == "pseudo_voigt":
        out = fit_peak_model_curve("pseudo_voigt", pseudo_voigt_with_baseline, x, yy, center_nm, window_nm)
    elif model_choice == "parabolic":
        out = parabolic_vertex_fit(wl, y, center_nm, min(window_nm, max(window_nm / 2, 0.03)))
    elif model_choice == "direct_integral":
        out = direct_integral_fit(wl, y, center_nm, window_nm)
    else:
        out = fit_peak_adaptive(wl, y, center_nm, window_nm)

    direct = direct_integral_fit(wl, y, center_nm, window_nm)
    out["area_direct_window"] = direct.get("fit_area", np.nan)
    out["center_direct_centroid_nm"] = direct.get("fit_mu_nm", np.nan)
    out["adaptive_note"] = (
        "Modelo elegido manualmente o adaptativo. "
        "Para comparar intensidades entre líneas, usa area_direct_window porque es homogénea."
    )
    return out


def fit_peak_adaptive(wl: np.ndarray, y: np.ndarray, center_nm: float, window_nm: float) -> Dict[str, object]:
    idx = np.where(
        np.isfinite(wl)
        & np.isfinite(y)
        & (wl >= center_nm - window_nm)
        & (wl <= center_nm + window_nm)
    )[0]

    if len(idx) < 3:
        return {"fit_ok": False, "fit_reason": "too_few_points", "fit_model": "failed"}

    x = wl[idx].astype(float)
    yy = y[idx].astype(float)

    candidates = []
    if len(idx) >= 6:
        candidates.append(fit_peak_model_curve("gaussian", gaussian_with_baseline, x, yy, center_nm, window_nm))
        candidates.append(fit_peak_model_curve("lorentzian", lorentzian_with_baseline, x, yy, center_nm, window_nm))
        candidates.append(fit_peak_model_curve("pseudo_voigt", pseudo_voigt_with_baseline, x, yy, center_nm, window_nm))

    # Parabolic is a fallback for center localization, not physical area.
    candidates.append(parabolic_vertex_fit(wl, y, center_nm, min(window_nm, max(window_nm / 2, 0.03))))

    ok_candidates = [
        c for c in candidates
        if c.get("fit_ok")
        and np.isfinite(c.get("fit_mu_nm", np.nan))
        and (center_nm - window_nm <= float(c.get("fit_mu_nm")) <= center_nm + window_nm)
    ]

    if ok_candidates:
        def keyfun(c):
            aic = c.get("fit_aic", np.nan)
            rmse = c.get("fit_rmse", np.nan)
            # prefer physical models over parabolic when scores are comparable
            model_penalty = 0 if c.get("fit_model") in ["gaussian", "lorentzian", "pseudo_voigt"] else 500
            if np.isfinite(aic):
                return (model_penalty, float(aic))
            if np.isfinite(rmse):
                return (model_penalty + 100, float(rmse))
            return (model_penalty + 999, np.inf)
        best = sorted(ok_candidates, key=keyfun)[0]
    else:
        best = direct_integral_fit(wl, y, center_nm, window_nm)

    direct = direct_integral_fit(wl, y, center_nm, window_nm)
    best["area_direct_window"] = direct.get("fit_area", np.nan)
    best["center_direct_centroid_nm"] = direct.get("fit_mu_nm", np.nan)
    best["adaptive_note"] = (
        "Modelo elegido automáticamente por AIC/RMSE. "
        "Para comparar intensidades entre líneas, usa area_direct_window porque es homogénea."
    )
    return best


def fit_peak_gaussian(wl: np.ndarray, y: np.ndarray, center_nm: float, window_nm: float) -> Dict[str, object]:
    idx = np.where(
        np.isfinite(wl)
        & np.isfinite(y)
        & (wl >= center_nm - window_nm)
        & (wl <= center_nm + window_nm)
    )[0]

    if len(idx) < 6:
        return {"fit_ok": False, "fit_reason": "too_few_points"}

    x = wl[idx].astype(float)
    yy = y[idx].astype(float)

    base0 = float(np.nanpercentile(yy, 15))
    amp0 = float(np.nanmax(yy) - base0)
    mu0 = float(x[np.nanargmax(yy)])
    sigma0 = max(float(window_nm) / 5.0, 1e-4)

    if curve_fit is None:
        area = float(np.trapz(np.maximum(yy - base0, 0), x))
        return {
            "fit_ok": False,
            "fit_reason": "scipy_not_available_integral_only",
            "fit_amp": amp0,
            "fit_mu_nm": mu0,
            "fit_sigma_nm": np.nan,
            "fit_fwhm_nm": np.nan,
            "fit_base": base0,
            "fit_slope": np.nan,
            "fit_area": area,
            "x_fit": x,
            "y_fit": None,
            "x_data": x,
            "y_data": yy,
        }

    try:
        bounds = (
            [0, center_nm - window_nm, 1e-6, -np.inf, -np.inf],
            [np.inf, center_nm + window_nm, max(window_nm * 2, 1e-4), np.inf, np.inf],
        )
        popt, pcov = curve_fit(
            gaussian_with_baseline,
            x,
            yy,
            p0=[amp0, mu0, sigma0, base0, 0.0],
            bounds=bounds,
            maxfev=10000,
        )

        amp, mu, sigma, base, slope = popt
        sigma = abs(float(sigma))
        fwhm = 2.354820045 * sigma
        area = float(abs(amp) * sigma * np.sqrt(2 * np.pi))
        xx = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 300)
        yyfit = gaussian_with_baseline(xx, *popt)

        return {
            "fit_ok": True,
            "fit_reason": "ok",
            "fit_amp": float(amp),
            "fit_mu_nm": float(mu),
            "fit_sigma_nm": sigma,
            "fit_fwhm_nm": float(fwhm),
            "fit_base": float(base),
            "fit_slope": float(slope),
            "fit_area": area,
            "x_fit": xx,
            "y_fit": yyfit,
            "x_data": x,
            "y_data": yy,
        }

    except Exception as exc:
        area = float(np.trapz(np.maximum(yy - base0, 0), x))
        return {
            "fit_ok": False,
            "fit_reason": f"fit_failed: {exc}",
            "fit_amp": amp0,
            "fit_mu_nm": mu0,
            "fit_sigma_nm": np.nan,
            "fit_fwhm_nm": np.nan,
            "fit_base": base0,
            "fit_slope": np.nan,
            "fit_area": area,
            "x_fit": x,
            "y_fit": None,
            "x_data": x,
            "y_data": yy,
        }


# -----------------------------
# Plotting
# -----------------------------

def downsample_xy(x: np.ndarray, y: np.ndarray, max_points: int) -> Tuple[np.ndarray, np.ndarray]:
    if max_points <= 0 or len(x) <= max_points:
        return x, y
    step = int(np.ceil(len(x) / max_points))
    return x[::step], y[::step]


def local_peak_segment(wl: np.ndarray, y: np.ndarray, lam: float, draw_nm: float) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.where(
        np.isfinite(wl)
        & np.isfinite(y)
        & (wl >= lam - draw_nm)
        & (wl <= lam + draw_nm)
    )[0]

    if len(idx) >= 2:
        return wl[idx], y[idx]

    j = int(np.nanargmin(np.abs(wl - lam)))
    return np.asarray([wl[j]]), np.asarray([y[j]])




def local_baseline_for_display(x: np.ndarray, y: np.ndarray, method: str = "lower_envelope", edge_fraction: float = 0.18) -> np.ndarray:
    """Baseline reconstruida solo para visualizar la ROI del CSV automático."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0:
        return np.asarray([], dtype=float)

    n = len(x)
    if n < 4:
        return np.full_like(y, float(np.nanmin(y)), dtype=float)

    method = str(method)
    if method.lower() in ["nan", "none", "", "linear_edges"]:
        # Para CSVs viejos, mostrar una baseline más conservadora que linear_edges.
        method = "lower_envelope"

    if method == "median_edges":
        edge_n = max(1, min(n // 2, int(np.ceil(n * edge_fraction))))
        base = 0.5 * (float(np.nanpercentile(y[:edge_n], 25)) + float(np.nanpercentile(y[-edge_n:], 25)))
        return np.full_like(y, base, dtype=float)

    if method == "percentile_10":
        base = float(np.nanpercentile(y, 10))
        return np.full_like(y, base, dtype=float)

    if method == "min_local":
        base = float(np.nanmin(y))
        return np.full_like(y, base, dtype=float)

    if method == "edge_min":
        edge_n = max(1, min(n // 2, int(np.ceil(n * 0.25))))
        left = float(np.nanpercentile(y[:edge_n], 20))
        right = float(np.nanpercentile(y[-edge_n:], 20))
        if x[-1] == x[0]:
            return np.full_like(y, min(left, right), dtype=float)
        return left + (right - left) * (x - x[0]) / (x[-1] - x[0])

    # lower_envelope default
    nseg = min(5, max(3, n // 3))
    edges = np.linspace(0, n, nseg + 1).astype(int)
    xs = []
    ys = []
    for i in range(nseg):
        a, b = edges[i], edges[i + 1]
        if b <= a:
            continue
        xx = x[a:b]
        yy = y[a:b]
        q = float(np.nanpercentile(yy, 20))
        j = int(np.nanargmin(np.abs(yy - q)))
        xs.append(float(xx[j]))
        ys.append(q)
    if len(xs) >= 2:
        try:
            coeff = np.polyfit(np.asarray(xs), np.asarray(ys), deg=1)
            base = np.polyval(coeff, x)
            cap = float(np.nanpercentile(y, 45))
            return np.minimum(base, cap).astype(float)
        except Exception:
            pass
    return np.full_like(y, float(np.nanpercentile(y, 20)), dtype=float)



def odd_window_viewer(n: int, desired: int) -> int:
    desired = int(desired)
    if desired % 2 == 0:
        desired += 1
    if desired >= n:
        desired = n - 1 if n % 2 == 0 else n
    if desired < 3:
        desired = 3
    if desired % 2 == 0:
        desired += 1
    return max(3, desired)


def savgol_baseline_viewer(y: np.ndarray, window: int = 151, poly: int = 2) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if savgol_filter is None or len(y) < 7:
        return np.full_like(y, float(np.nanpercentile(y, 25)), dtype=float)
    w = odd_window_viewer(len(y), min(window, len(y)-1))
    p = min(poly, w-2)
    try:
        return savgol_filter(y, window_length=w, polyorder=p, mode="interp")
    except Exception:
        return np.full_like(y, float(np.nanpercentile(y, 25)), dtype=float)


def get_roi_from_auto_row(wl: np.ndarray, y: np.ndarray, row: pd.Series, fallback_half_width: float = 0.45):
    """Devuelve x_roi, y_roi, baseline_roi para un peak del CSV automático."""
    lam = pd.to_numeric(row.get("fit_mu_nm", row.get("lambda_peak_nm", np.nan)), errors="coerce")
    if not np.isfinite(lam):
        lam = pd.to_numeric(row.get("lambda_peak_nm", np.nan), errors="coerce")

    roi_min = pd.to_numeric(row.get("roi_min_nm", np.nan), errors="coerce")
    roi_max = pd.to_numeric(row.get("roi_max_nm", np.nan), errors="coerce")

    if not np.isfinite(roi_min) or not np.isfinite(roi_max) or roi_max <= roi_min:
        roi_min = lam - float(fallback_half_width)
        roi_max = lam + float(fallback_half_width)

    idx = np.where(np.isfinite(wl) & np.isfinite(y) & (wl >= float(roi_min)) & (wl <= float(roi_max)))[0]
    if len(idx) < 2:
        j = int(np.nanargmin(np.abs(wl - lam)))
        idx = np.arange(max(0, j - 3), min(len(wl), j + 4))

    x = wl[idx].astype(float)
    yy = y[idx].astype(float)

    baseline_method = str(row.get("baseline_method", "lower_envelope"))

    # 1) Preferir baseline polynomial exacta guardada por el detector.
    c0 = pd.to_numeric(row.get("baseline_poly_c0", np.nan), errors="coerce")
    c1 = pd.to_numeric(row.get("baseline_poly_c1", np.nan), errors="coerce")
    c2 = pd.to_numeric(row.get("baseline_poly_c2", np.nan), errors="coerce")
    deg = pd.to_numeric(row.get("baseline_poly_degree", np.nan), errors="coerce")

    if np.isfinite(c0) and np.isfinite(c1):
        if np.isfinite(deg) and int(deg) == 2 and np.isfinite(c2):
            b = c0 * x**2 + c1 * x + c2
        else:
            b = c0 * x + c1

    elif baseline_method == "savgol_curve":
        full_base = savgol_baseline_viewer(y, window=151, poly=2)
        b = full_base[idx].astype(float)

    else:
        # Fallback a línea entre extremos guardados.
        blx = pd.to_numeric(row.get("baseline_left_nm", np.nan), errors="coerce")
        brx = pd.to_numeric(row.get("baseline_right_nm", np.nan), errors="coerce")
        bly = pd.to_numeric(row.get("baseline_left_y", np.nan), errors="coerce")
        bry = pd.to_numeric(row.get("baseline_right_y", np.nan), errors="coerce")
        if np.isfinite(blx) and np.isfinite(brx) and np.isfinite(bly) and np.isfinite(bry) and brx != blx:
            b = bly + (bry - bly) * (x - blx) / (brx - blx)
        else:
            if baseline_method.lower() in ["nan", "none", ""]:
                baseline_method = "lower_envelope"
            b = local_baseline_for_display(x, yy, baseline_method)

    area_pos_display = float(np.trapz(np.maximum(yy - b, 0), x)) if len(x) >= 2 else np.nan
    area_signed_display = float(np.trapz(yy - b, x)) if len(x) >= 2 else np.nan
    return x, yy, b, area_pos_display, area_signed_display


def make_csv_integration_grid(
    wl: np.ndarray,
    y: np.ndarray,
    auto_rows: pd.DataFrame,
    shot: int,
    spectrometer: str,
    frame: int,
    max_peaks: int = 12,
    zoom_pad_nm: float = 0.20,
    ncols: int = 2,
) -> go.Figure:
    """Grilla con la integración ROI para cada peak seleccionado del CSV automático."""
    if auto_rows is None or auto_rows.empty:
        fig = go.Figure()
        fig.update_layout(title="No hay peaks CSV automático para mostrar")
        return fig

    rows = auto_rows.copy()
    if "auto_quality" in rows.columns:
        rank = {"accepted": 0, "uncertain": 1, "weak_candidate": 2, "likely_noise": 3, "rejected": 4}
        rows["_rank"] = rows["auto_quality"].map(rank).fillna(9)
    else:
        rows["_rank"] = 0
    if "area_positive" in rows.columns:
        rows["_area_sort"] = pd.to_numeric(rows["area_positive"], errors="coerce").fillna(0)
    else:
        rows["_area_sort"] = 0

    rows = rows.sort_values(["_rank", "_area_sort"], ascending=[True, False]).head(int(max_peaks)).reset_index(drop=True)

    n = len(rows)
    ncols = max(1, int(ncols))
    nrows = int(np.ceil(n / ncols))

    titles = []
    for _, r in rows.iterrows():
        q = str(r.get("auto_quality", ""))
        ns = str(r.get("nist_match_status", ""))
        sp = str(r.get("nist_involved_species", ""))
        lam = pd.to_numeric(r.get("lambda_peak_nm", np.nan), errors="coerce")
        titles.append(f"{q} | {ns} | {sp} | λ={lam:.2f}")

    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=titles,
        horizontal_spacing=0.07,
        vertical_spacing=0.11,
    )

    for k, (_, r) in enumerate(rows.iterrows()):
        rr = k // ncols + 1
        cc = k % ncols + 1

        q = str(r.get("auto_quality", "unknown"))
        color = AUTO_QUALITY_COLORS.get(q, "#333333")
        lam = pd.to_numeric(r.get("lambda_peak_nm", np.nan), errors="coerce")
        fit_mu = pd.to_numeric(r.get("fit_mu_nm", np.nan), errors="coerce")
        if not np.isfinite(fit_mu):
            fit_mu = lam

        xroi, yroi, broi, area_pos_display, area_signed_display = get_roi_from_auto_row(wl, y, r)
        if len(xroi) == 0:
            continue

        x0 = float(np.nanmin(xroi)) - zoom_pad_nm
        x1 = float(np.nanmax(xroi)) + zoom_pad_nm
        idx_zoom = np.where(np.isfinite(wl) & np.isfinite(y) & (wl >= x0) & (wl <= x1))[0]
        if len(idx_zoom) < 2:
            idx_zoom = np.where(np.isfinite(wl) & np.isfinite(y) & (wl >= float(fit_mu) - 0.5) & (wl <= float(fit_mu) + 0.5))[0]

        fig.add_trace(go.Scatter(
            x=wl[idx_zoom],
            y=y[idx_zoom],
            mode="lines+markers",
            name="datos",
            line=dict(color="black", width=1),
            marker=dict(size=3),
            showlegend=(k == 0),
            hovertemplate="λ=%{x:.4f}<br>I=%{y:.4g}<extra>datos</extra>",
        ), row=rr, col=cc)

        # Mostrar solo área positiva sobre baseline.
        # Si y < baseline, no se debe sombrear "área bajo la línea".
        yfill_top = np.maximum(yroi, broi)
        fig.add_trace(go.Scatter(
            x=np.concatenate([xroi, xroi[::-1]]),
            y=np.concatenate([yfill_top, broi[::-1]]),
            fill="toself",
            fillcolor="rgba(44, 160, 44, 0.25)",
            line=dict(color="rgba(44,160,44,0)"),
            name="área positiva integrada",
            showlegend=(k == 0),
            hoverinfo="skip",
        ), row=rr, col=cc)

        fig.add_trace(go.Scatter(
            x=xroi,
            y=broi,
            mode="lines",
            name="baseline ROI",
            line=dict(color="#2ca02c", width=2, dash="dash"),
            showlegend=(k == 0),
            hovertemplate="baseline=%{y:.4g}<extra></extra>",
        ), row=rr, col=cc)

        fig.add_vline(x=float(np.nanmin(xroi)), line=dict(color="#2ca02c", width=1, dash="dot"), row=rr, col=cc)
        fig.add_vline(x=float(np.nanmax(xroi)), line=dict(color="#2ca02c", width=1, dash="dot"), row=rr, col=cc)
        if np.isfinite(fit_mu):
            fig.add_vline(x=float(fit_mu), line=dict(color=color, width=2, dash="dash"), row=rr, col=cc)
        if np.isfinite(lam):
            fig.add_vline(x=float(lam), line=dict(color="red", width=1, dash="dot"), row=rr, col=cc)

        area_csv = pd.to_numeric(r.get("area_positive", np.nan), errors="coerce")
        snr = pd.to_numeric(r.get("snr_prominence", np.nan), errors="coerce")
        reason = str(r.get("rescue_note", "")) or str(r.get("auto_reason", ""))[:45]
        integ_ok = str(r.get("integration_ok", ""))
        integ_reason = str(r.get("integration_reason", ""))
        text = (
            f"CSV area={area_csv:.3g}<br>"
            f"display area={area_pos_display:.3g}<br>"
            f"integration_ok={integ_ok}<br>"
            f"{integ_reason}<br>"
            f"SNR={snr:.2g}<br>"
            f"{reason}"
        )
        fig.add_annotation(
            x=float(np.nanmin(xroi)),
            y=float(np.nanmax(yroi)),
            text=text,
            showarrow=False,
            font=dict(size=10, color=color),
            align="left",
            xanchor="left",
            yanchor="top",
            row=rr,
            col=cc,
        )

    fig.update_layout(
        title=f"Integración ROI de peaks seleccionados por CSV automático | shot {shot} | {spectrometer} | frame {frame}",
        height=max(360, 310 * nrows),
        margin=dict(l=50, r=20, t=90, b=50),
    )
    fig.update_xaxes(title_text="λ (nm)")
    fig.update_yaxes(title_text="I (u.a.)")
    return fig


AUTO_QUALITY_COLORS = {
    "accepted": "#00cc66",
    "uncertain": "#ff9900",
    "weak_candidate": "#9467bd",
    "likely_noise": "#7f7f7f",
    "rejected": "#d62728",
}
AUTO_NIST_SYMBOLS = {
    "pure_line_candidate": "circle",
    "blend_same_family_candidate": "diamond",
    "blend_mixed_family_candidate": "square",
    "unmatched": "x",
}


def filter_auto_csv_rows(auto_df: pd.DataFrame, shot: int, spectrometer: str, frame: int) -> pd.DataFrame:
    if auto_df is None or auto_df.empty:
        return pd.DataFrame()
    d = auto_df.copy()
    if "shot" in d.columns:
        d = d[pd.to_numeric(d["shot"], errors="coerce").astype("Int64").eq(int(shot))]
    if "spectrometer" in d.columns:
        d = d[d["spectrometer"].astype(str).eq(str(spectrometer))]
    if "frame" in d.columns:
        d = d[pd.to_numeric(d["frame"], errors="coerce").astype("Int64").eq(int(frame))]
    if "lambda_peak_nm" in d.columns:
        d["lambda_peak_nm"] = pd.to_numeric(d["lambda_peak_nm"], errors="coerce")
        d = d.dropna(subset=["lambda_peak_nm"])
    return d.reset_index(drop=True)


def parse_nist_candidates_for_hover(s: object, limit: int = 5) -> str:
    txt = str(s)
    if not txt or txt.lower() in ["nan", "none"]:
        return ""
    try:
        vals = json.loads(txt)
        if isinstance(vals, list):
            pieces = []
            for v in vals[:limit]:
                if isinstance(v, dict):
                    ion = v.get("ion", "?")
                    lam = v.get("lambda_nm", np.nan)
                    delta = v.get("delta_nm", np.nan)
                    try:
                        pieces.append(f"{ion} {float(lam):.3f} Δ={float(delta):.3f}")
                    except Exception:
                        pieces.append(str(v))
            return " | ".join(pieces)
    except Exception:
        pass
    return txt[:400]


def add_auto_csv_overlay(
    fig: go.Figure,
    wl: np.ndarray,
    y: np.ndarray,
    auto_rows: pd.DataFrame,
    draw_nm: float,
    show_roi: bool,
    show_labels: bool,
) -> go.Figure:
    """Agrega al gráfico los peaks que salieron del CSV automático."""
    if auto_rows is None or auto_rows.empty:
        return fig

    annotations = list(fig.layout.annotations) if fig.layout.annotations else []

    for _, r in auto_rows.iterrows():
        try:
            lam = float(r["lambda_peak_nm"])
        except Exception:
            continue

        q = str(r.get("auto_quality", "unknown"))
        color = AUTO_QUALITY_COLORS.get(q, "#333333")
        nist_status = str(r.get("nist_match_status", ""))
        symbol = AUTO_NIST_SYMBOLS.get(nist_status, "circle")
        sx, sy = local_peak_segment(wl, y, lam, draw_nm)

        hover = (
            f"<b>CSV automático</b><br>"
            f"auto_quality={q}<br>"
            f"auto_status={r.get('auto_status','')}<br>"
            f"nist={nist_status}<br>"
            f"λpeak={lam:.4f} nm<br>"
            f"fit_mu={r.get('fit_mu_nm', np.nan)}<br>"
            f"area_positive={r.get('area_positive', np.nan)}<br>"
            f"SNR={r.get('snr_prominence', np.nan)}<br>"
            f"noise_score={r.get('noise_zone_score', np.nan)}<br>"
            f"spike_like={r.get('spike_like', '')}<br>"
            f"persist={r.get('persistence_count', '')} frames {r.get('persistence_frames','')}<br>"
            f"species={r.get('nist_involved_species','')}<br>"
            f"families={r.get('nist_involved_families','')}<br>"
            f"reason={r.get('auto_reason','')}<br>"
            f"{parse_nist_candidates_for_hover(r.get('nist_candidates_json',''))}"
            "<extra></extra>"
        )

        fig.add_trace(go.Scatter(
            x=sx,
            y=sy,
            mode="lines+markers",
            name=f"CSV automático: {q}",
            line=dict(color=color, width=6, dash="dot"),
            marker=dict(color=color, size=11, symbol=symbol, line=dict(color="black", width=1)),
            showlegend=False,
            hovertemplate=hover,
        ))

        if show_roi and pd.notna(r.get("roi_min_nm", np.nan)) and pd.notna(r.get("roi_max_nm", np.nan)):
            try:
                fig.add_vrect(
                    x0=float(r["roi_min_nm"]),
                    x1=float(r["roi_max_nm"]),
                    fillcolor=color,
                    opacity=0.12,
                    line_width=0,
                )
            except Exception:
                pass

        if show_labels:
            try:
                j = int(np.nanargmin(np.abs(wl - lam)))
                ypeak = float(y[j])
                annotations.append(dict(
                    x=lam,
                    y=ypeak,
                    text=f"CSV {q}<br>{r.get('nist_involved_species','')}",
                    showarrow=True,
                    arrowhead=1,
                    ax=0,
                    ay=-45,
                    font=dict(size=10, color=color),
                ))
            except Exception:
                pass

    # legend proxy
    for q, color in AUTO_QUALITY_COLORS.items():
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="lines+markers",
            name=f"CSV auto {q}",
            line=dict(color=color, width=5, dash="dot"),
            marker=dict(color=color, size=9),
        ))

    fig.update_layout(annotations=annotations)
    return fig



def make_frame_figure(
    wl: np.ndarray,
    y: np.ndarray,
    peaks_matched: pd.DataFrame,
    missing_final: pd.DataFrame,
    shot: int,
    spectrometer: str,
    frame: int,
    cal_note: str,
    wl_min_view: Optional[float],
    wl_max_view: Optional[float],
    draw_nm: float,
    max_plot_points: int,
    show_labels: bool,
) -> go.Figure:
    mask = np.isfinite(wl) & np.isfinite(y)
    if wl_min_view is not None:
        mask &= wl >= wl_min_view
    if wl_max_view is not None:
        mask &= wl <= wl_max_view

    x = wl[mask]
    yy = y[mask]
    xplot, yplot = downsample_xy(x, yy, max_plot_points)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=xplot,
        y=yplot,
        mode="lines",
        name="espectro",
        line=dict(color="black", width=1),
        hovertemplate="λ=%{x:.4f} nm<br>I=%{y:.4g}<extra>espectro</extra>",
    ))

    # Peak segments
    for _, r in peaks_matched.iterrows():
        lam = float(r["lambda_peak_nm"])
        status = str(r.get("status", "detected_only"))
        color = STATUS_COLOR.get(status, "#8c8c8c")
        sx, sy = local_peak_segment(wl, y, lam, draw_nm)
        fig.add_trace(go.Scatter(
            x=sx,
            y=sy,
            mode="lines+markers" if len(sx) == 1 else "lines",
            name=STATUS_LABEL.get(status, status),
            line=dict(color=color, width=4),
            marker=dict(color=color, size=7),
            showlegend=False,
            hovertemplate=(
                f"status={status}<br>"
                f"auto_quality={r.get('auto_quality', '')}<br>"
                f"λpeak={lam:.4f} nm<br>"
                f"prom={r.get('prominence', np.nan):.4g}<br>"
                f"SNR={r.get('snr_prominence', np.nan):.3g}<br>"
                f"noise_score={r.get('noise_zone_score', np.nan):.3g}<br>"
                f"persist={r.get('persistence_count', '')}<br>"
                f"{str(r.get('label', ''))}<extra></extra>"
            ),
        ))

    # Missing final lines
    for _, r in missing_final.iterrows():
        lam = float(r["lambda_final_nm"])
        sx, sy = local_peak_segment(wl, y, lam, draw_nm)
        fig.add_trace(go.Scatter(
            x=sx,
            y=sy,
            mode="lines+markers" if len(sx) == 1 else "lines",
            name="final sin match auto",
            line=dict(color=STATUS_COLOR["final_without_auto_peak"], width=4, dash="dot"),
            marker=dict(color=STATUS_COLOR["final_without_auto_peak"], size=7),
            showlegend=False,
            hovertemplate=f"final sin match<br>λ={lam:.4f} nm<br>{str(r.get('final_label', ''))}<extra></extra>",
        ))
        fig.add_vline(x=lam, line=dict(color=STATUS_COLOR["final_without_auto_peak"], width=1, dash="dot"))

    if show_labels:
        annotations = []
        for _, r in peaks_matched[peaks_matched["status"] != "detected_only"].iterrows():
            annotations.append(dict(
                x=float(r["lambda_peak_nm"]),
                y=float(r["intensity_peak"]),
                text=str(r.get("label", ""))[:35],
                showarrow=True,
                arrowhead=1,
                ax=0,
                ay=-35,
                font=dict(size=10, color=STATUS_COLOR.get(str(r["status"]), "#444")),
            ))
        for _, r in missing_final.iterrows():
            annotations.append(dict(
                x=float(r["lambda_final_nm"]),
                y=float(np.nanmax(yy)) if len(yy) else 0,
                text=str(r.get("final_label", ""))[:35],
                showarrow=True,
                arrowhead=1,
                ax=0,
                ay=35,
                font=dict(size=10, color=STATUS_COLOR["final_without_auto_peak"]),
            ))
        fig.update_layout(annotations=annotations)

    # Legend proxy traces
    for status in ["detected_only", "used_pure", "used_blend", "final_without_auto_peak"]:
        fig.add_trace(go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name=STATUS_LABEL[status],
            line=dict(color=STATUS_COLOR[status], width=4),
        ))

    fig.update_layout(
        title=f"Paso 0 | shot {shot} | {spectrometer} | frame {frame} | eje λ={cal_note}",
        xaxis_title="Longitud de onda (nm)",
        yaxis_title="Intensidad (u.a.)",
        hovermode="closest",
        height=620,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=60, r=20, t=95, b=55),
    )

    if wl_min_view is not None or wl_max_view is not None:
        fig.update_xaxes(range=[
            wl_min_view if wl_min_view is not None else float(np.nanmin(wl)),
            wl_max_view if wl_max_view is not None else float(np.nanmax(wl)),
        ])

    return fig


def make_frame_grid_figure(
    wl: np.ndarray,
    spectra: np.ndarray,
    frames: List[int],
    final_ts: pd.DataFrame,
    nist_lines: pd.DataFrame,
    params: Dict[str, object],
    shot: int,
    spectrometer: str,
    cal_note: str,
) -> go.Figure:
    n = len(frames)
    ncols = int(params["grid_ncols"])
    nrows = int(math.ceil(n / ncols))

    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=[f"frame {f}" for f in frames],
        shared_xaxes=True,
        vertical_spacing=0.055,
        horizontal_spacing=0.04,
    )

    for idx, frame in enumerate(frames):
        row = idx // ncols + 1
        col = idx % ncols + 1

        y = spectra[frame].astype(float)
        peaks = detect_frame_peaks(
            wl=wl,
            y=y,
            wl_min=params["detect_wl_min"],
            wl_max=params["detect_wl_max"],
            smooth_window=int(params["smooth_window"]),
            smooth_poly=int(params["smooth_poly"]),
            prom_mult=float(params["prom_mult"]),
            min_distance_px=int(params["min_distance_px"]),
            max_peaks=int(params["max_peaks"]),
            detector_mode=str(params.get("detector_mode", "simple_prominence")),
            local_window_px=int(params.get("local_window_px", 81)),
            spike_width_px=int(params.get("spike_width_px", 2)),
            spike_density_window_px=int(params.get("spike_density_window_px", 101)),
            adaptive_min_snr_clean=float(params.get("adaptive_min_snr_clean", 3.5)),
            adaptive_min_snr_noisy=float(params.get("adaptive_min_snr_noisy", 7.0)),
            max_noise_zone_score=float(params.get("max_noise_zone_score", 2.8)),
            min_width_px=int(params.get("min_width_px", 2)),
            max_width_px=int(params.get("max_width_px", 80)),
            show_noise_candidates=bool(params.get("show_noise_candidates", False)),
        )
        if str(params.get("detector_mode", "")) == "adaptive_context" and "spectra_for_persistence" in params:
            peaks = add_temporal_persistence(
                peaks=peaks,
                wl=wl,
                spectra=params["spectra_for_persistence"],
                frame=frame,
                smooth_window=int(params["smooth_window"]),
                smooth_poly=int(params["smooth_poly"]),
                min_distance_px=int(params["min_distance_px"]),
                persistence_window=int(params.get("persistence_window", 2)),
                persistence_tol_nm=float(params.get("persistence_tol_nm", 0.35)),
                persistence_min_snr=float(params.get("persistence_min_snr", 2.5)),
            )

        ff = final_ts[pd.to_numeric(final_ts["frame"], errors="coerce").eq(frame)].copy() if not final_ts.empty and "frame" in final_ts.columns else pd.DataFrame()
        peaks_m, missing = match_peaks_to_final(peaks, ff, float(params["match_tol_nm"]))
        peaks_m = match_peaks_to_nist(
            peaks_m,
            filter_nist_species(nist_lines, params.get("nist_species", [])),
            nist_tol_nm=float(params.get("nist_tol_nm", 0.5)),
            top_n=int(params.get("nist_top_n", 4)),
        )

        mask = np.isfinite(wl) & np.isfinite(y)
        if params["view_wl_min"] is not None:
            mask &= wl >= float(params["view_wl_min"])
        if params["view_wl_max"] is not None:
            mask &= wl <= float(params["view_wl_max"])

        xplot, yplot = downsample_xy(wl[mask], y[mask], int(params["max_plot_points_grid"]))
        fig.add_trace(go.Scatter(
            x=xplot,
            y=yplot,
            mode="lines",
            line=dict(color="black", width=0.7),
            showlegend=False,
            hoverinfo="skip",
        ), row=row, col=col)

        for _, r in peaks_m.iterrows():
            sx, sy = local_peak_segment(wl, y, float(r["lambda_peak_nm"]), float(params["draw_nm"]))
            fig.add_trace(go.Scatter(
                x=sx,
                y=sy,
                mode="lines",
                line=dict(color=STATUS_COLOR.get(str(r["status"]), "#8c8c8c"), width=3),
                showlegend=False,
                hovertemplate=f"frame {frame}<br>{r['status']}<br>λ={float(r['lambda_peak_nm']):.3f}<extra></extra>",
            ), row=row, col=col)

        for _, r in missing.iterrows():
            lam = float(r["lambda_final_nm"])
            sx, sy = local_peak_segment(wl, y, lam, float(params["draw_nm"]))
            fig.add_trace(go.Scatter(
                x=sx,
                y=sy,
                mode="lines",
                line=dict(color=STATUS_COLOR["final_without_auto_peak"], width=3, dash="dot"),
                showlegend=False,
                hovertemplate=f"frame {frame}<br>final sin match<br>λ={lam:.3f}<extra></extra>",
            ), row=row, col=col)

    fig.update_layout(
        title=f"Vista frame a frame | shot {shot} | {spectrometer} | eje λ={cal_note}",
        height=max(400, 230 * nrows),
        margin=dict(l=40, r=20, t=85, b=40),
    )
    fig.update_xaxes(title_text="λ (nm)", matches=None)
    fig.update_yaxes(title_text="I")
    return fig


def audit_frame_table(
    wl: np.ndarray,
    y: np.ndarray,
    final_ts: pd.DataFrame,
    nist_lines: pd.DataFrame,
    frame: int,
    params: Dict[str, object],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    peaks = detect_frame_peaks(
        wl=wl,
        y=y,
        wl_min=params["detect_wl_min"],
        wl_max=params["detect_wl_max"],
        smooth_window=int(params["smooth_window"]),
        smooth_poly=int(params["smooth_poly"]),
        prom_mult=float(params["prom_mult"]),
        min_distance_px=int(params["min_distance_px"]),
        max_peaks=int(params["max_peaks"]),
    )

    # Overlay opcional del pipeline anterior
    ff = final_ts[pd.to_numeric(final_ts["frame"], errors="coerce").eq(frame)].copy() if not final_ts.empty and "frame" in final_ts.columns else pd.DataFrame()
    peaks_m, missing = match_peaks_to_final(peaks, ff, float(params["match_tol_nm"]))

    # Match desde cero contra NIST
    nist_filtered = filter_nist_species(nist_lines, params.get("nist_species", []))
    peaks_m = match_peaks_to_nist(
        peaks_m,
        nist_filtered,
        nist_tol_nm=float(params.get("nist_tol_nm", 0.5)),
        top_n=int(params.get("nist_top_n", 4)),
    )

    rows = []
    for _, r in peaks_m.iterrows():
        rows.append({
            "frame": frame,
            "source": "auto_detected_peak",
            "status": r.get("status", "detected_only"),
            "peak_id": r.get("peak_id", np.nan),
            "pixel": r.get("pixel", np.nan),
            "lambda_nm": r.get("lambda_peak_nm", np.nan),
            "intensity": r.get("intensity_peak", np.nan),
            "prominence": r.get("prominence", np.nan),
            "detector_mode": r.get("detector_mode", ""),
            "auto_quality": r.get("auto_quality", ""),
            "auto_score": r.get("auto_score", np.nan),
            "auto_reason": r.get("auto_reason", ""),
            "snr_height": r.get("snr_height", np.nan),
            "snr_prominence": r.get("snr_prominence", np.nan),
            "noise_zone_score": r.get("noise_zone_score", np.nan),
            "spike_like": r.get("spike_like", np.nan),
            "spike_density": r.get("spike_density", np.nan),
            "sign_change_density": r.get("sign_change_density", np.nan),
            "width_px": r.get("width_px", np.nan),
            "width_nm": r.get("width_nm", np.nan),
            "persistence_count": r.get("persistence_count", np.nan),
            "persistence_frames": r.get("persistence_frames", ""),
            "matched_nist": r.get("matched_nist", False),
            "nist_best_ion": r.get("nist_best_ion", ""),
            "nist_best_species": r.get("nist_best_species", ""),
            "nist_best_lambda_nm": r.get("nist_best_lambda_nm", np.nan),
            "nist_best_delta_nm": r.get("nist_best_delta_nm", np.nan),
            "nist_candidates": r.get("nist_candidates", ""),
            "matched_final_pipeline": r.get("matched_final", False),
            "matched_lambda_final_nm": r.get("matched_lambda_final_nm", np.nan),
            "matched_delta_final_nm": r.get("matched_delta_nm", np.nan),
            "matched_line_id": r.get("matched_line_id", ""),
            "label": r.get("label", ""),
        })

    for _, r in missing.iterrows():
        rows.append({
            "frame": frame,
            "source": "final_timeseries_without_auto_match",
            "status": "final_without_auto_peak",
            "peak_id": np.nan,
            "pixel": np.nan,
            "lambda_nm": r.get("lambda_final_nm", np.nan),
            "intensity": np.nan,
            "prominence": np.nan,
            "matched_nist": False,
            "nist_best_ion": "",
            "nist_best_species": "",
            "nist_best_lambda_nm": np.nan,
            "nist_best_delta_nm": np.nan,
            "nist_candidates": "",
            "matched_final_pipeline": True,
            "matched_lambda_final_nm": r.get("lambda_final_nm", np.nan),
            "matched_delta_final_nm": np.nan,
            "matched_line_id": str(r.get("line_id", "")),
            "label": str(r.get("final_label", "")),
        })

    audit = pd.DataFrame(rows)
    return peaks_m, missing, audit


def build_range_audit(
    wl: np.ndarray,
    spectra: np.ndarray,
    final_ts: pd.DataFrame,
    nist_lines: pd.DataFrame,
    frames: List[int],
    params: Dict[str, object],
) -> pd.DataFrame:
    parts = []
    for frame in frames:
        y = spectra[frame].astype(float)
        _, _, audit = audit_frame_table(wl, y, final_ts, nist_lines, frame, params)
        if not audit.empty:
            parts.append(audit)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True, sort=False)



# -----------------------------
# Streamlit app
# -----------------------------

def init_page():
    st.set_page_config(
        page_title="GOLEM Step 0 Peak Viewer",
        page_icon="📈",
        layout="wide",
    )
    st.title("GOLEM Step 0 Peak Viewer — VERSIÓN v17 debug + sidebands adaptativos")
    st.caption("VERSIÓN v17: invalida caché por mtime y audita baseline sideband adaptativo; muestra cuántos puntos laterales usó.")


def sidebar_paths(root: Path) -> Tuple[Path, Path, Path, Path, Path, Path]:
    st.sidebar.header("Carpetas y archivos")

    data_dir = Path(st.sidebar.text_input("Carpeta data", value=str(root / "data")))
    outputs_dir = Path(st.sidebar.text_input("Carpeta outputs", value=str(root / "outputs")))
    cal_path = Path(st.sidebar.text_input("CSV calibración", value=str(root / "custom_calibration_from_uploaded_coeffs.csv")))
    nist_path = Path(st.sidebar.text_input("CSV NIST", value=str(root / "nist_spectral_lines.csv")))
    auto_csv_path = Path(st.sidebar.text_input("CSV corrida automática", value=str(root / "outputs" / "auto_peak_detection_v1" / "all_auto_detected_peaks.csv")))
    export_dir = Path(st.sidebar.text_input("Carpeta export", value=str(root / "viewer_outputs")))

    return data_dir, outputs_dir, cal_path, nist_path, auto_csv_path, export_dir


def sidebar_controls(
    data_dir: Path,
    outputs_dir: Path,
    cal_path: Path,
    root: Path,
) -> Dict[str, object]:
    st.sidebar.header("Selección")

    shots = list_shots(data_dir)
    if not shots:
        st.sidebar.error(f"No encontré carpetas shot_* en {safe_path_text(data_dir)}")
        st.stop()

    shot = st.sidebar.selectbox("Shot", shots, index=0)
    available_specs = []
    for spec in SPECTROMETERS:
        if find_h5_path(root, data_dir, shot, spec) is not None:
            available_specs.append(spec)

    if not available_specs:
        st.sidebar.error(f"No encontré H5 para shot {shot}. Revisa data/shot_{shot}/spectrometers/")
        st.stop()

    spectrometer = st.sidebar.selectbox("Espectrómetro", available_specs, index=0)

    h5_path = find_h5_path(root, data_dir, shot, spectrometer)
    wl_h5, spectra = read_h5_cached(str(h5_path))
    n_frames = spectra.shape[0]

    frame = st.sidebar.slider("Frame", min_value=0, max_value=max(0, n_frames - 1), value=min(7, n_frames - 1), step=1)

    st.sidebar.header("Rango λ")
    wl_min_default = float(np.nanmin(wl_h5))
    wl_max_default = float(np.nanmax(wl_h5))
    view_wl_min = st.sidebar.number_input("λ min vista (opcional)", value=float(wl_min_default), format="%.4f")
    view_wl_max = st.sidebar.number_input("λ max vista (opcional)", value=float(wl_max_default), format="%.4f")
    use_full_wl = st.sidebar.checkbox("Usar rango completo", value=True)
    if use_full_wl:
        view_wl_min = None
        view_wl_max = None

    st.sidebar.header("Detección de peaks")
    detector_mode = st.sidebar.selectbox(
        "🔥 Modo detector",
        ["adaptive_context", "simple_prominence"],
        index=0,
        help="adaptive_context evalúa contexto local, spikes, ancho y persistencia; simple_prominence es el método antiguo con prom_mult fijo."
    )
    st.sidebar.caption(f"Detector activo ahora: {detector_mode}")
    prom_mult = st.sidebar.slider("prom_mult fijo/simple", min_value=0.2, max_value=20.0, value=6.0, step=0.1)
    min_distance_px = st.sidebar.slider("distancia mínima [px]", min_value=1, max_value=50, value=5, step=1)
    smooth_window = st.sidebar.slider("savgol window", min_value=3, max_value=101, value=9, step=2)
    smooth_poly = st.sidebar.slider("savgol poly", min_value=1, max_value=5, value=2, step=1)
    max_peaks = st.sidebar.slider("máx. peaks/frame", min_value=5, max_value=300, value=80, step=5)

    with st.sidebar.expander("Parámetros detector adaptativo", expanded=False):
        adaptive_min_snr_clean = st.slider("SNR mín. zona limpia", min_value=1.0, max_value=15.0, value=3.5, step=0.25)
        adaptive_min_snr_noisy = st.slider("SNR mín. zona ruidosa", min_value=2.0, max_value=30.0, value=7.0, step=0.5)
        max_noise_zone_score = st.slider("máx. noise_zone_score limpio", min_value=0.5, max_value=8.0, value=2.8, step=0.1)
        local_window_px = st.slider("ventana contexto local [px]", min_value=21, max_value=401, value=81, step=10)
        spike_density_window_px = st.slider("ventana densidad spikes [px]", min_value=21, max_value=501, value=101, step=10)
        spike_width_px = st.slider("ancho spike [px]", min_value=1, max_value=8, value=2, step=1)
        min_width_px = st.slider("ancho mínimo peak [px]", min_value=1, max_value=20, value=2, step=1)
        max_width_px = st.slider("ancho máximo peak [px]", min_value=5, max_value=300, value=80, step=5)
        show_noise_candidates = st.checkbox("mostrar candidatos probablemente ruido", value=False)
        persistence_window = st.slider("persistencia ±frames", min_value=0, max_value=8, value=2, step=1)
        persistence_tol_nm = st.number_input("tolerancia persistencia [nm]", value=0.35, min_value=0.001, max_value=10.0, step=0.05, format="%.4f")
        persistence_min_snr = st.slider("SNR mín. persistencia", min_value=0.5, max_value=15.0, value=2.5, step=0.25)
    match_tol_nm = st.sidebar.number_input("tolerancia match pipeline anterior [nm]", value=0.35, min_value=0.001, max_value=10.0, step=0.05, format="%.4f")
    nist_tol_nm = st.sidebar.number_input("tolerancia match NIST [nm]", value=0.50, min_value=0.001, max_value=10.0, step=0.05, format="%.4f")
    nist_species_text = st.sidebar.text_input("Especies NIST a considerar", value="H He O N C Fe Mo")
    nist_top_n = st.sidebar.slider("máx. candidatos NIST por peak", min_value=1, max_value=10, value=4, step=1)
    draw_nm = st.sidebar.number_input("ancho coloreado peak [nm]", value=0.18, min_value=0.001, max_value=20.0, step=0.05, format="%.4f")

    st.sidebar.header("Calidad / visual")
    quality = st.sidebar.multiselect("quality final permitida", ["good", "uncertain", "bad", "unknown"], default=["good", "uncertain"])
    show_labels = st.sidebar.checkbox("Mostrar etiquetas en gráfico principal", value=False)
    max_plot_points = st.sidebar.number_input("máx. puntos plot principal", value=6000, min_value=500, max_value=100000, step=500)

    st.sidebar.header("Auditoría corrida automática")
    overlay_mode = st.sidebar.selectbox(
        "Qué mostrar en el frame actual",
        ["auto_csv + detector_actual", "solo_auto_csv", "solo_detector_actual"],
        index=0,
        help="auto_csv muestra lo que decidió el script automático. detector_actual recalcula con los parámetros que mueves en esta página."
    )
    show_auto_roi = st.sidebar.checkbox("Mostrar ROI del CSV automático", value=True)
    show_auto_labels = st.sidebar.checkbox("Etiquetas CSV automático", value=False)

    st.sidebar.header("Grilla frames")
    grid_start = st.sidebar.number_input("frame inicio grilla", value=0, min_value=0, max_value=max(0, n_frames - 1), step=1)
    grid_end = st.sidebar.number_input("frame fin grilla", value=min(20, n_frames - 1), min_value=0, max_value=max(0, n_frames - 1), step=1)
    grid_ncols = st.sidebar.slider("columnas grilla", min_value=1, max_value=5, value=3, step=1)
    max_plot_points_grid = st.sidebar.number_input("máx. puntos grilla", value=1500, min_value=300, max_value=20000, step=100)

    params = {
        "shot": shot,
        "spectrometer": spectrometer,
        "h5_path": h5_path,
        "spectra": spectra,
        "wl_h5": wl_h5,
        "n_frames": n_frames,
        "frame": frame,
        "view_wl_min": view_wl_min,
        "view_wl_max": view_wl_max,
        "detect_wl_min": view_wl_min,
        "detect_wl_max": view_wl_max,
        "detector_mode": detector_mode,
        "prom_mult": prom_mult,
        "min_distance_px": min_distance_px,
        "smooth_window": smooth_window,
        "smooth_poly": smooth_poly,
        "max_peaks": max_peaks,
        "adaptive_min_snr_clean": adaptive_min_snr_clean,
        "adaptive_min_snr_noisy": adaptive_min_snr_noisy,
        "max_noise_zone_score": max_noise_zone_score,
        "local_window_px": local_window_px,
        "spike_density_window_px": spike_density_window_px,
        "spike_width_px": spike_width_px,
        "min_width_px": min_width_px,
        "max_width_px": max_width_px,
        "show_noise_candidates": show_noise_candidates,
        "persistence_window": persistence_window,
        "persistence_tol_nm": persistence_tol_nm,
        "persistence_min_snr": persistence_min_snr,
        "match_tol_nm": match_tol_nm,
        "nist_tol_nm": nist_tol_nm,
        "nist_species": [s.strip() for s in nist_species_text.replace(",", " ").split() if s.strip()],
        "nist_top_n": nist_top_n,
        "draw_nm": draw_nm,
        "quality": quality,
        "show_labels": show_labels,
        "max_plot_points": max_plot_points,
        "overlay_mode": overlay_mode,
        "show_auto_roi": show_auto_roi,
        "show_auto_labels": show_auto_labels,
        "grid_start": int(grid_start),
        "grid_end": int(grid_end),
        "grid_ncols": grid_ncols,
        "max_plot_points_grid": max_plot_points_grid,
    }
    return params


def main():
    init_page()
    root = get_root()

    data_dir, outputs_dir, cal_path, nist_path, auto_csv_path, export_dir = sidebar_paths(root)
    ensure_dir(export_dir)
    ensure_dir(export_dir / "audit_tables")
    ensure_dir(export_dir / "exported_figures")

    if not cal_path.exists():
        st.error(f"No encontré el archivo de calibración: {safe_path_text(cal_path)}")
        st.stop()

    if not nist_path.exists():
        st.error(f"No encontré el CSV NIST: {safe_path_text(nist_path)}")
        st.stop()

    try:
        params = sidebar_controls(data_dir, outputs_dir, cal_path, root)
    except Exception as exc:
        st.error(f"Error cargando datos iniciales: {exc}")
        st.code(traceback.format_exc())
        st.stop()

    shot = int(params["shot"])
    spectrometer = str(params["spectrometer"])
    frame = int(params["frame"])
    spectra = params["spectra"]
    params["spectra_for_persistence"] = spectra
    wl_h5 = params["wl_h5"]
    h5_path = params["h5_path"]

    # Calibración
    cal_df = read_calibration_cached(str(cal_path))
    wl, cal_note = apply_custom_calibration(wl_h5, spectrometer, cal_df)

    # NIST: este es el match principal del Paso 0 desde cero
    nist_raw = read_nist_cached(str(nist_path))
    nist_lines = prepare_nist_lines(nist_raw)
    if nist_lines.empty:
        st.warning("El CSV NIST se cargó, pero no pude normalizar columnas de lambda/ion. Revisa nombres de columnas.")

    # CSV automático del detector base: se usa para auditar la corrida por defecto
    if auto_csv_path.exists():
        auto_csv_df = read_generic_csv_cached(str(auto_csv_path), file_mtime_token(auto_csv_path))
    else:
        auto_csv_df = pd.DataFrame()

    # Timeseries final: solo overlay opcional para comparar contra el pipeline anterior
    ts_path = find_timeseries_path(root, outputs_dir, shot)
    if ts_path is not None and ts_path.exists():
        ts_raw = read_timeseries_cached(str(ts_path))
        final_ts = prepare_final_timeseries(ts_raw, shot, spectrometer, params["quality"])
    else:
        ts_raw = pd.DataFrame()
        final_ts = pd.DataFrame()

    # Header info
    colA, colB, colC, colD = st.columns(4)
    colA.metric("Shot", shot)
    colB.metric("Espectrómetro", spectrometer)
    colC.metric("Frames", spectra.shape[0])
    colD.metric("Píxeles", spectra.shape[1])

    st.info(f"Detector activo: `{params.get('detector_mode', 'NO DEFINIDO')}`. Si no aparece 'adaptive_context', revisa que estés ejecutando la versión v6.1.")

    st.write(f"**H5:** `{safe_path_text(h5_path)}`")
    st.write(f"**Calibración:** `{safe_path_text(cal_path)}` → `{cal_note}`")
    st.write(f"**NIST:** `{safe_path_text(nist_path)}` — líneas normalizadas: `{len(nist_lines)}`")
    if not auto_csv_df.empty:
        st.write(f"**CSV corrida automática:** `{safe_path_text(auto_csv_path)}` — filas: `{len(auto_csv_df)}` — mtime: `{file_mtime_token(auto_csv_path):.0f}`")
        diag_cols = [c for c in ["baseline_method", "roi_method", "baseline_poly_c0", "baseline_poly_c1", "baseline_poly_degree", "baseline_sideband_n", "baseline_sideband_left_n", "baseline_sideband_right_n", "baseline_sideband_nm_used"] if c in auto_csv_df.columns]
        if diag_cols:
            diag_sample = auto_csv_df[diag_cols].head(3).copy()
            st.caption("Diagnóstico CSV automático: en v13 deberías ver baseline_method=sideband_poly_deg1_adaptive o sideband_anchor_line, y baseline_sideband_n mayor que 2.")
            st.dataframe(diag_sample, use_container_width=True, height=120)
        else:
            st.warning("El CSV cargado no tiene columnas baseline_method/roi_method/baseline_poly*. Probablemente estás leyendo un CSV viejo.")
    else:
        st.warning(f"No encontré o está vacío el CSV de corrida automática: `{safe_path_text(auto_csv_path)}`. La página igual puede recalcular con parámetros actuales.")
    if ts_path:
        st.write(f"**Timeseries final anterior, solo overlay:** `{safe_path_text(ts_path)}`")
    else:
        st.info("No encontré spectral_lines_timeseries.csv para este shot. No importa: el match principal ahora se hace contra NIST.")

    tab1, tab2, tab3, tab4 = st.tabs(["1) Frame actual", "2) Grilla 0–20", "3) Peak a peak / ajuste adaptativo", "4) Integración CSV automático"])

    with tab1:
        st.subheader("Frame actual: CSV automático + detector recalculado")

        y = spectra[frame].astype(float)

        auto_rows_frame = filter_auto_csv_rows(auto_csv_df, shot, spectrometer, frame)
        overlay_mode = str(params.get("overlay_mode", "auto_csv + detector_actual"))

        # detector_actual = lo que recalcula la página con los parámetros de la barra lateral
        if overlay_mode in ["auto_csv + detector_actual", "solo_detector_actual"]:
            peaks_m, missing, audit = audit_frame_table(wl, y, final_ts, nist_lines, frame, params)
        else:
            peaks_m, missing, audit = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

        fig = make_frame_figure(
            wl=wl,
            y=y,
            peaks_matched=peaks_m,
            missing_final=missing,
            shot=shot,
            spectrometer=spectrometer,
            frame=frame,
            cal_note=cal_note,
            wl_min_view=params["view_wl_min"],
            wl_max_view=params["view_wl_max"],
            draw_nm=float(params["draw_nm"]),
            max_plot_points=int(params["max_plot_points"]),
            show_labels=bool(params["show_labels"]),
        )

        if overlay_mode in ["auto_csv + detector_actual", "solo_auto_csv"]:
            fig = add_auto_csv_overlay(
                fig=fig,
                wl=wl,
                y=y,
                auto_rows=auto_rows_frame,
                draw_nm=float(params["draw_nm"]),
                show_roi=bool(params.get("show_auto_roi", True)),
                show_labels=bool(params.get("show_auto_labels", False)),
            )

        st.plotly_chart(fig, use_container_width=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("CSV auto peaks", len(auto_rows_frame))
        c2.metric("detector actual peaks", len(peaks_m))
        c3.metric("CSV auto accepted/uncertain", int(auto_rows_frame["auto_quality"].isin(["accepted", "uncertain"]).sum()) if (not auto_rows_frame.empty and "auto_quality" in auto_rows_frame.columns) else 0)
        c4.metric("detector actual NIST", int(peaks_m["matched_nist"].sum()) if (not peaks_m.empty and "matched_nist" in peaks_m.columns) else 0)

        st.markdown("### CSV automático en este frame")
        if auto_rows_frame.empty:
            st.info("No hay filas del CSV automático para este shot/espectrómetro/frame.")
        else:
            qvals = sorted(auto_rows_frame["auto_quality"].dropna().astype(str).unique().tolist()) if "auto_quality" in auto_rows_frame.columns else []
            default_q = [q for q in qvals if q in ["accepted", "uncertain", "weak_candidate"]]
            qsel = st.multiselect("Filtrar auto_quality CSV", qvals, default=default_q if default_q else qvals, key="csv_auto_quality_filter")
            auto_view = auto_rows_frame.copy()
            if qsel and "auto_quality" in auto_view.columns:
                auto_view = auto_view[auto_view["auto_quality"].astype(str).isin(qsel)]
            cols_first = [
                "auto_quality", "auto_status", "nist_match_status", "lambda_peak_nm", "fit_mu_nm",
                "area_positive", "snr_prominence", "noise_zone_score", "spike_like",
                "width_px", "width_nm", "persistence_count", "nist_involved_species",
                "nist_involved_families", "auto_reason", "roi_min_nm", "roi_max_nm"
            ]
            cols = [c for c in cols_first if c in auto_view.columns] + [c for c in auto_view.columns if c not in cols_first]
            st.dataframe(auto_view[cols], use_container_width=True, height=280)
            st.download_button(
                "Descargar CSV automático filtrado del frame",
                data=auto_view.to_csv(index=False).encode("utf-8"),
                file_name=f"shot_{shot}_{spectrometer}_frame_{frame}_auto_csv_filtered.csv",
                mime="text/csv",
            )

        st.markdown("### Detector recalculado con parámetros actuales")
        if audit.empty:
            st.info("No se recalculó o no hay peaks con los parámetros actuales.")
        else:
            status_filter = st.multiselect(
                "Filtrar status detector actual",
                sorted(audit["status"].dropna().astype(str).unique().tolist()),
                default=sorted(audit["status"].dropna().astype(str).unique().tolist()),
                key="status_filter_frame",
            )
            audit_view = audit[audit["status"].astype(str).isin(status_filter)].copy()
            st.dataframe(audit_view, use_container_width=True, height=280)

            csv_bytes = audit_view.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Descargar CSV detector actual frame",
                data=csv_bytes,
                file_name=f"shot_{shot}_{spectrometer}_frame_{frame}_detector_actual.csv",
                mime="text/csv",
            )

    with tab2:
        st.subheader("Grilla frame a frame")
        a = min(int(params["grid_start"]), int(params["grid_end"]))
        b = max(int(params["grid_start"]), int(params["grid_end"]))
        b = min(b, spectra.shape[0] - 1)
        frames = list(range(a, b + 1))

        if len(frames) > 30:
            st.warning("La grilla tiene más de 30 frames. Puede ir lento. Reduce el rango si tu PC se queda sin memoria.")

        if st.button("Generar/actualizar grilla", type="primary"):
            with st.spinner("Construyendo grilla..."):
                grid_fig = make_frame_grid_figure(
                    wl=wl,
                    spectra=spectra,
                    frames=frames,
                    final_ts=final_ts,
                    nist_lines=nist_lines,
                    params=params,
                    shot=shot,
                    spectrometer=spectrometer,
                    cal_note=cal_note,
                )
                st.plotly_chart(grid_fig, use_container_width=True)

                range_audit = build_range_audit(wl, spectra, final_ts, nist_lines, frames, params)
                st.markdown("### Tabla de auditoría del rango")
                st.dataframe(range_audit, use_container_width=True, height=350)

                st.download_button(
                    "Descargar CSV auditoría del rango",
                    data=range_audit.to_csv(index=False).encode("utf-8"),
                    file_name=f"shot_{shot}_{spectrometer}_frames_{a}_{b}_audit.csv",
                    mime="text/csv",
                )
        else:
            st.info("Presiona el botón para generar la grilla. Esto evita recalcular en cada cambio de control.")

    with tab3:
        st.subheader("Peak a peak / ajuste adaptativo + integración ROI")
        st.info(
            "Aquí se audita un peak individual. El modelo de ajuste ayuda a localizar el centro/FWHM; "
            "el área recomendada para comparar intensidades es area_positive con ROI adaptativa y baseline local."
        )

        y = spectra[frame].astype(float)
        peaks_m, missing, audit = audit_frame_table(wl, y, final_ts, nist_lines, frame, params)

        if peaks_m.empty:
            st.info("No hay peaks detectados automáticamente en este frame con los parámetros actuales.")
        else:
            peak_options = []
            for _, r in peaks_m.iterrows():
                peak_options.append(
                    f"peak {int(r['peak_id'])} | λ={float(r['lambda_peak_nm']):.4f} nm | {r['status']} | prom={float(r['prominence']):.3g}"
                )

            selected = st.selectbox("Peak detectado", peak_options, index=0)
            idx = peak_options.index(selected)
            peak_row = peaks_m.iloc[idx]
            center = float(peak_row["lambda_peak_nm"])

            cfit1, cfit2 = st.columns(2)
            with cfit1:
                fit_window = st.slider("Ventana ajuste [nm]", min_value=0.02, max_value=8.0, value=0.55, step=0.01)
                fit_model_choice = st.selectbox(
                    "Modelo de ajuste",
                    ["auto_adaptativo", "gaussian", "lorentzian", "pseudo_voigt", "parabolic", "direct_integral"],
                    index=0,
                    help="auto_adaptativo elige entre gaussiana, lorentziana, pseudo-Voigt, parábola o integración directa."
                )
            with cfit2:
                roi_method = st.selectbox(
                    "Método ROI integración",
                    ["threshold_prominence", "fwhm_scaled", "local_minima", "fixed_window"],
                    index=0,
                    help="threshold_prominence expande desde el máximo hasta volver cerca del baseline; fwhm_scaled usa el FWHM del fit; local_minima busca valles; fixed_window usa una ventana fija."
                )
                baseline_method = st.selectbox(
                    "Baseline para integración",
                    ["linear_edges", "median_edges", "percentile_10", "min_local"],
                    index=0,
                    help="linear_edges usa una línea entre los bordes de la ROI; median_edges usa una constante de bordes; percentile_10 usa el percentil 10 local."
                )

            croi1, croi2, croi3, croi4 = st.columns(4)
            with croi1:
                fixed_half_width_nm = st.number_input("ROI half-width fijo [nm]", value=0.35, min_value=0.001, max_value=20.0, step=0.05, format="%.4f")
            with croi2:
                max_half_width_nm = st.number_input("ROI half-width máx [nm]", value=1.50, min_value=0.01, max_value=50.0, step=0.05, format="%.4f")
            with croi3:
                threshold_fraction = st.slider("fracción umbral ROI", min_value=0.01, max_value=0.80, value=0.12, step=0.01)
            with croi4:
                fwhm_scale = st.slider("escala FWHM ROI", min_value=0.5, max_value=8.0, value=2.5, step=0.1)

            fit = fit_peak_selected_model(wl, y, center, fit_window, fit_model_choice)
            integ = integrate_peak_adaptive(
                wl=wl,
                y=y,
                center_nm=center,
                fit=fit,
                roi_method=roi_method,
                baseline_method=baseline_method,
                fixed_half_width_nm=float(fixed_half_width_nm),
                max_half_width_nm=float(max_half_width_nm),
                threshold_fraction=float(threshold_fraction),
                fwhm_scale=float(fwhm_scale),
            )

            # Plot zoom
            zoom_half_width = max(float(fit_window), float(integ.get("roi_max_nm", center) - center), float(center - integ.get("roi_min_nm", center)), 0.1)
            idx_win = np.where(
                np.isfinite(wl)
                & np.isfinite(y)
                & (wl >= center - zoom_half_width)
                & (wl <= center + zoom_half_width)
            )[0]

            figz = go.Figure()
            figz.add_trace(go.Scatter(
                x=wl[idx_win],
                y=y[idx_win],
                mode="lines+markers",
                name="datos",
                line=dict(color="black", width=1),
                marker=dict(size=4),
            ))
            figz.add_vline(x=center, line=dict(color="red", width=1, dash="dot"), annotation_text="centro detectado")

            if fit.get("y_fit") is not None:
                figz.add_trace(go.Scatter(
                    x=fit["x_fit"],
                    y=fit["y_fit"],
                    mode="lines",
                    name=f"{fit.get('fit_model', 'fit')} fit",
                    line=dict(color="#1f77b4", width=2),
                ))
                if np.isfinite(fit.get("fit_mu_nm", np.nan)):
                    figz.add_vline(
                        x=float(fit["fit_mu_nm"]),
                        line=dict(color="#1f77b4", width=1, dash="dash"),
                        annotation_text=f"μ {fit.get('fit_model', 'fit')}"
                    )

            if integ.get("integration_ok"):
                xroi = integ["x_roi"]
                yroi = integ["y_roi"]
                broi = integ["baseline_roi"]

                # shaded integration area
                figz.add_trace(go.Scatter(
                    x=np.concatenate([xroi, xroi[::-1]]),
                    y=np.concatenate([yroi, broi[::-1]]),
                    fill="toself",
                    fillcolor="rgba(44, 160, 44, 0.22)",
                    line=dict(color="rgba(44, 160, 44, 0)"),
                    name="área integrada",
                    hoverinfo="skip",
                ))
                figz.add_trace(go.Scatter(
                    x=xroi,
                    y=broi,
                    mode="lines",
                    name=f"baseline {baseline_method}",
                    line=dict(color="#2ca02c", width=2, dash="dash"),
                ))
                figz.add_vline(x=float(integ["roi_min_nm"]), line=dict(color="#2ca02c", width=1, dash="dot"), annotation_text="ROI min")
                figz.add_vline(x=float(integ["roi_max_nm"]), line=dict(color="#2ca02c", width=1, dash="dot"), annotation_text="ROI max")
                figz.add_vline(x=float(integ["centroid_area_nm"]), line=dict(color="#9467bd", width=1, dash="dash"), annotation_text="centro área")

            figz.update_layout(
                title=f"Zoom peak | shot {shot} | {spectrometer} | frame {frame}",
                xaxis_title="Longitud de onda (nm)",
                yaxis_title="Intensidad (u.a.)",
                height=560,
                margin=dict(l=60, r=20, t=75, b=55),
            )
            st.plotly_chart(figz, use_container_width=True)

            fit_summary = {
                "fit_ok": fit.get("fit_ok"),
                "fit_reason": fit.get("fit_reason"),
                "selected_fit_model_option": fit_model_choice,
                "fit_model": fit.get("fit_model"),
                "lambda_detected_nm": center,
                "fit_mu_nm": fit.get("fit_mu_nm"),
                "fit_amp": fit.get("fit_amp"),
                "fit_sigma_nm": fit.get("fit_sigma_nm"),
                "fit_fwhm_nm": fit.get("fit_fwhm_nm"),
                "fit_area_model": fit.get("fit_area"),
                "area_direct_window_from_fit": fit.get("area_direct_window"),
                "center_direct_centroid_nm_from_fit": fit.get("center_direct_centroid_nm"),
                "fit_rmse": fit.get("fit_rmse"),
                "fit_aic": fit.get("fit_aic"),
                "fit_eta": fit.get("fit_eta"),
                "roi_method": roi_method,
                "baseline_method": baseline_method,
                "integration_ok": integ.get("integration_ok"),
                "integration_reason": integ.get("integration_reason"),
                "roi_min_nm": integ.get("roi_min_nm"),
                "roi_max_nm": integ.get("roi_max_nm"),
                "n_points_roi": integ.get("n_points_roi"),
                "area_signed": integ.get("area_signed"),
                "area_positive": integ.get("area_positive"),
                "centroid_area_nm": integ.get("centroid_area_nm"),
                "height_above_baseline": integ.get("height_above_baseline"),
                "baseline_at_peak": integ.get("baseline_at_peak"),
                "adaptive_note": "Para comparación de intensidades/fracciones usa preferentemente area_positive con el mismo método ROI/baseline para todos.",
                "status": peak_row.get("status"),
                "label": peak_row.get("label"),
                "matched_lambda_final_nm": peak_row.get("matched_lambda_final_nm"),
                "matched_delta_nm": peak_row.get("matched_delta_nm"),
                "matched_line_id": peak_row.get("matched_line_id"),
                "matched_nist": peak_row.get("matched_nist"),
                "nist_best_ion": peak_row.get("nist_best_ion"),
                "nist_best_lambda_nm": peak_row.get("nist_best_lambda_nm"),
                "nist_best_delta_nm": peak_row.get("nist_best_delta_nm"),
                "nist_candidates": peak_row.get("nist_candidates"),
            }

            st.markdown("### Resultado del ajuste e integración")
            st.json(make_json_safe(fit_summary))

            # Export table row
            export_row = pd.DataFrame([make_json_safe(fit_summary)])
            st.download_button(
                "Descargar CSV ajuste + integración peak",
                data=export_row.to_csv(index=False).encode("utf-8"),
                file_name=f"shot_{shot}_{spectrometer}_frame_{frame}_peak_{int(peak_row['peak_id'])}_fit_integration.csv",
                mime="text/csv",
            )

            st.download_button(
                "Descargar JSON ajuste + integración peak",
                data=json.dumps(make_json_safe(fit_summary), ensure_ascii=False, indent=2).encode("utf-8"),
                file_name=f"shot_{shot}_{spectrometer}_frame_{frame}_peak_{int(peak_row['peak_id'])}_fit_integration.json",
                mime="application/json",
            )

        st.markdown("### Líneas finales sin match automático")
        if missing.empty:
            st.success("No hay líneas finales sin match automático para este frame.")
        else:
            st.dataframe(missing, use_container_width=True, height=250)



    with tab4:
        st.subheader("Integración de todos los peaks seleccionados en el frame")
        st.info(
            "Esta pestaña usa el CSV automático cargado. Si en un frame hay 5 peaks seleccionados, "
            "aquí se grafica la ROI/baseline/área para cada uno. No es un solo peak."
        )

        y = spectra[frame].astype(float)
        auto_rows_frame = filter_auto_csv_rows(auto_csv_df, shot, spectrometer, frame)

        if auto_rows_frame.empty:
            st.warning("No hay peaks del CSV automático para este shot/espectrómetro/frame.")
        else:
            qvals = sorted(auto_rows_frame["auto_quality"].dropna().astype(str).unique().tolist()) if "auto_quality" in auto_rows_frame.columns else []
            default_q = [q for q in qvals if q in ["accepted", "uncertain", "weak_candidate"]]
            csel1, csel2, csel3 = st.columns(3)
            with csel1:
                qsel_int = st.multiselect(
                    "Calidades a integrar",
                    qvals,
                    default=default_q if default_q else qvals,
                    key="integration_q_filter",
                )
            with csel2:
                nmax_int = st.number_input("máx. peaks en grilla", value=12, min_value=1, max_value=60, step=1)
            with csel3:
                ncols_int = st.slider("columnas", min_value=1, max_value=4, value=2, step=1)

            rows_int = auto_rows_frame.copy()
            if qsel_int and "auto_quality" in rows_int.columns:
                rows_int = rows_int[rows_int["auto_quality"].astype(str).isin(qsel_int)].copy()

            st.write(f"Peaks del CSV en este frame: `{len(auto_rows_frame)}` | Peaks mostrados/integrados: `{min(len(rows_int), int(nmax_int))}`")

            fig_int = make_csv_integration_grid(
                wl=wl,
                y=y,
                auto_rows=rows_int,
                shot=shot,
                spectrometer=spectrometer,
                frame=frame,
                max_peaks=int(nmax_int),
                zoom_pad_nm=0.20,
                ncols=int(ncols_int),
            )
            st.plotly_chart(fig_int, use_container_width=True)

            cols_first = [
                "auto_quality", "auto_status", "nist_match_status", "lambda_peak_nm", "fit_mu_nm",
                "roi_min_nm", "roi_max_nm", "area_positive", "area_signed",
                "baseline_method", "roi_method", "baseline_poly_degree", "baseline_sideband_n",
                "snr_prominence", "noise_zone_score", "width_px", "persistence_count",
                "nist_involved_species", "nist_involved_families", "rescue_note", "auto_reason"
            ]
            cols = [c for c in cols_first if c in rows_int.columns] + [c for c in rows_int.columns if c not in cols_first]
            st.dataframe(rows_int[cols], use_container_width=True, height=320)

            st.download_button(
                "Descargar CSV de peaks integrados mostrados",
                data=rows_int[cols].to_csv(index=False).encode("utf-8"),
                file_name=f"shot_{shot}_{spectrometer}_frame_{frame}_integration_audit.csv",
                mime="text/csv",
            )



if __name__ == "__main__":
    main()
