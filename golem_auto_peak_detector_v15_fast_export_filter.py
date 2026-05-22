#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
golem_auto_peak_detector_v1.py

Detector automático robusto de peaks espectrales GOLEM.

Idea:
- Este NO es un visualizador manual.
- Este es el código que debería correr por defecto para un shot nuevo.
- El visualizador sirve después para auditar lo que este código decidió.

Flujo automático:
1. Carga H5 de cada shot/espectrómetro.
2. Aplica calibración propia λ(pixel).
3. Detecta candidatos con umbral local adaptativo.
4. Evalúa contexto local:
   - ruido local
   - altura sobre baseline
   - prominencia local
   - ancho en px/nm
   - densidad de spikes
   - rugosidad
5. Evalúa persistencia temporal en frames vecinos.
6. Ajusta peak con modelo adaptativo:
   - gaussiana
   - lorentziana
   - pseudo-Voigt
   - parábola
   - integración directa
7. Integra área con ROI adaptativa + baseline local.
8. Matchea contra NIST.
9. Clasifica:
   - accepted
   - uncertain
   - weak_candidate
   - likely_noise
   - rejected
   - blend_candidate
   - pure_line_candidate
10. Exporta CSVs auditables.

Ejemplo:
python golem_auto_peak_detector_v1.py ^
  --shots 46484 46638 ^
  --spectrometers IRVISUV VIS UV IR Halpha ^
  --base_dir "C:\Users\LabDoc\Documents\golem_step0_viewer" ^
  --custom_calibration "custom_calibration_from_uploaded_coeffs.csv" ^
  --nist "nist_spectral_lines.csv" ^
  --frames 0 20 ^
  --output_dir "outputs\auto_peak_detection_v1"
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd

try:
    from scipy.signal import find_peaks, savgol_filter
    from scipy.optimize import curve_fit
except Exception:
    find_peaks = None
    savgol_filter = None
    curve_fit = None


SPECTROMETERS: Dict[str, str] = {
    "Halpha": "Halpha_0.h5",
    "VIS": "VIS_0.h5",
    "UV": "UV_0.h5",
    "IR": "IR_0.h5",
    "IRVISUV": "IRVISUV_0.h5",
}

# Familias físicas para agrupar candidatos NIST.
SPECIES_TO_FAMILY = {
    "H": "gas_H",
    "He": "gas_He",
    "O": "aire_residual",
    "N": "aire_residual",
    "C": "carbono",
    "Fe": "metales",
    "Mo": "metales",
}

# Configuración inicial por espectrómetro. No es "tuning manual por frame":
# son defaults fijos y defendibles que luego se auditan.
DEFAULT_CONFIGS: Dict[str, Dict[str, float]] = {
    "IRVISUV": {
        "smooth_window": 5,
        "smooth_poly": 2,
        "min_distance_px": 5,
        "local_window_px": 101,
        "spike_density_window_px": 121,
        "spike_width_px": 1,
        "adaptive_min_snr_clean": 2.8,
        "adaptive_min_snr_noisy": 4.8,
        "max_noise_zone_score": 3.6,
        "min_width_px": 1,
        "max_width_px": 90,
        "persistence_window": 2,
        "persistence_tol_nm": 0.45,
        "persistence_min_snr": 1.8,
        "nist_tol_nm": 0.75,
        "max_peaks_per_frame": 120,
        "roi_fixed_half_width_nm": 0.35,
        "roi_max_half_width_nm": 2.0,
        "roi_threshold_fraction": 0.12,
        "roi_fwhm_scale": 2.5,
        "baseline_savgol_window": 151,
        "baseline_savgol_poly": 2,
        "roi_shape_savgol_window": 5,
        "roi_shape_savgol_poly": 2,
        "roi_extrema_threshold_fraction": 0.025,
        "roi_rise_consecutive": 4,
        "roi_min_points_from_peak": 4,
        "roi_allow_rise_after_fraction": 0.35,
        "roi_rise_min_fraction": 0.06,
        "roi_max_half_multiplier_fwhm": 8.0,
        "roi_min_half_width_nm": 0.65,
        "integration_baseline_mode": "sideband_poly",
        "integration_baseline_poly_degree": 1,
        "integration_sideband_nm": 0.80,
        "integration_guard_nm": 0.02,
        "integration_min_sideband_points": 6,
        "integration_max_sideband_nm": 4.0,
    },
    "VIS": {
        "smooth_window": 7,
        "smooth_poly": 2,
        "min_distance_px": 5,
        "local_window_px": 121,
        "spike_density_window_px": 60,
        "spike_width_px": 1,
        "adaptive_min_snr_clean": 5.5,
        "adaptive_min_snr_noisy": 5.2,
        "max_noise_zone_score": 3.3,
        "min_width_px": 1,
        "max_width_px": 90,
        "persistence_window": 2,
        "persistence_tol_nm": 0.50,
        "persistence_min_snr": 2.0,
        "nist_tol_nm": 0.70,
        "max_peaks_per_frame": 120,
        "roi_fixed_half_width_nm": 0.35,
        "roi_max_half_width_nm": 2.0,
        "roi_threshold_fraction": 0.12,
        "roi_fwhm_scale": 2.5,
        "promote_uncertain_snr": 5.0,
        "promote_uncertain_snr_persistent": 3.5,
        "baseline_savgol_window": 151,
        "baseline_savgol_poly": 2,
        "roi_shape_savgol_window": 5,
        "roi_shape_savgol_poly": 2,
        "roi_extrema_threshold_fraction": 0.025,
        "roi_rise_consecutive": 4,
        "roi_min_points_from_peak": 4,
        "roi_allow_rise_after_fraction": 0.35,
        "roi_rise_min_fraction": 0.06,
        "roi_max_half_multiplier_fwhm": 8.0,
        "roi_min_half_width_nm": 0.65,
        "integration_baseline_mode": "sideband_poly",
        "integration_baseline_poly_degree": 1,
        "integration_sideband_nm": 0.80,
        "integration_guard_nm": 0.05,
    },
    "UV": {
        "smooth_window": 5,
        "smooth_poly": 2,
        "min_distance_px": 6,
        "local_window_px": 121,
        "spike_density_window_px": 151,
        "spike_width_px": 2,
        "adaptive_min_snr_clean": 3.5,
        "adaptive_min_snr_noisy": 8.0,
        "max_noise_zone_score": 2.4,
        "min_width_px": 2,
        "max_width_px": 100,
        "persistence_window": 2,
        "persistence_tol_nm": 0.45,
        "persistence_min_snr": 2.8,
        "nist_tol_nm": 0.70,
        "max_peaks_per_frame": 100,
        "roi_fixed_half_width_nm": 0.35,
        "roi_max_half_width_nm": 2.0,
        "roi_threshold_fraction": 0.14,
        "roi_fwhm_scale": 2.5,
    },
    "IR": {
        "smooth_window": 7,
        "smooth_poly": 2,
        "min_distance_px": 5,
        "local_window_px": 101,
        "spike_density_window_px": 121,
        "spike_width_px": 2,
        "adaptive_min_snr_clean": 3.0,
        "adaptive_min_snr_noisy": 6.5,
        "max_noise_zone_score": 2.8,
        "min_width_px": 2,
        "max_width_px": 90,
        "persistence_window": 2,
        "persistence_tol_nm": 0.55,
        "persistence_min_snr": 2.4,
        "nist_tol_nm": 0.75,
        "max_peaks_per_frame": 100,
        "roi_fixed_half_width_nm": 0.45,
        "roi_max_half_width_nm": 2.5,
        "roi_threshold_fraction": 0.12,
        "roi_fwhm_scale": 2.5,
    },
    "Halpha": {
        "smooth_window": 7,
        "smooth_poly": 2,
        "min_distance_px": 5,
        "local_window_px": 101,
        "spike_density_window_px": 121,
        "spike_width_px": 2,
        "adaptive_min_snr_clean": 3.5,
        "adaptive_min_snr_noisy": 7.0,
        "max_noise_zone_score": 2.8,
        "min_width_px": 2,
        "max_width_px": 100,
        "persistence_window": 2,
        "persistence_tol_nm": 0.35,
        "persistence_min_snr": 2.5,
        "nist_tol_nm": 0.45,
        "max_peaks_per_frame": 80,
        "roi_fixed_half_width_nm": 0.30,
        "roi_max_half_width_nm": 1.5,
        "roi_threshold_fraction": 0.12,
        "roi_fwhm_scale": 2.5,
    },
}


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def resolve_path(path_like: str, base_dir: Path) -> Path:
    p = Path(path_like)
    if p.exists() or p.is_absolute():
        return p
    return base_dir / p


def robust_sigma(y: np.ndarray) -> float:
    finite = np.asarray(y, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) < 10:
        s = float(np.nanstd(finite)) if len(finite) else 1.0
        return max(s, 1e-12)
    med = np.nanmedian(finite)
    mad = np.nanmedian(np.abs(finite - med))
    if mad > 0:
        return float(max(1.4826 * mad, 1e-12))
    s = float(np.nanstd(finite))
    return max(s, 1e-12)


def smooth_signal(y: np.ndarray, window: int, poly: int) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if savgol_filter is None or window <= 3:
        return y
    window = int(window)
    if window % 2 == 0:
        window += 1
    if window >= len(y):
        window = len(y) - 1 if len(y) % 2 == 0 else len(y)
    if window <= int(poly) + 2:
        return y
    try:
        return savgol_filter(y, window_length=window, polyorder=int(poly), mode="interp")
    except Exception:
        return y


def find_h5(base_dir: Path, shot: int, spec: str) -> Optional[Path]:
    fname = SPECTROMETERS[spec]
    candidates = [
        base_dir / "data" / f"shot_{shot}" / "spectrometers" / fname,
        base_dir / "data" / f"shot_{shot}" / fname,
        base_dir / f"shot_{shot}" / "spectrometers" / fname,
        base_dir / f"shot_{shot}" / fname,
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def load_h5(base_dir: Path, shot: int, spec: str) -> Tuple[np.ndarray, np.ndarray, Path]:
    p = find_h5(base_dir, shot, spec)
    if p is None:
        raise FileNotFoundError(f"No encontré H5 shot={shot} spec={spec}")
    with h5py.File(p, "r") as h5:
        wl = np.asarray(h5["Wavelengths"][:], dtype=float)
        spectra = np.asarray(h5["Spectra"][:], dtype=float)
    return wl, spectra, p


def load_calibration(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def apply_calibration(wl_h5: np.ndarray, spec: str, cal: pd.DataFrame) -> Tuple[np.ndarray, str]:
    if cal is None or cal.empty or "spectrometer" not in cal.columns:
        return wl_h5, "h5_wavelengths"
    sub = cal[cal["spectrometer"].astype(str).eq(str(spec))]
    if sub.empty:
        return wl_h5, "custom_missing_fallback_h5"
    row = sub.iloc[0]
    px = np.arange(len(wl_h5), dtype=float)
    lam = np.zeros_like(px)
    found = False
    for power in range(12):
        c = f"c{power}"
        if c in sub.columns and pd.notna(row.get(c, np.nan)):
            lam += float(row[c]) * px ** power
            found = True
    if not found:
        return wl_h5, "custom_no_coeff_fallback_h5"
    return lam, "custom_polynomial"


def read_nist(path: Path) -> pd.DataFrame:
    try:
        d = pd.read_csv(path, sep=";", engine="python", on_bad_lines="skip")
        if len(d.columns) == 1:
            d = pd.read_csv(path, engine="python", on_bad_lines="skip")
    except Exception:
        d = pd.read_csv(path, engine="python", on_bad_lines="skip")
    return prepare_nist(d)


def normalize_species(text: object) -> str:
    s = str(text).strip()
    for sp in ["He", "Fe", "Mo", "H", "O", "N", "C"]:
        if s == sp or s.startswith(sp + " ") or s.startswith(sp + "_") or s.startswith(sp + "I"):
            return sp
    # If NIST has "O II", "Fe I", etc.
    m = re.match(r"([A-Z][a-z]?)", s)
    return m.group(1) if m else "Unknown"


def prepare_nist(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    d = raw.copy()
    lower = {str(c).strip().lower(): c for c in d.columns}

    lam_col = None
    ion_col = None
    inten_col = None
    acc_col = None

    for key, c in lower.items():
        if lam_col is None and ("wavelength" in key or "lambda" in key or key in ["wl", "obs_wl_air(nm)"]):
            lam_col = c
        if ion_col is None and (key in ["ion", "species", "element", "spectrum"] or "ion" in key):
            ion_col = c
        if inten_col is None and ("intensity" in key or key in ["rel.", "rel"]):
            inten_col = c
        if acc_col is None and ("acc" in key or "accuracy" in key):
            acc_col = c

    if lam_col is None or ion_col is None:
        raise ValueError(f"No pude identificar columnas lambda/ion en NIST. Columnas: {list(d.columns)}")

    out = pd.DataFrame()
    out["nist_lambda_nm"] = pd.to_numeric(d[lam_col], errors="coerce")
    out["nist_ion"] = d[ion_col].astype(str).str.strip()
    out = out.dropna(subset=["nist_lambda_nm"]).copy()
    out["nist_species"] = out["nist_ion"].map(normalize_species)
    out["nist_family"] = out["nist_species"].map(SPECIES_TO_FAMILY).fillna("otra")

    if inten_col:
        out["nist_rel_intensity"] = pd.to_numeric(d[inten_col], errors="coerce")
    else:
        out["nist_rel_intensity"] = np.nan
    out["nist_accuracy"] = d[acc_col].astype(str) if acc_col else ""

    return out.reset_index(drop=True)


def estimate_local_metrics(
    wl: np.ndarray,
    y: np.ndarray,
    y_smooth: np.ndarray,
    idx: int,
    cfg: Dict[str, float],
) -> Dict[str, object]:
    n = len(y)
    local_window_px = int(cfg["local_window_px"])
    min_distance_px = int(cfg["min_distance_px"])
    spike_width_px = int(cfg["spike_width_px"])
    spike_density_window_px = int(cfg["spike_density_window_px"])

    half = max(local_window_px // 2, min_distance_px * 3, 10)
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
        return {"metric_ok": False, "metric_reason": "too_few_context_points"}

    local_pos = int(np.nanargmin(np.abs(xctx - wl[idx])))

    core = max(2, min_distance_px)
    side_mask = np.ones(len(yctx), dtype=bool)
    side_mask[max(0, local_pos - core):min(len(yctx), local_pos + core + 1)] = False
    side = yctx[side_mask]
    if len(side) < 5:
        side = yctx

    baseline = float(np.nanpercentile(side, 25))
    noise = robust_sigma(side - np.nanmedian(side))
    height = float(y[idx] - baseline)

    left = yctx[:local_pos + 1]
    right = yctx[local_pos:]
    left_min = float(np.nanmin(left)) if len(left) else baseline
    right_min = float(np.nanmin(right)) if len(right) else baseline
    local_base_prom = max(left_min, right_min)
    prominence_local = float(y[idx] - local_base_prom)

    snr_height = height / noise
    snr_prominence = prominence_local / noise

    half_level = baseline + 0.5 * max(height, 0)
    li = local_pos
    ri = local_pos
    while li > 0 and ysctx[li] > half_level:
        li -= 1
    while ri < len(ysctx) - 1 and ysctx[ri] > half_level:
        ri += 1
    width_px = max(1, int(ri - li))
    width_nm = float(abs(xctx[ri] - xctx[li])) if ri > li else np.nan

    sd_half = max(spike_density_window_px // 2, half // 2)
    aa = max(0, idx - sd_half)
    bb = min(n, idx + sd_half + 1)
    ysd = y_smooth[aa:bb]
    rawsd = y[aa:bb]
    local_noise_sd = robust_sigma(rawsd - np.nanmedian(rawsd))

    if find_peaks is not None and len(ysd) >= 5:
        small_peaks, _ = find_peaks(ysd, prominence=1.5 * local_noise_sd, distance=max(1, min_distance_px // 2))
        spike_density = float(len(small_peaks) / max(1, len(ysd)))
    else:
        dy = np.diff(ysd)
        sign_changes = np.sum(np.diff(np.sign(dy)) != 0) if len(dy) > 2 else 0
        spike_density = float(sign_changes / max(1, len(ysd)))

    dy = np.diff(yctx)
    sign_changes = int(np.sum(np.diff(np.sign(dy)) != 0)) if len(dy) > 2 else 0
    sign_change_density = float(sign_changes / max(1, len(yctx)))
    context_iqr = float(np.nanpercentile(yctx, 75) - np.nanpercentile(yctx, 25))

    noise_zone_score = 0.0
    noise_zone_score += min(2.0, spike_density * 18.0)
    noise_zone_score += min(2.0, sign_change_density * 4.0)
    if height > 0:
        noise_zone_score += min(2.0, context_iqr / max(height, 1e-12))

    # spike_like debe representar un spike aislado de ruido, no simplemente un peak delgado.
    # Antes se castigaba demasiado: width pequeño + SNR moderado podía mandar peaks reales a likely_noise.
    # Ahora exigimos evidencia de contexto ruidoso o de anchura casi de 1 px.
    one_pixel_like = width_px <= 1
    very_thin = width_px <= spike_width_px

    spike_like = False
    if one_pixel_like and snr_height < 10:
        spike_like = True
    elif very_thin and spike_density > 0.16 and snr_height < 8:
        spike_like = True
    elif very_thin and sign_change_density > 0.62 and snr_height < 7:
        spike_like = True

    return {
        "metric_ok": True,
        "baseline_local": baseline,
        "noise_sigma_local": noise,
        "height_above_baseline": height,
        "prominence_local": prominence_local,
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


def classify_by_metrics(m: Dict[str, object], cfg: Dict[str, float]) -> Tuple[str, float, str]:
    if not m.get("metric_ok", False):
        return "rejected", -999.0, str(m.get("metric_reason", "bad_metrics"))

    snr_h = float(m.get("snr_height", 0))
    snr_p = float(m.get("snr_prominence", 0))
    width_px = int(m.get("width_px", 0))
    noise_score = float(m.get("noise_zone_score", 999))
    spike_like = bool(m.get("spike_like", False))
    height = float(m.get("height_above_baseline", 0))

    if height <= 0:
        return "rejected", -50.0, "non_positive_height"

    width_ok = int(cfg["min_width_px"]) <= width_px <= int(cfg["max_width_px"])
    clean_zone = noise_score <= float(cfg["max_noise_zone_score"])
    req = float(cfg["adaptive_min_snr_clean"]) if clean_zone else float(cfg["adaptive_min_snr_noisy"])

    score = 0.0
    score += min(4.0, snr_p / max(req, 1e-12) * 2.0)
    score += min(2.0, snr_h / max(req, 1e-12))
    if width_ok:
        score += 1.0
    else:
        # Penalizar menos los peaks delgados que los demasiado anchos.
        # Un peak delgado puede ser instrumental/real; un peak demasiado ancho puede ser fondo/blend grande.
        if width_px < int(cfg["min_width_px"]):
            score -= 0.4
        else:
            score -= 1.5
    score += 1.0 if clean_zone else -1.0
    score += -2.0 if spike_like else 0.5

    # No descartar automáticamente un peak solo por delgado/spike_like si tiene SNR decente.
    # Se deja como weak_candidate para que NIST/área/persistencia puedan rescatarlo.
    if spike_like and snr_p < 1.2 * req:
        return "likely_noise", score, "spike_like_in_noisy_context"
    if spike_like and snr_p >= 1.2 * req:
        return "weak_candidate", score, "thin_or_spiky_but_prominent_needs_nist_area_check"

    thin_but_not_too_bad = (width_px < int(cfg["min_width_px"])) and (width_px >= 1)

    if snr_p >= req and width_ok and not spike_like:
        return ("accepted", score, "clear_peak_clean_context") if clean_zone else ("uncertain", score, "peak_in_noisy_context")

    if snr_p >= req and thin_but_not_too_bad:
        # No descartarlo solo por ser delgado. Queda pendiente de NIST/área/persistencia.
        return "weak_candidate", score, "thin_peak_good_snr_needs_rescue"

    if snr_p >= 0.65 * req and width_ok and not spike_like:
        return "weak_candidate", score, "below_threshold_but_shape_ok"

    if snr_p >= 0.65 * req and thin_but_not_too_bad:
        return "weak_candidate", score, "thin_peak_moderate_snr"

    return "likely_noise", score, "below_adaptive_threshold"


def detect_candidates_frame(wl: np.ndarray, y: np.ndarray, cfg: Dict[str, float]) -> pd.DataFrame:
    y_smooth = smooth_signal(y, int(cfg["smooth_window"]), int(cfg["smooth_poly"]))
    sigma_global = robust_sigma(y_smooth - np.nanmedian(y_smooth))
    base_prom = max(1.0 * sigma_global, 1e-12)

    if find_peaks is not None:
        peaks_idx, props = find_peaks(
            y_smooth,
            prominence=base_prom,
            distance=max(1, int(cfg["min_distance_px"])),
        )
        prominences = props.get("prominences", np.full(len(peaks_idx), np.nan))
    else:
        peaks_idx = []
        prominences = []
        for i in range(1, len(y_smooth)-1):
            if y_smooth[i] > y_smooth[i-1] and y_smooth[i] >= y_smooth[i+1]:
                peaks_idx.append(i)
                prominences.append(y_smooth[i] - np.nanmedian(y_smooth))
        peaks_idx = np.asarray(peaks_idx, dtype=int)
        prominences = np.asarray(prominences, dtype=float)

    rows = []
    for j, idx in enumerate(peaks_idx):
        m = estimate_local_metrics(wl, y, y_smooth, int(idx), cfg)
        quality, score, reason = classify_by_metrics(m, cfg)

        rows.append({
            "peak_id": int(j),
            "pixel": int(idx),
            "lambda_peak_nm": float(wl[idx]),
            "intensity_peak": float(y[idx]),
            "prominence_global": float(prominences[j]) if j < len(prominences) else np.nan,
            "auto_quality_initial": quality,
            "auto_score_initial": float(score),
            "auto_reason_initial": reason,
            "sigma_global": float(sigma_global),
            **m,
        })

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    rank = {"accepted": 0, "uncertain": 1, "weak_candidate": 2, "likely_noise": 3, "rejected": 4}
    out["_rank"] = out["auto_quality_initial"].map(rank).fillna(9)
    out = out.sort_values(["_rank", "auto_score_initial", "prominence_global"], ascending=[True, False, False])
    out = out.head(int(cfg["max_peaks_per_frame"])).copy()
    out = out.sort_values("lambda_peak_nm").reset_index(drop=True)
    out["peak_id"] = np.arange(len(out), dtype=int)
    return out.drop(columns=["_rank"], errors="ignore")


def add_persistence(peaks: pd.DataFrame, wl: np.ndarray, spectra: np.ndarray, frame: int, cfg: Dict[str, float]) -> pd.DataFrame:
    if peaks.empty:
        return peaks

    out = peaks.copy()
    n_frames = spectra.shape[0]
    frames_check = [
        fr for fr in range(max(0, frame - int(cfg["persistence_window"])), min(n_frames-1, frame + int(cfg["persistence_window"])) + 1)
        if fr != frame
    ]

    counts = []
    frames_found_all = []
    best_snr_all = []

    for _, r in out.iterrows():
        lam = float(r["lambda_peak_nm"])
        count = 0
        frames_found = []
        best_snr = 0.0

        for fr in frames_check:
            y = spectra[fr].astype(float)
            y_smooth = smooth_signal(y, int(cfg["smooth_window"]), int(cfg["smooth_poly"]))
            idx_near = np.where(np.isfinite(wl) & (wl >= lam - cfg["persistence_tol_nm"]) & (wl <= lam + cfg["persistence_tol_nm"]))[0]
            if len(idx_near) < 3:
                continue
            idx_peak = idx_near[int(np.nanargmax(y_smooth[idx_near]))]
            m = estimate_local_metrics(wl, y, y_smooth, int(idx_peak), cfg)
            snr = float(m.get("snr_prominence", 0)) if m.get("metric_ok", False) else 0.0
            if snr >= float(cfg["persistence_min_snr"]):
                count += 1
                frames_found.append(fr)
                best_snr = max(best_snr, snr)

        counts.append(count)
        frames_found_all.append(",".join(map(str, frames_found)))
        best_snr_all.append(best_snr)

    out["persistence_count"] = counts
    out["persistence_frames"] = frames_found_all
    out["persistence_best_neighbor_snr"] = best_snr_all

    out["auto_quality"] = out["auto_quality_initial"]
    out["auto_score"] = out["auto_score_initial"]
    out["auto_reason"] = out["auto_reason_initial"]

    for i, r in out.iterrows():
        q = str(r["auto_quality_initial"])
        count = int(r["persistence_count"])
        snr = float(r.get("snr_prominence", 0))
        noise_score = float(r.get("noise_zone_score", 0))
        spike_like = bool(r.get("spike_like", False))

        if q == "accepted" and count == 0 and noise_score > cfg["max_noise_zone_score"] and snr < 10:
            out.at[i, "auto_quality"] = "uncertain"
            out.at[i, "auto_reason"] += "|downgraded_no_persistence_noisy_zone"
        elif q == "weak_candidate" and count >= 1 and not spike_like:
            out.at[i, "auto_quality"] = "uncertain"
            out.at[i, "auto_reason"] += "|upgraded_by_persistence"
        elif q == "uncertain" and count >= 2 and not spike_like:
            out.at[i, "auto_quality"] = "accepted"
            out.at[i, "auto_reason"] += "|upgraded_by_strong_persistence"

    return out


def gaussian(x, amp, mu, sigma, base, slope):
    return base + slope * (x - mu) + amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def lorentzian(x, amp, mu, gamma, base, slope):
    gamma = np.maximum(np.abs(gamma), 1e-12)
    return base + slope * (x - mu) + amp / (1.0 + ((x - mu) / gamma) ** 2)


def pseudo_voigt(x, amp, mu, sigma, eta, base, slope):
    sigma = np.maximum(np.abs(sigma), 1e-12)
    g = np.exp(-0.5 * ((x - mu) / sigma) ** 2)
    l = 1.0 / (1.0 + ((x - mu) / sigma) ** 2)
    return base + slope * (x - mu) + amp * ((1.0 - eta) * g + eta * l)


def fit_score(y_true, y_pred, n_params):
    resid = y_true - y_pred
    rss = float(np.nansum(resid**2))
    n = max(int(np.isfinite(resid).sum()), 1)
    rmse = float(np.sqrt(rss / n))
    aic = float(n * np.log(max(rss / n, 1e-30)) + 2 * n_params)
    return rmse, aic


def fit_model_curve(name: str, func, x: np.ndarray, y: np.ndarray, center: float, window: float) -> Dict[str, object]:
    if curve_fit is None or len(x) < 6:
        return {"fit_ok": False, "fit_model": name, "fit_reason": "no_scipy_or_too_few_points"}

    base0 = float(np.nanpercentile(y, 15))
    amp0 = float(np.nanmax(y) - base0)
    mu0 = float(x[np.nanargmax(y)])
    sigma0 = max(window / 5.0, 1e-4)

    try:
        if name in ["gaussian", "lorentzian"]:
            p0 = [amp0, mu0, sigma0, base0, 0.0]
            bounds = ([0, center-window, 1e-6, -np.inf, -np.inf], [np.inf, center+window, max(window*2, 1e-4), np.inf, np.inf])
            npar = 5
        else:
            p0 = [amp0, mu0, sigma0, 0.5, base0, 0.0]
            bounds = ([0, center-window, 1e-6, 0, -np.inf, -np.inf], [np.inf, center+window, max(window*2, 1e-4), 1, np.inf, np.inf])
            npar = 6

        popt, _ = curve_fit(func, x, y, p0=p0, bounds=bounds, maxfev=20000)
        pred = func(x, *popt)
        rmse, aic = fit_score(y, pred, npar)

        if name == "pseudo_voigt":
            amp, mu, sigma, eta, base, slope = popt
        else:
            amp, mu, sigma, base, slope = popt
            eta = np.nan

        sigma = abs(float(sigma))
        fwhm = 2*sigma if name == "lorentzian" else 2.354820045*sigma
        area = float(abs(amp) * np.pi * sigma) if name == "lorentzian" else float(abs(amp)*sigma*np.sqrt(2*np.pi))

        return {
            "fit_ok": True,
            "fit_model": name,
            "fit_reason": "ok",
            "fit_mu_nm": float(mu),
            "fit_amp": float(amp),
            "fit_sigma_nm": sigma,
            "fit_fwhm_nm": float(fwhm),
            "fit_area_model": area,
            "fit_eta": float(eta) if np.isfinite(eta) else np.nan,
            "fit_rmse": rmse,
            "fit_aic": aic,
        }
    except Exception as exc:
        return {"fit_ok": False, "fit_model": name, "fit_reason": f"{name}_failed: {exc}"}


def fit_adaptive(wl: np.ndarray, y: np.ndarray, center: float, window: float) -> Dict[str, object]:
    idx = np.where(np.isfinite(wl) & np.isfinite(y) & (wl >= center-window) & (wl <= center+window))[0]
    if len(idx) < 3:
        return {"fit_ok": False, "fit_model": "failed", "fit_reason": "too_few_points"}
    x = wl[idx].astype(float)
    yy = y[idx].astype(float)

    cands = [
        fit_model_curve("gaussian", gaussian, x, yy, center, window),
        fit_model_curve("lorentzian", lorentzian, x, yy, center, window),
        fit_model_curve("pseudo_voigt", pseudo_voigt, x, yy, center, window),
    ]

    ok = [c for c in cands if c.get("fit_ok") and np.isfinite(c.get("fit_mu_nm", np.nan))]
    if ok:
        return sorted(ok, key=lambda c: c.get("fit_aic", np.inf))[0]

    # Fallback integral/centroid
    base = float(np.nanpercentile(yy, 15))
    corr = np.maximum(yy - base, 0)
    area = float(np.trapz(corr, x))
    centroid = float(np.nansum(x*corr)/np.nansum(corr)) if np.nansum(corr) > 0 else float(x[np.nanargmax(yy)])
    return {
        "fit_ok": True,
        "fit_model": "direct_integral",
        "fit_reason": "fallback_integral",
        "fit_mu_nm": centroid,
        "fit_amp": float(np.nanmax(yy)-base),
        "fit_sigma_nm": np.nan,
        "fit_fwhm_nm": np.nan,
        "fit_area_model": area,
        "fit_eta": np.nan,
        "fit_rmse": np.nan,
        "fit_aic": np.nan,
    }


def odd_window(n: int, desired: int) -> int:
    """Ventana impar válida para Savitzky-Golay."""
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


def estimate_savgol_baseline(y: np.ndarray, window: int = 151, poly: int = 2) -> np.ndarray:
    """
    Baseline suave tipo Savitzky-Golay.
    Para evitar que el filtro siga demasiado a los peaks, se usa una ventana larga.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 7 or savgol_filter is None:
        return np.full_like(y, float(np.nanpercentile(y, 25)), dtype=float)

    w = odd_window(n, min(int(window), n - 1))
    p = min(int(poly), w - 2)
    try:
        return savgol_filter(y, window_length=w, polyorder=p, mode="interp")
    except Exception:
        return np.full_like(y, float(np.nanpercentile(y, 25)), dtype=float)


def consecutive_condition(vals: np.ndarray, condition: str, n: int) -> bool:
    """Chequea tendencia consecutiva en una serie corta."""
    vals = np.asarray(vals, dtype=float)
    if len(vals) < n + 1:
        return False
    d = np.diff(vals)
    if condition == "rising":
        return bool(np.all(d[-n:] > 0))
    if condition == "falling":
        return bool(np.all(d[-n:] < 0))
    return False


def find_roi_extrema_endpoint(
    wl: np.ndarray,
    y_shape: np.ndarray,
    y_corr: np.ndarray,
    peak_i: int,
    direction: str,
    baseline_threshold: float,
    max_half_nm: float,
    rise_consecutive: int = 3,
    min_points_from_peak: int = 3,
    peak_height_corr: float = np.nan,
    rise_min_fraction: float = 0.04,
    allow_rise_after_fraction: float = 0.55,
) -> Tuple[int, str, bool]:
    """
    Busca extremo de ROI desde el máximo local.

    Nueva lógica:
    - No corta apenas ve una pequeña subida por ruido.
    - Solo permite cortar por "vuelve a subir" si el perfil ya descendió
      una fracción suficiente desde el máximo.
    - El endpoint se coloca en el mínimo local antes de la nueva subida.
    """
    n = len(wl)
    peak_i = int(peak_i)
    max_lam_span = float(max_half_nm)

    if not np.isfinite(peak_height_corr) or peak_height_corr <= 0:
        peak_height_corr = float(max(y_corr[peak_i], 1e-12))

    # Para declarar "nuevo bulto", la señal debe haber bajado suficientemente
    # y luego subir de manera sostenida con amplitud no trivial.
    descent_level = float(allow_rise_after_fraction) * peak_height_corr
    rise_min_amp = float(rise_min_fraction) * peak_height_corr

    if direction == "right":
        i = peak_i
        last_good = i
        min_i = i
        min_val = float(y_corr[i])
        recent = []

        while i < n - 1 and abs(wl[i] - wl[peak_i]) <= max_lam_span:
            i += 1
            val = float(y_corr[i])

            if val < min_val:
                min_val = val
                min_i = i

            recent.append(val)
            if len(recent) > rise_consecutive + 1:
                recent = recent[-(rise_consecutive + 1):]

            # Cruce real hacia baseline.
            if i - peak_i >= min_points_from_peak and val <= baseline_threshold:
                return i, "baseline_cross_right", False

            # Nuevo bulto: solo si ya descendió bastante y luego sube de forma sostenida.
            already_descended = min_val <= descent_level
            if i - peak_i >= min_points_from_peak + rise_consecutive and already_descended:
                if len(recent) >= rise_consecutive + 1:
                    diffs = np.diff(np.asarray(recent, dtype=float))
                    if np.all(diffs[-rise_consecutive:] > 0) and (recent[-1] - min_val) >= rise_min_amp:
                        return max(peak_i + min_points_from_peak, min_i), "rising_again_right_overlap", True

            last_good = i

        # Si no cruzó baseline, usar el mínimo alcanzado si hubo descenso suficiente.
        if min_i != peak_i and min_val < 0.85 * peak_height_corr:
            return min_i, "min_before_max_halfwidth_right", True
        return last_good, "max_halfwidth_right", True

    # left
    i = peak_i
    last_good = i
    min_i = i
    min_val = float(y_corr[i])
    recent = []

    while i > 0 and abs(wl[i] - wl[peak_i]) <= max_lam_span:
        i -= 1
        val = float(y_corr[i])

        if val < min_val:
            min_val = val
            min_i = i

        recent.append(val)
        if len(recent) > rise_consecutive + 1:
            recent = recent[-(rise_consecutive + 1):]

        if peak_i - i >= min_points_from_peak and val <= baseline_threshold:
            return i, "baseline_cross_left", False

        already_descended = min_val <= descent_level
        if peak_i - i >= min_points_from_peak + rise_consecutive and already_descended:
            if len(recent) >= rise_consecutive + 1:
                diffs = np.diff(np.asarray(recent, dtype=float))
                if np.all(diffs[-rise_consecutive:] > 0) and (recent[-1] - min_val) >= rise_min_amp:
                    return min(peak_i - min_points_from_peak, min_i), "rising_again_left_overlap", True

        last_good = i

    if min_i != peak_i and min_val < 0.85 * peak_height_corr:
        return min_i, "min_before_max_halfwidth_left", True
    return last_good, "max_halfwidth_left", True


def integrate_peak(wl: np.ndarray, y: np.ndarray, center: float, fit: Dict[str, object], cfg: Dict[str, float]) -> Dict[str, object]:
    """
    Integración ROI por extremos locales.

    Método:
    1. Estimar baseline global/local suavizada con Savitzky-Golay largo.
    2. Buscar máximo local cerca de la lambda del peak.
    3. Trabajar con señal corregida: y_corr = y - baseline_savgol.
    4. Desde el máximo, avanzar a izquierda/derecha hasta que:
       - vuelve al baseline, o
       - la señal empieza a subir de nuevo por varios puntos => posible bulto/solapamiento.
    5. Integrar solo dentro de esos extremos.
    6. Baseline de integración: línea entre baseline_savgol evaluado en ambos extremos.
    """
    wl = np.asarray(wl, dtype=float)
    y = np.asarray(y, dtype=float)

    # FWHM/ventanas iniciales
    fwhm = fit.get("fit_fwhm_nm", np.nan)
    if not np.isfinite(fwhm) or float(fwhm) <= 0:
        fwhm = max(0.05, float(cfg.get("roi_fixed_half_width_nm", 0.35)) / 3.0)

    fixed_half = float(cfg.get("roi_fixed_half_width_nm", 0.35))
    max_half_cfg = float(cfg.get("roi_max_half_width_nm", 2.0))
    max_mult = float(cfg.get("roi_max_half_multiplier_fwhm", 8.0))
    min_half_nm = float(cfg.get("roi_min_half_width_nm", 0.65))
    max_half = min(max_half_cfg, max(min_half_nm, max_mult * float(fwhm), fixed_half))

    # Baseline Savitzky-Golay largo. Para espectros cortos se ajusta.
    baseline_sg_window = int(cfg.get("baseline_savgol_window", 151))
    baseline_sg_poly = int(cfg.get("baseline_savgol_poly", 2))
    baseline_sg = estimate_savgol_baseline(y, window=baseline_sg_window, poly=baseline_sg_poly)

    # Señal para forma: suavizado corto, y corregida por baseline.
    shape_window = int(cfg.get("roi_shape_savgol_window", 5))
    shape_poly = int(cfg.get("roi_shape_savgol_poly", 2))
    y_shape_raw = smooth_signal(y, shape_window, shape_poly)
    y_corr = y_shape_raw - baseline_sg

    # Máximo local cerca del centro.
    core_half = max(0.08, min(fixed_half, 1.2 * float(fwhm)))
    near = np.where(np.isfinite(wl) & np.isfinite(y) & (wl >= center - core_half) & (wl <= center + core_half))[0]
    if len(near) == 0:
        peak_i = int(np.nanargmin(np.abs(wl - center)))
    else:
        peak_i = int(near[int(np.nanargmax(y_corr[near]))])

    peak_height_corr = float(y_corr[peak_i])
    if not np.isfinite(peak_height_corr) or peak_height_corr <= 0:
        return {
            "integration_ok": False,
            "integration_reason": "non_positive_corrected_peak_height",
            "area_positive": np.nan,
            "area_signed": np.nan,
            "roi_min_nm": np.nan,
            "roi_max_nm": np.nan,
            "n_points_roi": 0,
            "baseline_method": "savgol_curve",
            "roi_method": "extrema_rising_again_wide",
        }

    # Umbral relativo al máximo corregido. Bajo, pero no cero, para no perseguir colas eternas.
    threshold_frac = float(cfg.get("roi_extrema_threshold_fraction", 0.10))
    baseline_threshold = threshold_frac * peak_height_corr

    rise_consecutive = int(cfg.get("roi_rise_consecutive", 3))
    min_points_from_peak = int(cfg.get("roi_min_points_from_peak", 3))
    allow_rise_after_fraction = float(cfg.get("roi_allow_rise_after_fraction", 0.55))
    rise_min_fraction = float(cfg.get("roi_rise_min_fraction", 0.04))

    left_i, left_reason, left_overlap = find_roi_extrema_endpoint(
        wl=wl,
        y_shape=y_shape_raw,
        y_corr=y_corr,
        peak_i=peak_i,
        direction="left",
        baseline_threshold=baseline_threshold,
        max_half_nm=max_half,
        rise_consecutive=rise_consecutive,
        min_points_from_peak=min_points_from_peak,
        peak_height_corr=peak_height_corr,
        rise_min_fraction=rise_min_fraction,
        allow_rise_after_fraction=allow_rise_after_fraction,
    )
    right_i, right_reason, right_overlap = find_roi_extrema_endpoint(
        wl=wl,
        y_shape=y_shape_raw,
        y_corr=y_corr,
        peak_i=peak_i,
        direction="right",
        baseline_threshold=baseline_threshold,
        max_half_nm=max_half,
        rise_consecutive=rise_consecutive,
        min_points_from_peak=min_points_from_peak,
        peak_height_corr=peak_height_corr,
        rise_min_fraction=rise_min_fraction,
        allow_rise_after_fraction=allow_rise_after_fraction,
    )

    left_i = int(max(0, min(left_i, peak_i)))
    right_i = int(min(len(wl) - 1, max(right_i, peak_i)))

    if right_i - left_i < 2:
        # mínimo de puntos alrededor del máximo
        left_i = max(0, peak_i - 2)
        right_i = min(len(wl) - 1, peak_i + 2)

    roi = np.arange(left_i, right_i + 1, dtype=int)
    x = wl[roi].astype(float)
    yy = y[roi].astype(float)

    # Baseline para integración.
    # IMPORTANTE:
    # La curva Savitzky-Golay dentro de la ROI puede seguir al peak ancho y subir la baseline.
    # Por eso ahora usamos la misma ROI ancha, pero estimamos baseline con sidebands fuera de la ROI.
    # Luego ajustamos un polinomio bajo y lo evaluamos dentro de la ROI.
    b_left = float(baseline_sg[left_i])
    b_right = float(baseline_sg[right_i])
    baseline_mode = str(cfg.get("integration_baseline_mode", "sideband_poly"))

    baseline_poly_degree = int(cfg.get("integration_baseline_poly_degree", 1))
    sideband_nm0 = float(cfg.get("integration_sideband_nm", 0.80))
    guard_nm = float(cfg.get("integration_guard_nm", 0.02))
    min_sideband_points = int(cfg.get("integration_min_sideband_points", 6))
    max_sideband_nm = float(cfg.get("integration_max_sideband_nm", 4.0))

    def collect_sidebands(sideband_nm: float):
        left_band = np.where(
            np.isfinite(wl) & np.isfinite(y)
            & (wl >= wl[left_i] - sideband_nm)
            & (wl <= wl[left_i] - guard_nm)
        )[0]
        right_band = np.where(
            np.isfinite(wl) & np.isfinite(y)
            & (wl >= wl[right_i] + guard_nm)
            & (wl <= wl[right_i] + sideband_nm)
        )[0]
        if (len(left_band) + len(right_band)) > 0:
            return np.concatenate([left_band, right_band]).astype(int), left_band, right_band
        return np.asarray([], dtype=int), left_band, right_band

    # Expandir sidebands automáticamente. En IRVISUV hay pocos puntos por nm;
    # si quedan solo 1-2 puntos, la versión anterior caía a endpoint_line y parecía "igual".
    sideband_nm_used = sideband_nm0
    side_idx, left_band, right_band = collect_sidebands(sideband_nm_used)
    while len(side_idx) < min_sideband_points and sideband_nm_used < max_sideband_nm:
        sideband_nm_used = min(max_sideband_nm, sideband_nm_used * 1.6)
        side_idx, left_band, right_band = collect_sidebands(sideband_nm_used)

    baseline_poly_coeffs = [np.nan, np.nan, np.nan]
    baseline_side_n = int(len(side_idx))
    baseline_side_left_n = int(len(left_band))
    baseline_side_right_n = int(len(right_band))

    # Si aun así hay pocos puntos, intentar con una línea entre mínimos robustos de bandas ampliadas;
    # solo como último recurso usar baseline_savgol en extremos.
    if baseline_mode == "endpoint_line" or len(side_idx) < max(3, baseline_poly_degree + 2):
        if len(side_idx) >= 2:
            xs_raw = wl[side_idx].astype(float)
            ys_raw = y[side_idx].astype(float)
            # Separar por lado: usar cuantiles bajos de cada lado como anclas.
            xb = []
            yb = []
            if len(left_band) > 0:
                xb.append(float(np.nanmedian(wl[left_band])))
                yb.append(float(np.nanpercentile(y[left_band], 30)))
            if len(right_band) > 0:
                xb.append(float(np.nanmedian(wl[right_band])))
                yb.append(float(np.nanpercentile(y[right_band], 30)))
            if len(xb) >= 2 and xb[-1] != xb[0]:
                coeff = np.polyfit(np.asarray(xb), np.asarray(yb), deg=1)
                base = np.polyval(coeff, x)
                baseline_mode_used = "sideband_anchor_line"
                baseline_poly_degree_used = 1
                baseline_poly_coeffs = [float(coeff[0]), float(coeff[1]), np.nan]
            else:
                coeff = np.polyfit(np.asarray([x[0], x[-1]]), np.asarray([b_left, b_right]), deg=1)
                base = np.polyval(coeff, x)
                baseline_mode_used = "endpoint_line_fallback"
                baseline_poly_degree_used = 1
                baseline_poly_coeffs = [float(coeff[0]), float(coeff[1]), np.nan]
        else:
            if x[-1] == x[0]:
                base = np.full_like(yy, min(b_left, b_right), dtype=float)
                coeff = np.asarray([0.0, min(b_left, b_right)])
            else:
                coeff = np.polyfit(np.asarray([x[0], x[-1]]), np.asarray([b_left, b_right]), deg=1)
                base = np.polyval(coeff, x)
            baseline_mode_used = "endpoint_line_no_sidebands"
            baseline_poly_degree_used = 1
            baseline_poly_coeffs = [float(coeff[0]), float(coeff[1]), np.nan]
    else:
        # Ajuste robusto simple: usar percentil bajo por bins para que sidebands con mini-peaks no suban la baseline.
        xs_raw = wl[side_idx].astype(float)
        ys_raw = y[side_idx].astype(float)

        order = np.argsort(xs_raw)
        xs_raw = xs_raw[order]
        ys_raw = ys_raw[order]
        nbin = min(8, max(3, len(xs_raw) // 3))
        edges = np.linspace(0, len(xs_raw), nbin + 1).astype(int)
        xb = []
        yb = []
        for ib in range(nbin):
            a0, b0 = edges[ib], edges[ib + 1]
            if b0 <= a0:
                continue
            xx = xs_raw[a0:b0]
            yy_side = ys_raw[a0:b0]
            xb.append(float(np.nanmedian(xx)))
            yb.append(float(np.nanpercentile(yy_side, 30)))

        deg = min(baseline_poly_degree, max(1, len(xb) - 1))
        try:
            coeff = np.polyfit(np.asarray(xb), np.asarray(yb), deg=deg)
            base = np.polyval(coeff, x)

            # Protección suave: baseline no debe quedar por encima de casi todo el valle local.
            # Usamos percentil 50, menos agresivo que dejarla seguir mini-peaks.
            cap = float(np.nanpercentile(yy, 50))
            base = np.minimum(base, cap)
            baseline_mode_used = f"sideband_poly_deg{deg}_adaptive"
            baseline_poly_degree_used = int(deg)
            if deg == 1:
                baseline_poly_coeffs = [float(coeff[0]), float(coeff[1]), np.nan]
            elif deg == 2:
                baseline_poly_coeffs = [float(coeff[0]), float(coeff[1]), float(coeff[2])]
            else:
                padded = list(map(float, coeff)) + [np.nan, np.nan, np.nan]
                baseline_poly_coeffs = padded[:3]
        except Exception:
            coeff = np.polyfit(np.asarray([x[0], x[-1]]), np.asarray([b_left, b_right]), deg=1)
            base = np.polyval(coeff, x)
            baseline_mode_used = "endpoint_line_fit_failed"
            baseline_poly_degree_used = 1
            baseline_poly_coeffs = [float(coeff[0]), float(coeff[1]), np.nan]

    corr = yy - base
    corr_pos = np.maximum(corr, 0.0)

    area_signed = float(np.trapz(corr, x)) if len(x) >= 2 else np.nan
    area_positive = float(np.trapz(corr_pos, x)) if len(x) >= 2 else np.nan
    centroid = float(np.nansum(x * corr_pos) / np.nansum(corr_pos)) if np.nansum(corr_pos) > 0 else float(wl[peak_i])

    overlap_flag = bool(left_overlap or right_overlap)
    reason = f"{left_reason}|{right_reason}"
    integration_ok = bool(len(roi) >= 3 and np.isfinite(area_positive) and area_positive > 0)

    return {
        "integration_ok": integration_ok,
        "integration_reason": reason if integration_ok else "bad_area|" + reason,
        "roi_min_nm": float(np.nanmin(x)),
        "roi_max_nm": float(np.nanmax(x)),
        "n_points_roi": int(len(x)),
        "area_signed": area_signed,
        "area_positive": area_positive,
        "centroid_area_nm": centroid,
        "height_above_baseline_roi": float(np.nanmax(corr)) if len(corr) else np.nan,
        "baseline_at_peak": float(baseline_sg[peak_i]),
        "baseline_left_nm": float(wl[left_i]),
        "baseline_right_nm": float(wl[right_i]),
        "baseline_left_y": float(base[0]) if len(base) else b_left,
        "baseline_right_y": float(base[-1]) if len(base) else b_right,
        "baseline_poly_c0": baseline_poly_coeffs[0],
        "baseline_poly_c1": baseline_poly_coeffs[1],
        "baseline_poly_c2": baseline_poly_coeffs[2],
        "baseline_poly_degree": baseline_poly_degree_used,
        "baseline_sideband_n": baseline_side_n,
        "baseline_sideband_left_n": baseline_side_left_n,
        "baseline_sideband_right_n": baseline_side_right_n,
        "baseline_sideband_nm_used": sideband_nm_used,
        "roi_peak_nm": float(wl[peak_i]),
        "roi_peak_y": float(y[peak_i]),
        "roi_peak_corrected_height": peak_height_corr,
        "roi_left_reason": left_reason,
        "roi_right_reason": right_reason,
        "roi_overlap_flag": overlap_flag,
        "baseline_method": baseline_mode_used,
        "roi_method": "extrema_rising_again_wide_sideband_poly",
    }


def match_nist_for_peak(lam: float, nist: pd.DataFrame, tol_nm: float, species_filter: Optional[List[str]] = None, top_n=8) -> Tuple[List[Dict[str, object]], str, str, str]:
    d = nist.copy()
    if species_filter:
        d = d[d["nist_species"].isin(species_filter)].copy()
    if d.empty:
        return [], "unmatched", "", ""

    d["delta_nm"] = np.abs(d["nist_lambda_nm"].astype(float) - float(lam))
    cand = d[d["delta_nm"] <= float(tol_nm)].copy()
    if cand.empty:
        return [], "unmatched", "", ""

    cand["_rel"] = pd.to_numeric(cand.get("nist_rel_intensity", np.nan), errors="coerce").fillna(-1)
    cand = cand.sort_values(["delta_nm", "_rel"], ascending=[True, False]).head(top_n).copy()

    candidates = []
    for _, r in cand.iterrows():
        candidates.append({
            "ion": str(r["nist_ion"]),
            "species": str(r["nist_species"]),
            "family": str(r["nist_family"]),
            "lambda_nm": float(r["nist_lambda_nm"]),
            "delta_nm": float(r["delta_nm"]),
            "rel_intensity": float(r["_rel"]) if np.isfinite(r["_rel"]) else np.nan,
        })

    species = sorted({c["species"] for c in candidates})
    families = sorted({c["family"] for c in candidates})
    if len(species) == 1:
        status = "pure_line_candidate"
    elif len(families) == 1:
        status = "blend_same_family_candidate"
    else:
        status = "blend_mixed_family_candidate"

    return candidates, status, ",".join(species), ",".join(families)



def fallback_no_fit(lam: float, y_value: float = np.nan, reason: str = "skipped_by_quality") -> Dict[str, object]:
    return {
        "fit_ok": False,
        "fit_model": "not_fitted",
        "fit_reason": reason,
        "fit_mu_nm": float(lam),
        "fit_amp": float(y_value) if np.isfinite(y_value) else np.nan,
        "fit_sigma_nm": np.nan,
        "fit_fwhm_nm": np.nan,
        "fit_area_model": np.nan,
        "fit_eta": np.nan,
        "fit_rmse": np.nan,
        "fit_aic": np.nan,
    }



def rescue_likely_noise_after_nist(
    quality: str,
    nist_status: str,
    p: pd.Series,
    integ: Dict[str, object],
    cfg: Dict[str, float],
) -> Tuple[str, str]:
    """
    Re-clasificación posterior al match NIST/integración.

    Motivo:
    En IRVISUV/UV hay zonas con mucho fondo o spikes donde un peak real puede ser marcado
    initially as likely_noise por el contexto local. Si además:
      - matchea NIST,
      - tiene área positiva,
      - no es un spike de 1 px,
      - tiene SNR razonable o persistencia,
    entonces se rescata como weak_candidate o uncertain.
    """
    q = str(quality)
    if q not in ["likely_noise", "rejected"]:
        return q, ""

    if str(nist_status) == "unmatched":
        return q, ""

    area = pd.to_numeric(integ.get("area_positive", np.nan), errors="coerce")
    snr = pd.to_numeric(p.get("snr_prominence", np.nan), errors="coerce")
    width_px = pd.to_numeric(p.get("width_px", np.nan), errors="coerce")
    persistence = pd.to_numeric(p.get("persistence_count", 0), errors="coerce")
    spike_like = bool(p.get("spike_like", False))
    noise_score = pd.to_numeric(p.get("noise_zone_score", np.nan), errors="coerce")

    if not np.isfinite(area) or area <= 0:
        return q, ""

    # Reglas de rescate conservadoras:
    # 1) Si no es un spike estrecho y tiene match NIST + área, al menos weak.
    if np.isfinite(width_px) and width_px >= max(2, int(cfg.get("min_width_px", 2))) and not spike_like:
        if np.isfinite(snr) and snr >= 2.5:
            return "weak_candidate", "|rescued_likely_noise_nist_area_shape"

    # 2) Si persiste en vecinos, sube más.
    if np.isfinite(persistence) and persistence >= 1 and np.isfinite(snr) and snr >= 2.0:
        return "uncertain", "|rescued_likely_noise_by_nist_area_persistence"

    # 3) Si es muy intenso respecto al ruido aunque la zona sea spiky, rescatar como weak.
    if np.isfinite(snr) and snr >= 6.0 and np.isfinite(width_px) and width_px >= 2:
        return "weak_candidate", "|rescued_likely_noise_high_snr_nist"

    return q, ""



def rescue_thin_peak_after_nist(
    quality: str,
    nist_status: str,
    p: pd.Series,
    integ: Dict[str, object],
    cfg: Dict[str, float],
) -> Tuple[str, str]:
    """
    Rescata peaks delgados cuando la única razón fuerte de castigo es el ancho.

    Criterio:
    - Si el peak es delgado pero NO tiene baja prominencia,
    - y tiene match NIST o área positiva clara,
    - entonces no debe quedar descartado igual que un peak bajito.

    Esto separa dos casos:
      A) weak por bajo SNR/prominencia  -> se mantiene weak.
      B) weak por ser angosto/delgado   -> se rescata a uncertain.
    """
    q = str(quality)
    if q not in ["weak_candidate", "likely_noise", "rejected"]:
        return q, ""

    area = pd.to_numeric(integ.get("area_positive", np.nan), errors="coerce")
    snr = pd.to_numeric(p.get("snr_prominence", np.nan), errors="coerce")
    width_px = pd.to_numeric(p.get("width_px", np.nan), errors="coerce")
    persistence = pd.to_numeric(p.get("persistence_count", 0), errors="coerce")
    spike_like = bool(p.get("spike_like", False))
    reason = str(p.get("auto_reason", p.get("auto_reason_initial", "")))

    if not np.isfinite(width_px):
        return q, ""

    # Delgado: menor o igual al mínimo, pero no de 1 punto aislado necesariamente.
    thin_like = width_px <= max(2, int(cfg.get("min_width_px", 2)))

    # Si la prominencia es baja, NO rescatar: ese weak sí está bien descartado/avisado.
    if not np.isfinite(snr) or snr < 2.5:
        return q, ""

    # Necesitamos evidencia espectral adicional: NIST o persistencia o área clara.
    has_nist = str(nist_status) != "unmatched"
    has_area = np.isfinite(area) and area > 0
    has_persistence = np.isfinite(persistence) and persistence >= 1

    if not thin_like:
        return q, ""

    # Si parece spike_like/delgado pero tiene NIST + área + SNR razonable,
    # no lo descartamos. Queda uncertain, no accepted, por cautela morfológica.
    if has_nist and has_area and snr >= 2.3:
        return "uncertain", "|rescued_thin_peak_nist_area"

    if has_area and has_persistence and snr >= 2.3:
        return "uncertain", "|rescued_thin_peak_area_persistence"

    if has_nist and has_persistence and snr >= 2.0:
        return "uncertain", "|rescued_thin_peak_nist_persistence"

    # Peak muy delgado pero con área positiva fuerte aunque el contexto sea raro:
    # dejarlo como weak, no ruido final.
    if has_area and snr >= 3.5 and width_px >= 1:
        return "weak_candidate", "|rescued_thin_peak_area_snr"

    return q, ""



def promote_strong_uncertain_peak(
    quality: str,
    nist_status: str,
    p: pd.Series,
    integ: Dict[str, object],
    cfg: Dict[str, float],
    spec: str,
) -> Tuple[str, str]:
    """
    Promueve uncertain -> accepted cuando el peak es fuerte y físicamente defendible.

    En VIS hay muchos blends/líneas reales. El detector puede marcar como uncertain por
    contexto ruidoso aunque el peak sea alto, tenga NIST y área integrada.
    """
    q = str(quality)
    if q != "uncertain":
        return q, ""

    snr = pd.to_numeric(p.get("snr_prominence", np.nan), errors="coerce")
    width_px = pd.to_numeric(p.get("width_px", np.nan), errors="coerce")
    persistence = pd.to_numeric(p.get("persistence_count", 0), errors="coerce")
    area = pd.to_numeric(integ.get("area_positive", np.nan), errors="coerce")
    spike_like = bool(p.get("spike_like", False))
    integ_ok = bool(integ.get("integration_ok", False))
    has_nist = str(nist_status) != "unmatched"

    if str(spec) == "VIS":
        snr_strong = float(cfg.get("promote_uncertain_snr", 5.0))
        snr_with_persistence = float(cfg.get("promote_uncertain_snr_persistent", 3.5))
    else:
        snr_strong = float(cfg.get("promote_uncertain_snr", 6.0))
        snr_with_persistence = float(cfg.get("promote_uncertain_snr_persistent", 4.5))

    if not np.isfinite(snr) or not np.isfinite(area) or area <= 0:
        return q, ""

    if spike_like and snr < snr_strong * 1.5:
        return q, ""

    width_ok = np.isfinite(width_px) and width_px >= int(cfg.get("min_width_px", 1))

    if has_nist and integ_ok and width_ok and snr >= snr_strong:
        return "accepted", "|promoted_uncertain_strong_nist_area"

    if has_nist and integ_ok and width_ok and np.isfinite(persistence) and persistence >= 1 and snr >= snr_with_persistence:
        return "accepted", "|promoted_uncertain_persistent_nist_area"

    return q, ""



def filter_peaks_for_export(
    peaks: pd.DataFrame,
    export_qualities: Optional[List[str]] = None,
    max_noise_export_per_frame: int = 15,
    max_weak_export_per_frame: int = 40,
    max_export_peaks_per_frame: Optional[int] = None,
) -> pd.DataFrame:
    """
    Reduce el CSV final para que no exporte 120 candidatos por frame.

    Mantiene:
    - accepted y uncertain: todos
    - weak_candidate: hasta max_weak_export_per_frame, ordenados por score/SNR
    - likely_noise/rejected: solo unos pocos para auditoría, no todos
    """
    if peaks is None or peaks.empty:
        return peaks

    d = peaks.copy()
    qcol = "auto_quality" if "auto_quality" in d.columns else "auto_quality_initial"
    if qcol not in d.columns:
        return d

    if export_qualities is None:
        export_qualities = ["accepted", "uncertain", "weak_candidate", "likely_noise"]

    d[qcol] = d[qcol].astype(str)
    d = d[d[qcol].isin([str(q) for q in export_qualities])].copy()
    if d.empty:
        return d

    for c in ["auto_score", "auto_score_initial", "snr_prominence", "prominence_local"]:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")

    score = (
        d.get("auto_score", d.get("auto_score_initial", pd.Series(0, index=d.index))).fillna(0)
        + 0.15 * d.get("snr_prominence", pd.Series(0, index=d.index)).fillna(0)
        + 0.02 * d.get("prominence_local", pd.Series(0, index=d.index)).fillna(0)
    )
    d["_export_rank_score"] = score

    parts = []
    for quality, g in d.groupby(qcol, sort=False):
        g = g.sort_values("_export_rank_score", ascending=False).copy()
        if quality == "weak_candidate":
            g = g.head(int(max_weak_export_per_frame))
        elif quality in ["likely_noise", "rejected"]:
            g = g.head(int(max_noise_export_per_frame))
        parts.append(g)

    out = pd.concat(parts, ignore_index=True, sort=False) if parts else pd.DataFrame()
    if out.empty:
        return out

    if max_export_peaks_per_frame is not None and int(max_export_peaks_per_frame) > 0:
        priority = {"accepted": 0, "uncertain": 1, "weak_candidate": 2, "likely_noise": 3, "rejected": 4}
        out["_priority"] = out[qcol].map(priority).fillna(9)
        out = out.sort_values(["_priority", "_export_rank_score"], ascending=[True, False]).head(int(max_export_peaks_per_frame))
        out = out.drop(columns=["_priority"], errors="ignore")

    if "lambda_peak_nm" in out.columns:
        out = out.sort_values("lambda_peak_nm").reset_index(drop=True)

    return out.drop(columns=["_export_rank_score"], errors="ignore")


def process_shot_spec(
    shot: int,
    spec: str,
    base_dir: Path,
    cal: pd.DataFrame,
    nist: pd.DataFrame,
    frames: Tuple[int, int],
    species_filter: Optional[List[str]],
    output_dir: Path,
    fit_qualities: Optional[List[str]] = None,
    fit_mode: str = "selected",
    max_peaks_per_frame_override: Optional[int] = None,
    verbose_frames: bool = True,
    rescue_likely_noise: bool = True,
    rescue_thin_peaks: bool = True,
    export_qualities: Optional[List[str]] = None,
    max_noise_export_per_frame: int = 15,
    max_weak_export_per_frame: int = 40,
    max_export_peaks_per_frame: Optional[int] = None,
) -> pd.DataFrame:
    cfg = DEFAULT_CONFIGS[spec].copy()
    if max_peaks_per_frame_override is not None:
        cfg["max_peaks_per_frame"] = int(max_peaks_per_frame_override)
    if fit_qualities is None:
        fit_qualities = ["accepted", "uncertain"]
    fit_qualities = {str(q) for q in fit_qualities}
    fit_mode = str(fit_mode)
    wl_h5, spectra, h5_path = load_h5(base_dir, shot, spec)
    wl, cal_note = apply_calibration(wl_h5, spec, cal)

    a, b = frames
    a = max(0, int(a))
    b = min(spectra.shape[0]-1, int(b))
    rows = []

    for frame in range(a, b+1):
        if verbose_frames:
            print(f"    frame {frame}/{b}", flush=True)
        y = spectra[frame].astype(float)
        peaks_all = detect_candidates_frame(wl, y, cfg)
        peaks_all = add_persistence(peaks_all, wl, spectra, frame, cfg)

        peaks = filter_peaks_for_export(
            peaks_all,
            export_qualities=export_qualities,
            max_noise_export_per_frame=max_noise_export_per_frame,
            max_weak_export_per_frame=max_weak_export_per_frame,
            max_export_peaks_per_frame=max_export_peaks_per_frame,
        )

        if verbose_frames:
            n_acc_all = int(peaks_all.get("auto_quality", pd.Series(dtype=str)).astype(str).eq("accepted").sum()) if not peaks_all.empty else 0
            n_unc_all = int(peaks_all.get("auto_quality", pd.Series(dtype=str)).astype(str).eq("uncertain").sum()) if not peaks_all.empty else 0
            print(f"      candidates={len(peaks_all)} accepted={n_acc_all} uncertain={n_unc_all} exported={len(peaks)}", flush=True)

        for _, p in peaks.iterrows():
            lam = float(p["lambda_peak_nm"])
            quality = str(p.get("auto_quality", p.get("auto_quality_initial", "")))

            # Para que el detector no se quede pegado:
            # por defecto solo ajusta accepted/uncertain. weak/noise se exportan con centro directo.
            if fit_mode == "none":
                fit = fallback_no_fit(lam, p.get("intensity_peak", np.nan), reason="fit_mode_none")
            elif quality in fit_qualities:
                fit = fit_adaptive(wl, y, lam, window=max(0.45, 2*float(cfg["roi_fixed_half_width_nm"])))
            else:
                fit = fallback_no_fit(lam, p.get("intensity_peak", np.nan), reason=f"skipped_quality_{quality}")

            integ = integrate_peak(wl, y, float(fit.get("fit_mu_nm", lam)), fit, cfg)

            nist_candidates, nist_status, involved_species, involved_families = match_nist_for_peak(
                lam=fit.get("fit_mu_nm", lam),
                nist=nist,
                tol_nm=float(cfg["nist_tol_nm"]),
                species_filter=species_filter,
                top_n=8,
            )

            rescue_note = ""
            if rescue_likely_noise:
                new_quality, note = rescue_likely_noise_after_nist(
                    quality=quality,
                    nist_status=nist_status,
                    p=p,
                    integ=integ,
                    cfg=cfg,
                )
                quality = new_quality
                rescue_note += note

            if rescue_thin_peaks:
                new_quality, note = rescue_thin_peak_after_nist(
                    quality=quality,
                    nist_status=nist_status,
                    p=p,
                    integ=integ,
                    cfg=cfg,
                )
                quality = new_quality
                rescue_note += note

            new_quality, note = promote_strong_uncertain_peak(
                quality=quality,
                nist_status=nist_status,
                p=p,
                integ=integ,
                cfg=cfg,
                spec=spec,
            )
            quality = new_quality
            rescue_note += note

            # Estado final automático: combina calidad del peak + NIST/blend.
            if quality in ["likely_noise", "rejected"]:
                final_status = quality
            elif nist_status == "unmatched":
                final_status = f"{quality}_unmatched"
            else:
                final_status = f"{quality}_{nist_status}"

            row = {
                "shot": shot,
                "spectrometer": spec,
                "frame": frame,
                "calibration_note": cal_note,
                "h5_path": str(h5_path),
                "lambda_peak_nm": lam,
                "pixel": int(p["pixel"]),
                "intensity_peak": float(p["intensity_peak"]),
                "auto_quality": quality,
                "auto_status": final_status,
                "auto_score": p.get("auto_score", np.nan),
                "auto_reason": str(p.get("auto_reason", "")) + str(rescue_note),
                "rescue_note": rescue_note,
                "thin_peak_like": bool(pd.to_numeric(p.get("width_px", np.nan), errors="coerce") <= max(1, int(cfg.get("min_width_px", 1)))) if pd.notna(p.get("width_px", np.nan)) else False,
                "thin_peak_policy": "thin_peaks_not_hard_rejected_if_snr_nist_area_or_persistence",
                "persistence_count": p.get("persistence_count", 0),
                "persistence_frames": p.get("persistence_frames", ""),
                "nist_match_status": nist_status,
                "nist_involved_species": involved_species,
                "nist_involved_families": involved_families,
                "nist_candidates_json": json.dumps(nist_candidates, ensure_ascii=False),
                **{k: p.get(k, np.nan) for k in [
                    "baseline_local", "noise_sigma_local", "height_above_baseline",
                    "prominence_local", "snr_height", "snr_prominence", "width_px", "width_nm",
                    "spike_density", "sign_change_density", "context_iqr", "noise_zone_score", "spike_like",
                    "sigma_global"
                ]},
                **fit,
                **integ,
            }
            # Remove arrays if any accidentally present
            row = {k: v for k, v in row.items() if not isinstance(v, (np.ndarray, list, tuple, dict))}
            rows.append(row)

    out = pd.DataFrame(rows)
    spec_dir = output_dir / f"shot_{shot}" / spec
    ensure_dir(spec_dir)
    out.to_csv(spec_dir / f"shot_{shot}_{spec}_auto_peaks.csv", index=False, float_format="%.8g")
    return out


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    gcols = ["shot", "spectrometer"]
    rows = []
    for keys, g in df.groupby(gcols):
        row = {
            "shot": keys[0],
            "spectrometer": keys[1],
            "n_candidates": len(g),
            "n_accepted": int(g["auto_quality"].eq("accepted").sum()),
            "n_uncertain": int(g["auto_quality"].eq("uncertain").sum()),
            "n_weak": int(g["auto_quality"].eq("weak_candidate").sum()),
            "n_noise": int(g["auto_quality"].isin(["likely_noise", "rejected"]).sum()),
            "n_matched_nist": int(~g["nist_match_status"].eq("unmatched").sum()) if False else int((g["nist_match_status"] != "unmatched").sum()),
            "n_pure": int(g["nist_match_status"].eq("pure_line_candidate").sum()),
            "n_blend_same_family": int(g["nist_match_status"].eq("blend_same_family_candidate").sum()),
            "n_blend_mixed_family": int(g["nist_match_status"].eq("blend_mixed_family_candidate").sum()),
            "total_area_positive_accepted_uncertain": float(pd.to_numeric(g[g["auto_quality"].isin(["accepted", "uncertain"])]["area_positive"], errors="coerce").fillna(0).sum()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detector automático robusto de peaks GOLEM.")
    p.add_argument("--shots", nargs="+", type=int, required=True)
    p.add_argument("--spectrometers", nargs="+", choices=list(SPECTROMETERS.keys()), default=list(SPECTROMETERS.keys()))
    p.add_argument("--base_dir", type=str, default=".")
    p.add_argument("--custom_calibration", type=str, required=True)
    p.add_argument("--nist", type=str, required=True)
    p.add_argument("--frames", nargs=2, type=int, default=[0, 20])
    p.add_argument("--species", nargs="*", default=["H", "He", "O", "N", "C", "Fe", "Mo"], help="Especies NIST a considerar.")
    p.add_argument("--output_dir", type=str, default="outputs/auto_peak_detection_v1")
    p.add_argument(
        "--fit_qualities",
        nargs="*",
        default=["accepted", "uncertain"],
        help="Calidades a las que se les hace ajuste adaptativo. Default: accepted uncertain. Agrega weak_candidate si quieres más exhaustivo, pero será más lento."
    )
    p.add_argument(
        "--fit_mode",
        choices=["selected", "none"],
        default="selected",
        help="selected ajusta solo las calidades indicadas; none salta todos los fits y usa integración directa/centro detectado."
    )
    p.add_argument(
        "--max_peaks_per_frame",
        type=int,
        default=None,
        help="Override global para limitar peaks por frame. Útil si un espectrómetro genera demasiados candidatos."
    )
    p.add_argument(
        "--quiet_frames",
        action="store_true",
        help="No imprime progreso frame a frame."
    )
    p.add_argument(
        "--no_rescue_likely_noise",
        action="store_true",
        help="Desactiva rescate de likely_noise cuando tiene match NIST + área/persistencia."
    )
    p.add_argument(
        "--no_rescue_thin_peaks",
        action="store_true",
        help="Desactiva rescate de peaks delgados con NIST/área/persistencia."
    )
    p.add_argument(
        "--export_qualities",
        nargs="*",
        default=["accepted", "uncertain", "weak_candidate", "likely_noise"],
        help="Calidades que se exportan al CSV final. Default: accepted uncertain weak_candidate likely_noise."
    )
    p.add_argument(
        "--max_noise_export_per_frame",
        type=int,
        default=15,
        help="Máximo de likely_noise/rejected exportados por frame para auditoría. Default: 15."
    )
    p.add_argument(
        "--max_weak_export_per_frame",
        type=int,
        default=40,
        help="Máximo de weak_candidate exportados por frame. Default: 40."
    )
    p.add_argument(
        "--max_export_peaks_per_frame",
        type=int,
        default=None,
        help="Máximo total de peaks exportados por frame después del filtro."
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir)
    output_dir = resolve_path(args.output_dir, base_dir)
    ensure_dir(output_dir)

    cal_path = resolve_path(args.custom_calibration, base_dir)
    nist_path = resolve_path(args.nist, base_dir)
    cal = load_calibration(cal_path)
    nist = read_nist(nist_path)

    # Guarda configuración usada para reproducibilidad
    with open(output_dir / "auto_peak_detection_config.json", "w", encoding="utf-8") as f:
        json.dump(DEFAULT_CONFIGS, f, ensure_ascii=False, indent=2)

    parts = []
    for shot in args.shots:
        for spec in args.spectrometers:
            print(f"[INFO] shot={shot} spec={spec}", flush=True)
            try:
                df = process_shot_spec(
                    shot=shot,
                    spec=spec,
                    base_dir=base_dir,
                    cal=cal,
                    nist=nist,
                    frames=(args.frames[0], args.frames[1]),
                    species_filter=args.species,
                    output_dir=output_dir,
                    fit_qualities=args.fit_qualities,
                    fit_mode=args.fit_mode,
                    max_peaks_per_frame_override=args.max_peaks_per_frame,
                    verbose_frames=not args.quiet_frames,
                    rescue_likely_noise=not args.no_rescue_likely_noise,
                    rescue_thin_peaks=not args.no_rescue_thin_peaks,
                    export_qualities=args.export_qualities,
                    max_noise_export_per_frame=args.max_noise_export_per_frame,
                    max_weak_export_per_frame=args.max_weak_export_per_frame,
                    max_export_peaks_per_frame=args.max_export_peaks_per_frame,
                )
                parts.append(df)
                print(f"  peaks: {len(df)}", flush=True)
            except Exception as exc:
                print(f"[WARN] falló shot={shot} spec={spec}: {type(exc).__name__}: {exc}")
                parts.append(pd.DataFrame([{
                    "shot": shot,
                    "spectrometer": spec,
                    "auto_status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }]))

    all_df = pd.concat(parts, ignore_index=True, sort=False) if parts else pd.DataFrame()
    all_csv = output_dir / "all_auto_detected_peaks.csv"
    all_df.to_csv(all_csv, index=False, float_format="%.8g")

    summary = summarize(all_df[all_df.get("auto_status", "") != "error"].copy()) if not all_df.empty else pd.DataFrame()
    summary_csv = output_dir / "auto_detection_summary.csv"
    summary.to_csv(summary_csv, index=False, float_format="%.8g")

    print("[DONE]")
    print(f"  peaks: {all_csv}")
    print(f"  summary: {summary_csv}")
    print(f"  config: {output_dir / 'auto_peak_detection_config.json'}")


if __name__ == "__main__":
    main()
