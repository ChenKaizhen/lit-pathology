"""Recalibrate Beer-Lambert KE/KH and render-only C1 baseline for preprocess_v6.

Uses the exact V6 preprocessing + rightmost fitted C1 peak domain alignment
(C0 log_mode, C1 rightmost_fitted_peak) with reference 21592F (Z150/Z218/Z240)
and reference P0.01/P99.9 normalization.

Fitting set: GlaS train + fluorescence 18453S Z210 (never held-out 19189).
Validation set: GlaS testA/testB + CRC-VAL-HE-7K (NORM/STR/TUM).
"""
from __future__ import annotations

import gc
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from preprocess_v6.background import subtract_background_pair, subtract_c1_haze_pair
from preprocess_v6.config import DEFAULT_CASE, DEFAULT_REFERENCE_STACK_PATH, PACKAGE_ROOT, PipelineConfig
from preprocess_v6.contour_gain import correct_contour_gain_pair
from preprocess_v6.domain_align import align_pair, fit_profile, foreground_mask, sample_pair
from preprocess_v6.io_utils import StitchedVolume, dump_json
from preprocess_v6.normalize_he import E_OD, H_OD, normalize_pair, reference_windows, render_pseudo_he
from preprocess_v6.seam import correct_seam_pair, load_seam_decision
from preprocess_v6.workflow import preparation_key

GLAS_DIR = Path(r"E:\3D_pathology\data_public\GlaS\Warwick QU Dataset (Released 2016_07_08)")
CRC7K_DIR = Path(r"E:\3D_pathology\data_public\CRC-VAL-HE-7K")

BASIS = np.stack([E_OD, H_OD], axis=1).astype(np.float64)
_btb = BASIS.T @ BASIS
_det = float(_btb[0, 0] * _btb[1, 1] - _btb[0, 1] * _btb[1, 0])
_btb_inv = np.array([[_btb[1, 1], -_btb[0, 1]], [-_btb[1, 0], _btb[0, 0]]], dtype=np.float64) / _det
BASIS_PINV = _btb_inv @ BASIS.T

QUANTILES = np.array([0.50, 0.75, 0.90], dtype=np.float64)
STAINS = ("E", "H")
MAX_ROIS_PER_STAIN = 8
PREVIEW_STRIDE = 2
BASELINE_GRID = np.round(np.arange(0.0, 0.4001, 0.005), 3)
OD_FLOOR = 0.05
RATIO_EPS = 0.05
FL_SPECS = (("18453S", DEFAULT_CASE, (210,), PACKAGE_ROOT / "assets/seam_18453S.json", False),)


def first_four(pair, pixel_um: float, decision: dict | None, cfg: PipelineConfig):
    """Run V6 stages 1-4 in memory (no stage TIFF writes) and return dehazed pair, samples, fg mask."""
    seam, seam_d = correct_seam_pair(pair, pixel_um, decision=decision, cfg=cfg.seam)
    bg, bg_d = subtract_background_pair(seam, pixel_um, cfg.background)
    del seam
    dist, maps, dist_d = correct_contour_gain_pair(bg, pixel_um, cfg.contour_gain)
    del bg
    dehazed, haze_d = subtract_c1_haze_pair(dist, pixel_um, cfg.c1_haze)
    del dist
    mask = foreground_mask(maps)
    samples = sample_pair(dehazed, mask, maps["stride"], cfg.domain_align)
    details = dict(seam=seam_d, background=bg_d, distance=dist_d, c1_haze=haze_d)
    return dehazed, samples, details, mask


def load_or_build_v6_reference(cfg: PipelineConfig, z_indices=(150, 218, 240)) -> dict:
    """Load cached V6 reference JSON in assets/ or build it in memory (no multi-GB TIFFs)."""
    key = preparation_key(cfg)
    ref_path = PACKAGE_ROOT / "assets" / f"reference_21592F_v6_peak_{key[:12]}.json"
    if ref_path.is_file():
        profile = json.loads(ref_path.read_text(encoding="utf-8"))
        if profile.get("preparation_key") == key:
            print(f"[calibrate_v6] Using cached reference: {ref_path}", flush=True)
            return profile

    vol = StitchedVolume(str(DEFAULT_REFERENCE_STACK_PATH))
    decision = load_seam_decision(PACKAGE_ROOT / "assets/seam_21592F.json")
    samples, layers = [[], []], []
    for z in z_indices:
        print(f"[calibrate_v6] Reference 21592F Z{z}", flush=True)
        raw = [vol.read(z, 0), vol.read(z, 1)]
        dehazed, selected, details, _ = first_four(raw, vol.pixel_um, decision, cfg)
        for c in (0, 1):
            samples[c].append(selected[c])
        layers.append(dict(z=int(z), **details))
        del raw, dehazed, selected
        gc.collect()
    profile = fit_profile([np.concatenate(s) for s in samples], cfg.domain_align, cfg.normalize)
    profile.update(
        input_path=str(DEFAULT_REFERENCE_STACK_PATH),
        selected_z=list(z_indices),
        scope="fixed_three_layer_reference_v6_rightmost_peak",
        preparation_key=key,
        config=cfg.to_dict(),
        layers=layers,
        reference_file=str(ref_path),
    )
    dump_json(ref_path, profile)
    print(f"[calibrate_v6] Built and saved reference: {ref_path}", flush=True)
    return profile


def stain_log_ratio(signal: np.ndarray, tissue: np.ndarray) -> float | None:
    valid = tissue & np.all(np.isfinite(signal), axis=-1)
    if valid.sum() < 128:
        return None
    s = signal[valid]
    return float(np.median(np.log10((s[:, 1] + RATIO_EPS) / (s[:, 0] + RATIO_EPS))))


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def stain_coefficients(od: np.ndarray) -> np.ndarray:
    full = od @ BASIS_PINV.T
    e = np.maximum(0.0, od @ BASIS[:, 0] / (BASIS[:, 0] @ BASIS[:, 0]))
    h = np.maximum(0.0, od @ BASIS[:, 1] / (BASIS[:, 1] @ BASIS[:, 1]))
    candidates = np.stack(
        (
            np.stack((e, np.zeros_like(e)), axis=1),
            np.stack((np.zeros_like(h), h), axis=1),
        ),
        axis=1,
    )
    losses = np.sum((candidates @ BASIS.T - od[:, None, :]) ** 2, axis=2)
    use = np.any(full < 0.0, axis=1)
    full[use] = candidates[np.arange(len(od)), losses.argmin(axis=1)][use]
    return full


def he_signal(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pixels = rgb.reshape(-1, 3).astype(np.float64)
    neutral_white = (pixels.min(axis=1) >= 225) & (np.ptp(pixels, axis=1) <= 15)
    white = np.median(pixels[neutral_white], axis=0) if neutral_white.sum() >= 64 else np.full(3, 255.0)
    od = -np.log(np.clip(pixels / white, 1.0 / 255.0, 1.0))
    signal = stain_coefficients(od).reshape(rgb.shape[:2] + (2,))
    tissue = (np.linalg.norm(od, axis=1) > 0.15).reshape(rgb.shape[:2])
    return signal, tissue


def select_regions(signal: np.ndarray, tissue: np.ndarray) -> dict[str, np.ndarray]:
    valid = tissue & np.all(np.isfinite(signal), axis=-1)
    if valid.sum() < 128:
        return {}
    signal_scale = np.quantile(signal[valid], 0.90, axis=0)
    if np.any(signal_scale <= 0):
        return {}
    h, w = valid.shape
    size = max(12, min(112, min(h, w) // 8))
    candidates = []
    for y in range(0, h - size + 1, size):
        for x in range(0, w - size + 1, size):
            sl = (slice(y, y + size), slice(x, x + size))
            inside = valid[sl]
            if inside.mean() < 0.65:
                continue
            values = signal[sl][inside]
            medians = np.median(values, axis=0) / signal_scale
            contrast = float(np.log((medians[0] + 0.01) / (medians[1] + 0.01)))
            candidates.append((values, medians, contrast))
    summaries: dict[str, np.ndarray] = {}
    for i, stain in enumerate(STAINS):
        sign = 1 if i == 0 else -1
        ranked = sorted(
            (item for item in candidates if sign * item[2] >= 0.20 and item[1][i] > 0.15),
            key=lambda item: sign * item[2],
            reverse=True,
        )
        tile_stats, cross_stats = [], []
        for values, _, _ in ranked:
            stats = np.quantile(values[:, i], QUANTILES)
            if stats[0] > 0:
                tile_stats.append(stats)
                cross_stats.append(np.quantile(values[:, 1 - i], QUANTILES))
            if len(tile_stats) == MAX_ROIS_PER_STAIN:
                break
        if tile_stats:
            summaries[stain] = np.median(tile_stats, axis=0)
            if stain == "E":
                summaries["E_H"] = np.median(cross_stats, axis=0)
    return summaries


def public_image_paths() -> dict[str, list[Path]]:
    glas_files = sorted(
        p for p in GLAS_DIR.rglob("*")
        if p.is_file()
        and re.fullmatch(r"(train|testA|testB)_\d+", p.stem, re.I)
        and p.suffix.lower() in (".bmp", ".png", ".tif", ".tiff")
    )
    unique_glas = {}
    for p in glas_files:
        unique_glas.setdefault(p.stem.lower(), p)
    glas_train = [p for k, p in unique_glas.items() if k.startswith("train_")]
    glas_test = [p for k, p in unique_glas.items() if k.startswith(("testa_", "testb_"))]

    crc_paths = []
    if CRC7K_DIR.exists():
        for cls in ("NORM", "STR", "TUM"):
            cls_files = sorted((CRC7K_DIR / cls).glob("*.tif"))
            step = max(1, len(cls_files) // 40)
            crc_paths.extend(cls_files[::step][:40])
    return dict(glas_train=glas_train, glas_test=glas_test, crc7k=crc_paths)


def _collect_he_groups() -> tuple[dict[tuple[str, str], list[np.ndarray]], dict[str, list[float]]]:
    paths_by_domain = public_image_paths()
    groups: dict[tuple[str, str], list[np.ndarray]] = {
        (dom, s): [] for dom in ("glas_train", "glas_test", "crc7k") for s in STAINS + ("E_H",)
    }
    ratios: dict[str, list[float]] = {dom: [] for dom in ("glas_train", "glas_test", "crc7k")}
    for dom, paths in paths_by_domain.items():
        for p in paths:
            sig, tissue = he_signal(load_rgb(p))
            for stain, summary in select_regions(sig, tissue).items():
                groups[(dom, stain)].append(summary)
            r = stain_log_ratio(sig, tissue)
            if r is not None:
                ratios[dom].append(r)
    return groups, ratios


def _process_fl_plane(
    vol_path: str | Path,
    z: int,
    seam_path: Path | None,
    cfg: PipelineConfig,
    ref: dict,
    *,
    is_reference: bool,
) -> tuple[dict[str, np.ndarray], dict, list[np.ndarray], np.ndarray]:
    vol = StitchedVolume(str(vol_path))
    decision = load_seam_decision(seam_path) if seam_path is not None else None
    raw = [vol.read(z, 0), vol.read(z, 1)]
    corrected, samples, _, fg_work = first_four(raw, vol.pixel_um, decision, cfg)
    del raw
    if is_reference:
        aligned = corrected
        scales = [1.0, 1.0]
        src = ref
    else:
        src = fit_profile(samples, cfg.domain_align, cfg.normalize)
        aligned, scales = align_pair(corrected, src, ref)
        del corrected
    windows = reference_windows(ref)
    norm = normalize_pair(
        [aligned[0][::PREVIEW_STRIDE, ::PREVIEW_STRIDE], aligned[1][::PREVIEW_STRIDE, ::PREVIEW_STRIDE]],
        windows,
        clip=cfg.pseudo_he.clip_normalized,
    )
    del aligned
    gc.collect()
    sig = np.stack([np.maximum(norm[0], 0.0), np.maximum(norm[1], 0.0)], axis=-1).astype(np.float64)
    h_ds, w_ds = sig.shape[:2]
    fg_ds = np.asarray(
        Image.fromarray(fg_work.astype(np.uint8) * 255).resize((w_ds, h_ds), Image.NEAREST)
    ) > 0
    tissue = fg_ds & np.isfinite(sig[..., 0]) & np.isfinite(sig[..., 1]) & ((sig[..., 0] > 0.0) | (sig[..., 1] > 0.0))
    align_info = dict(
        scales=[float(s) for s in scales],
        c0_source_anchor=float(src["channels"][0]["anchor"]),
        c0_ref_anchor=float(ref["channels"][0]["anchor"]),
        c1_source_anchor=float(src["channels"][1]["anchor"]),
        c1_ref_anchor=float(ref["channels"][1]["anchor"]),
        c1_source_p95=float(src["channels"][1]["p95"]),
        c1_ref_p95=float(ref["channels"][1]["p95"]),
        c1_source_peak_fit=src["channels"][1].get("peak_fit", {}).get("selected"),
        c1_ref_peak_fit=ref["channels"][1].get("peak_fit", {}).get("selected"),
    )
    return select_regions(sig, tissue), align_info, norm, tissue


def fit_kh_baseline(
    he_h: np.ndarray,
    he_eh: np.ndarray,
    fl_h: np.ndarray,
    fl_eh: np.ndarray,
    strength: float,
) -> dict:
    he = np.concatenate([he_h, he_eh])
    log_he = np.log(np.maximum(he, OD_FLOOR))
    best, table = None, []
    for b in BASELINE_GRID:
        fl = np.maximum(np.concatenate([fl_h, fl_eh]) - b, 0.0)
        if np.any(fl[:3] <= 0):
            continue
        kh = float(np.exp(np.median(np.log(he[:3]) - np.log(strength * fl[:3]))))
        od = np.log(np.maximum(strength * kh * fl, OD_FLOOR))
        err = float(np.mean(np.abs(od - log_he)))
        table.append(dict(baseline=float(b), kh=kh, err=err))
        if best is None or err < best["err"]:
            best = table[-1]
    return dict(best=best, grid=table)


def calibrate(cfg: PipelineConfig | None = None) -> dict:
    cfg = cfg or PipelineConfig()
    ref = load_or_build_v6_reference(cfg)
    windows = reference_windows(ref)
    strength = float(cfg.pseudo_he.strength)
    old = dict(ke=float(cfg.pseudo_he.ke), kh=float(cfg.pseudo_he.kh), baseline=float(cfg.pseudo_he.c1_baseline))

    groups, ratios = _collect_he_groups()
    for s in STAINS + ("E_H",):
        groups[("fl_fit", s)] = []

    per_plane = []
    cached_norm = []
    for name, path, zs, seam_p, is_ref in FL_SPECS:
        for z in zs:
            print(f"[calibrate_v6] Processing {name} Z{z}", flush=True)
            summaries, align_info, norm, tissue = _process_fl_plane(
                path, z, seam_p, cfg, ref, is_reference=is_ref
            )
            for stain, s in summaries.items():
                groups[("fl_fit", stain)].append(s)
            per_plane.append(dict(case=name, z=z, align=align_info, summaries={k: v.tolist() for k, v in summaries.items()}))
            cached_norm.append((name, z, norm, tissue))

    def med(dom: str, stain: str) -> np.ndarray:
        arr = groups[(dom, stain)]
        if not arr:
            raise RuntimeError(f"No usable ROIs for ({dom}, {stain})")
        return np.median(arr, axis=0)

    fl_e, fl_h, fl_eh = med("fl_fit", "E"), med("fl_fit", "H"), med("fl_fit", "E_H")
    ke = float(np.exp(np.median(np.log(med("glas_train", "E")) - np.log(strength * fl_e))))
    fit = fit_kh_baseline(med("glas_train", "H"), med("glas_train", "E_H"), fl_h, fl_eh, strength)
    kh, b = fit["best"]["kh"], fit["best"]["baseline"]

    def render_od(stain: str, gains: dict) -> np.ndarray:
        if stain == "E":
            return strength * gains["ke"] * fl_e
        x = fl_h if stain == "H" else fl_eh
        return strength * gains["kh"] * np.maximum(x - gains["baseline"], 0.0)

    new = dict(ke=ke, kh=kh, baseline=b)
    evaluations = []
    for stain in ("E", "H", "E_H"):
        for he_dom in ("glas_train", "glas_test", "crc7k"):
            if not groups[(he_dom, stain)]:
                continue
            he_q = med(he_dom, stain)
            row = dict(stain=stain, he_domain=he_dom, he_quantiles=he_q.tolist())
            for tag, gains in (("old", old), ("new", new)):
                od = render_od(stain, gains)
                row[f"{tag}_od_quantiles"] = od.tolist()
                row[f"{tag}_abs_log_err"] = float(
                    np.mean(np.abs(np.log(np.maximum(od, OD_FLOOR)) - np.log(np.maximum(he_q, OD_FLOOR))))
                )
            evaluations.append(row)

    ratio_summary = {
        dom: dict(
            n=len(v),
            p25=float(np.percentile(v, 25)),
            p50=float(np.median(v)),
            p75=float(np.percentile(v, 75)),
        )
        for dom, v in ratios.items()
        if v
    }
    pooled = ratios["glas_test"] + ratios["crc7k"]
    criterion = dict(
        metric="median log10((H+0.05)/(E+0.05)) over tissue pixels",
        domains="glas_test + crc7k per-image medians",
        low=float(np.percentile(pooled, 25)),
        high=float(np.percentile(pooled, 75)),
    )

    # Check pre-registered color balance on rendered FL image for old vs new KE/KH.
    fl_color_check = []
    for name, z, norm, tissue in cached_norm:
        entry = dict(case=name, z=z)
        for tag, gains in (("old", old), ("new", new)):
            pseudo_cfg = PipelineConfig().pseudo_he
            pseudo_cfg.ke = round(gains["ke"], 3)
            pseudo_cfg.kh = round(gains["kh"], 3)
            pseudo_cfg.c1_baseline = round(gains["baseline"], 3)
            pseudo_cfg.strength = strength
            rgb = render_pseudo_he(norm, cfg=pseudo_cfg, already_normalized=True)
            sig_rgb, tissue_rgb = he_signal(rgb)
            r = stain_log_ratio(sig_rgb, tissue & tissue_rgb)
            verdict = "in-range"
            if r is not None:
                if r < criterion["low"]:
                    verdict = "pink-shifted"
                elif r > criterion["high"]:
                    verdict = "purple-shifted"
            entry[tag] = dict(stain_log_ratio=r, verdict=verdict)
        fl_color_check.append(entry)

    return dict(
        pipeline="preprocess_v6_rightmost_fitted_peak",
        reference_preparation_key=ref["preparation_key"],
        reference_file=ref.get("reference_file"),
        reference_windows=windows,
        strength=strength,
        fl_planes=[f"{n} Z{z}" for n, _, zs, _, _ in FL_SPECS for z in zs],
        old=old,
        calibrated_ke=round(ke, 3),
        calibrated_kh=round(kh, 3),
        calibrated_c1_baseline=round(b, 3),
        baseline_fit=fit,
        quantiles=QUANTILES.tolist(),
        roi_counts={f"{d}:{s}": len(v) for (d, s), v in groups.items()},
        per_plane=per_plane,
        evaluations=evaluations,
        he_stain_ratio=ratio_summary,
        stain_ratio_criterion=criterion,
        fl_color_check=fl_color_check,
    )


def _make_output_dir() -> Path:
    base = PACKAGE_ROOT.parent / "outputs" / datetime.now().strftime("%Y%m%d")
    base.mkdir(parents=True, exist_ok=True)
    for idx in range(1, 100):
        cand = base / f"kekh_v6_calibration_{idx:02d}"
        if not cand.exists():
            cand.mkdir(parents=True)
            return cand
    raise RuntimeError("Could not allocate output directory")


if __name__ == "__main__":
    print("sys.executable:", sys.executable, flush=True)
    result = calibrate()
    out_dir = _make_output_dir()
    out_json = out_dir / "calibration.json"
    dump_json(out_json, result)
    print(f"\nSaved calibration to: {out_json}", flush=True)
    print(f"Old (V5 P95):  KE={result['old']['ke']:.3f}, KH={result['old']['kh']:.3f}, b={result['old']['baseline']:.3f}")
    print(f"New (V6 peak): KE={result['calibrated_ke']:.3f}, KH={result['calibrated_kh']:.3f}, b={result['calibrated_c1_baseline']:.3f}")
    print("Alignment info:", json.dumps(result["per_plane"][0]["align"], indent=2))
    print("Color check (GlaS test + CRC-7K IQR):", result["stain_ratio_criterion"])
    print("FL color check:", json.dumps(result["fl_color_check"], indent=2))
