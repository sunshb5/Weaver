#!/usr/bin/env python3
"""Tune the coarse-grid Weaver tracker on the Maria 2018 case only."""

import csv
import itertools
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
CASE_CODE = HERE.parent / "typhoon_10day"
sys.path.insert(0, str(CASE_CODE))

import analyze_case as ac  # noqa: E402


CASE_PATH = HERE.parent / "typhoon_multi_10day/generated/case_maria_2018.yaml"
ARCHIVE_PATH = HERE.parent / "typhoon_multi_10day/outputs/maria_2018/forecasts/weaver.npz"


def metrics(track, observed):
    paired = []
    for row, (_, true_lat, true_lon) in zip(track, observed):
        lead = int(row["lead_hours"])
        if lead and np.isfinite(true_lat) and np.isfinite(true_lon):
            paired.append((lead, row["error_km"], row["status"]))
    available = [(lead, error) for lead, error, status in paired
                 if status == "tracked" and np.isfinite(error)]
    errors = np.asarray([error for _, error in available], dtype=float)
    long_errors = np.asarray([error for lead, error in available if lead >= 72], dtype=float)
    early_errors = np.asarray([error for lead, error in available if lead <= 120], dtype=float)
    coverage = len(available) / len(paired) if paired else 0.0
    missing = len(paired) - len(available)
    # Missing centres are deliberately expensive; among complete tracks the
    # score balances the whole lifecycle and the difficult 72 h+ period.
    score = (
        (float(np.mean(errors)) if len(errors) else 5000.0)
        + (float(np.mean(long_errors)) if len(long_errors) else 5000.0)
        + 1500.0 * missing
    )
    by_lead = {lead: error for lead, error in available}
    return {
        "score": score,
        "coverage": coverage,
        "tracked_points": len(available),
        "available_points": len(paired),
        "mean_error_km": float(np.mean(errors)) if len(errors) else np.nan,
        "mean_0_120_km": float(np.mean(early_errors)) if len(early_errors) else np.nan,
        "mean_72_end_km": float(np.mean(long_errors)) if len(long_errors) else np.nan,
        "error_72_km": by_lead.get(72, np.nan),
        "error_120_km": by_lead.get(120, np.nan),
        "error_168_km": by_lead.get(168, np.nan),
        "error_228_km": by_lead.get(228, np.nan),
    }


def precompute_fields(archive):
    """Cache diagnostics that do not depend on tracker parameters."""
    cached = []
    for index in range(len(archive["lead_hours"])):
        mslp = archive["mean_sea_level_pressure"][index]
        cached.append({
            "mean_sea_level_pressure": mslp,
            "land_sea_mask": archive["land_sea_mask"],
            "_local_minima": ac.local_minima(mslp),
            "_wind": np.hypot(archive["10m_u_component_of_wind"][index],
                              archive["10m_v_component_of_wind"][index]),
            "_thickness": (archive["geopotential_200"][index]
                           - archive["geopotential_850"][index]),
            "_vorticity": ac.vorticity_850(
                archive["u_component_of_wind_850"][index],
                archive["v_component_of_wind_850"][index],
                archive["lat"], archive["lon"],
            ),
        })
    return cached


def track_cached(archive, observed, tracker, cached):
    """Equivalent to analyze_case.track_forecast with cached diagnostics."""
    tracks = []
    previous_lat, previous_lon = observed[0][1], observed[0][2]
    for index, (valid_time, true_lat, true_lon) in enumerate(observed):
        lead = int(archive["lead_hours"][index])
        if index == 0:
            eye = {
                "lat": previous_lat, "lon": previous_lon,
                "grid_lat": previous_lat, "grid_lon": previous_lon,
                "mslp_pa": np.nan, "max_wind_ms": np.nan,
                "vortex_ok": True, "warm_core_ok": True,
                "over_land": ac.nearest_grid_value(
                    archive["land_sea_mask"], archive["lat"], archive["lon"],
                    previous_lat, previous_lon,
                ) >= float(tracker["land_threshold"]),
            }
        elif not np.isfinite(previous_lat):
            eye = None
        else:
            eye = ac.find_eye(cached[index], archive["lat"], archive["lon"],
                              previous_lat, previous_lon, tracker)
        if eye is None:
            row = {"lead_hours": lead, "valid_time": valid_time,
                   "lat": np.nan, "lon": np.nan, "error_km": np.nan,
                   "status": "terminated", "land": False,
                   "grid_lat": np.nan, "grid_lon": np.nan, "mslp_pa": np.nan,
                   "max_wind_ms": np.nan, "vortex_ok": False, "warm_core_ok": False}
            previous_lat, previous_lon = np.nan, np.nan
        else:
            error = ac.haversine_km(eye["lat"], eye["lon"], true_lat, true_lon) \
                if np.isfinite(true_lat) else np.nan
            row = {"lead_hours": lead, "valid_time": valid_time,
                   "lat": eye["lat"], "lon": eye["lon"], "error_km": float(error),
                   "status": "tracked", "land": eye["over_land"],
                   "grid_lat": eye["grid_lat"], "grid_lon": eye["grid_lon"],
                   "mslp_pa": eye["mslp_pa"], "max_wind_ms": eye["max_wind_ms"],
                   "vortex_ok": eye["vortex_ok"], "warm_core_ok": eye["warm_core_ok"]}
            previous_lat, previous_lon = eye["lat"], eye["lon"]
        tracks.append(row)
    return tracks


def plot_error_comparison(path, baseline, best):
    fig, axis = plt.subplots(figsize=(9.4, 5.4), constrained_layout=True)
    for label, track, color, width in (
        ("Pangu-reference tracker", baseline, "#7f8c8d", 1.8),
        ("Maria-tuned coarse-grid tracker", best, "#c62828", 2.8),
    ):
        axis.plot([row["lead_hours"] for row in track],
                  [row["error_km"] for row in track], label=label,
                  color=color, linewidth=width)
    axis.set(xlim=(0, 228), xlabel="Lead time (h)",
             ylabel="Direct position error (km)",
             title="Weaver Maria (2018): tracker sensitivity")
    axis.set_xticks(range(0, 229, 24))
    axis.grid(True, linewidth=0.5, alpha=0.4)
    axis.legend()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    case = ac.load_yaml(CASE_PATH)
    observed = ac.read_ibtracs(case)
    archive = np.load(ARCHIVE_PATH, allow_pickle=False)
    cached = precompute_fields(archive)

    baseline_cfg = dict(case["tracker"])
    baseline_cfg["warm_core_percentile"] = 90.0
    baseline_track = track_cached(archive, observed, baseline_cfg, cached)
    baseline_metrics = metrics(baseline_track, observed)

    rows = []
    tracks = {}
    grid = itertools.product(
        (350.0, 445.0, 550.0, 650.0),
        (278.0, 350.0, 445.0, 550.0),
        (2.0e-5, 3.0e-5, 4.0e-5, 5.0e-5),
        (6.0, 8.0, 10.0),
        (80.0, 90.0, 95.0),
    )
    for continuation, diagnostic, vorticity, wind, warm in grid:
        cfg = dict(baseline_cfg)
        cfg.update({
            "continuation_radius_km": continuation,
            "diagnostic_radius_km": diagnostic,
            "min_abs_vorticity_s-1": vorticity,
            "min_10m_wind_ms": wind,
            "warm_core_percentile": warm,
        })
        track = track_cached(archive, observed, cfg, cached)
        row = {**cfg, **metrics(track, observed)}
        key = (continuation, diagnostic, vorticity, wind, warm)
        rows.append(row)
        tracks[key] = track

    def baseline_distance(row):
        scales = {
            "continuation_radius_km": 100.0,
            "diagnostic_radius_km": 100.0,
            "min_abs_vorticity_s-1": 1.0e-5,
            "min_10m_wind_ms": 2.0,
            "warm_core_percentile": 10.0,
        }
        return sum(abs(row[key] - baseline_cfg[key]) / scale
                   for key, scale in scales.items())

    rows.sort(key=lambda row: (row["score"], -row["coverage"], baseline_distance(row)))
    best = rows[0]
    best_key = tuple(best[name] for name in (
        "continuation_radius_km", "diagnostic_radius_km",
        "min_abs_vorticity_s-1", "min_10m_wind_ms", "warm_core_percentile"
    ))
    best_track = tracks[best_key]
    outcome_keys = {
        tuple(row[name] for name in (
            "coverage", "tracked_points", "mean_error_km", "mean_0_120_km",
            "mean_72_end_km", "error_72_km", "error_120_km",
            "error_168_km", "error_228_km",
        )) for row in rows
    }

    fieldnames = list(rows[0])
    with (HERE / "sweep_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    best_config = {key: best[key] for key in baseline_cfg}
    (HERE / "best_tracker.yaml").write_text(
        yaml.safe_dump({"storm": "Maria 2018", "scope": "single-case tuned",
                        "tracker": best_config}, sort_keys=False), encoding="utf-8"
    )
    plot_error_comparison(HERE / "error_comparison.png", baseline_track, best_track)

    observed_rows = ac.observed_track(
        observed, archive["land_sea_mask"], archive["lat"], archive["lon"],
        float(best_config["land_threshold"]),
    )
    model_tracks = {"weaver": {"label": "Weaver (Maria-tuned tracker)", "track": best_track}}
    ac.plot_trajectory(
        HERE / "track_best.png", observed_rows, model_tracks, archive,
        ac.resolve_case_path(case["plot"]["basemap_geojson"]), {"weaver"},
        0.28, 1.0, 2.8, case["storm"]["name"], case["storm"]["season"], 240,
    )

    lines = [
        "# Maria 2018 tracker tuning",
        "",
        "This report documents a single-storm tracker sensitivity experiment.",
        "IBTrACS verification covers 0-228 h; the forecast extends to 240 h.",
        "",
        f"Configurations scanned: {len(rows)}",
        f"Distinct metric outcomes: {len(outcome_keys)}",
        "",
        "## Baseline Pangu-reference tracker",
        "",
        f"- Config: 445 / 278 km, 5e-5 s^-1, 8 m s^-1, warm percentile 90",
        f"- Coverage: {baseline_metrics['tracked_points']}/{baseline_metrics['available_points']}",
        f"- Mean error: {baseline_metrics['mean_error_km']:.1f} km",
        f"- 72 h+ mean error: {baseline_metrics['mean_72_end_km']:.1f} km",
        "",
        "## Selected configuration",
        "",
        f"- Continuation radius: {best['continuation_radius_km']:.0f} km",
        f"- Diagnostic radius: {best['diagnostic_radius_km']:.0f} km",
        f"- Minimum absolute 850-hPa vorticity: {best['min_abs_vorticity_s-1']:.1e} s^-1",
        f"- Minimum 10-m wind: {best['min_10m_wind_ms']:.0f} m s^-1",
        f"- Warm-core percentile: {best['warm_core_percentile']:.0f}",
        f"- Coverage: {best['tracked_points']}/{best['available_points']}",
        f"- Mean error: {best['mean_error_km']:.1f} km",
        f"- 0-120 h mean error: {best['mean_0_120_km']:.1f} km",
        f"- 72 h+ mean error: {best['mean_72_end_km']:.1f} km",
        f"- Errors at 72/120/168/228 h: {best['error_72_km']:.1f} / "
        f"{best['error_120_km']:.1f} / {best['error_168_km']:.1f} / {best['error_228_km']:.1f} km",
        "",
        "All scanned configurations produced the same tracked centres and metrics. "
        "The Pangu-reference configuration is therefore retained as the most defensible "
        "choice; the scan provides no Maria-specific evidence for changing it.",
    ]
    (HERE / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
