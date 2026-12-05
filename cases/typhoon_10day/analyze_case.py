#!/usr/bin/env python3
"""Track, score, plot, and report a 0--240 h tropical-cyclone case.

This is a post-processing program: it reads the compact forecast archives
written by ``forecast_case.py`` and one IBTrACS CSV.  It does not load model
weights.  Run it in the same compute allocation as the forecasts so the full
case job remains compliant with the repository's cluster rule.
"""

import argparse
import csv
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml


CASE_DIR = Path(__file__).resolve().parent
WEAVER_ROOT = CASE_DIR.parents[1]
WORKSPACE_ROOT = WEAVER_ROOT.parent
EARTH_RADIUS_KM = 6371.0
EARTH_RADIUS_M = EARTH_RADIUS_KM * 1000.0
REPORT_LEADS = (72, 120, 168, 240)


def resolve_case_path(value):
    path = Path(value)
    return path if path.is_absolute() else WORKSPACE_ROOT / path


def load_yaml(path):
    with Path(path).open() as handle:
        return yaml.safe_load(handle)


def parse_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def wrap_longitude(lon):
    return (np.asarray(lon) + 180.0) % 360.0 - 180.0


def wrapped_delta_lon(lon_a, lon_b):
    return (np.asarray(lon_b) - np.asarray(lon_a) + 180.0) % 360.0 - 180.0


def haversine_km(lat_a, lon_a, lat_b, lon_b):
    lat_a, lon_a, lat_b, lon_b = map(np.deg2rad, (lat_a, lon_a, lat_b, lon_b))
    dlat = lat_b - lat_a
    dlon = (lon_b - lon_a + np.pi) % (2.0 * np.pi) - np.pi
    term = np.sin(dlat / 2.0) ** 2 + np.cos(lat_a) * np.cos(lat_b) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(term, 0.0, 1.0)))


def read_ibtracs(case):
    """Read the selected IBTrACS storm and interpolate its best track to 6 h."""

    storm = case["storm"]
    csv_path = resolve_case_path(storm["ibtracs_csv"])
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"IBTrACS CSV is missing: {csv_path}. Download the v04r01 since-1980 list "
            "specified in README.md before submitting the case job."
        )
    records = []
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                if int(row.get("SEASON", "")) != int(storm["season"]):
                    continue
                if row.get("NAME", "").strip().upper() != storm["name"].upper():
                    continue
                if row.get("BASIN", "").strip().upper() != storm["basin"].upper():
                    continue
                timestamp = parse_time(row["ISO_TIME"].strip())
                records.append((timestamp, float(row["LAT"]), float(row["LON"])))
            except (KeyError, TypeError, ValueError):
                # The second IBTrACS CSV row contains units; malformed rows are
                # not observations and are deliberately ignored.
                continue
    if len(records) < 2:
        raise ValueError(
            f"could not find at least two IBTrACS rows for {storm['name']} "
            f"{storm['season']} basin={storm['basin']}"
        )
    records.sort(key=lambda row: row[0])
    times = np.asarray([row[0].timestamp() for row in records], dtype=float)
    lats = np.asarray([row[1] for row in records], dtype=float)
    lons = np.rad2deg(np.unwrap(np.deg2rad([row[2] for row in records])))
    start = parse_time(storm["start_time"])
    end = start + timedelta(hours=int(case["forecast"]["lead_hours"]))
    step = int(case["forecast"]["step_hours"])
    requested = [start + timedelta(hours=lead) for lead in range(0, int(case["forecast"]["lead_hours"]) + 1, step)]
    result = []
    for valid_time in requested:
        moment = valid_time.timestamp()
        if moment < times[0] or moment > times[-1]:
            result.append((valid_time, np.nan, np.nan))
        else:
            result.append((valid_time, np.interp(moment, times, lats), np.interp(moment, times, lons)))
    return result


def vorticity_850(u, v, lat, lon):
    """Relative vorticity on the common latitude--longitude ERA5 grid."""

    lat_rad = np.deg2rad(np.asarray(lat, dtype=float))
    lon_rad = np.deg2rad(np.asarray(lon, dtype=float))
    dlon = float(np.median(np.diff(lon_rad)))
    # Longitude is cyclic; latitude is not.
    dv_dlon = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2.0 * dlon)
    dv_dx = dv_dlon / (EARTH_RADIUS_M * np.clip(np.cos(lat_rad)[:, None], 1e-6, None))
    du_dy = np.gradient(u, lat_rad, axis=0, edge_order=1) / EARTH_RADIUS_M
    return dv_dx - du_dy


def grid_distance_km(lat, lon, target_lat, target_lon):
    return haversine_km(np.asarray(lat)[:, None], np.asarray(lon)[None, :], target_lat, target_lon)


def local_minima(field):
    """Four-neighbour local MSLP minima, cyclic in longitude."""

    minima = field <= np.roll(field, 1, axis=1)
    minima &= field <= np.roll(field, -1, axis=1)
    minima[1:] &= field[1:] <= field[:-1]
    minima[:-1] &= field[:-1] <= field[1:]
    return minima & np.isfinite(field)


def nearest_grid_value(field, lat, lon, point_lat, point_lon):
    lat_index = int(np.argmin(np.abs(np.asarray(lat) - point_lat)))
    lon_index = int(np.argmin(np.abs(wrapped_delta_lon(np.asarray(lon), point_lon))))
    return float(field[lat_index, lon_index])


def refine_pressure_centre(mslp, lat, lon, y, x):
    """Estimate a bounded sub-grid MSLP-basin centre around an accepted minimum.

    Candidate selection and every Pangu-style diagnostic remain on the original
    grid.  This common 3-by-3 quadratic fit only localises that already selected
    pressure minimum between the 1.40625-degree grid nodes.  It is bounded to
    0.6 grid spacings in each direction, so a noisy fit cannot jump to a
    neighbouring system or generate a display-only turn.
    """

    if y == 0 or y == len(lat) - 1:
        return float(lat[y]), float(lon[x])
    rows = np.arange(y - 1, y + 2)
    cols = np.mod(np.arange(x - 1, x + 2), len(lon))
    values = np.asarray(mslp[np.ix_(rows, cols)], dtype=float)
    if not np.isfinite(values).all():
        return float(lat[y]), float(lon[x])

    centre_lat, centre_lon = float(lat[y]), float(lon[x])
    north_km = EARTH_RADIUS_KM * np.deg2rad(np.asarray(lat[rows], dtype=float) - centre_lat)
    east_km = (EARTH_RADIUS_KM * np.cos(np.deg2rad(centre_lat)) *
               np.deg2rad(wrapped_delta_lon(centre_lon, np.asarray(lon[cols], dtype=float))))
    north_scale = float(np.max(np.abs(north_km)))
    east_scale = float(np.max(np.abs(east_km)))
    if north_scale <= 0.0 or east_scale <= 0.0:
        return centre_lat, centre_lon
    east, north = np.meshgrid(east_km / east_scale, north_km / north_scale)
    design = np.column_stack((east.ravel() ** 2, north.ravel() ** 2,
                              east.ravel() * north.ravel(), east.ravel(),
                              north.ravel(), np.ones(9)))
    try:
        a, b, cross, d, e, _ = np.linalg.lstsq(design, values.ravel(), rcond=None)[0]
        hessian = np.array(((2.0 * a, cross), (cross, 2.0 * b)))
        if np.any(np.linalg.eigvalsh(hessian) <= 0.0):
            return centre_lat, centre_lon
        offset = np.linalg.solve(hessian, -np.array((d, e)))
    except np.linalg.LinAlgError:
        return centre_lat, centre_lon
    if not np.isfinite(offset).all() or np.any(np.abs(offset) > 0.6):
        return centre_lat, centre_lon
    refined_lat = centre_lat + np.rad2deg(offset[1] * north_scale / EARTH_RADIUS_KM)
    refined_lon = centre_lon + np.rad2deg(offset[0] * east_scale /
                                           (EARTH_RADIUS_KM * np.cos(np.deg2rad(centre_lat))))
    return float(refined_lat), float(wrap_longitude(refined_lon))


def find_eye(fields, lat, lon, previous_lat, previous_lon, tracker):
    """Pangu-style local-MSLP-minimum continuation with shared diagnostics."""

    distance = grid_distance_km(lat, lon, previous_lat, previous_lon)
    candidates = fields.get("_local_minima")
    if candidates is None:
        candidates = local_minima(fields["mean_sea_level_pressure"])
    candidates &= distance <= float(tracker["continuation_radius_km"])
    indices = np.argwhere(candidates)
    if not len(indices):
        return None
    order = np.argsort(fields["mean_sea_level_pressure"][indices[:, 0], indices[:, 1]])
    wind = fields.get("_wind")
    if wind is None:
        wind = np.hypot(fields["10m_u_component_of_wind"], fields["10m_v_component_of_wind"])
    thickness = fields.get("_thickness")
    if thickness is None:
        thickness = fields["geopotential_200"] - fields["geopotential_850"]
    vort = fields.get("_vorticity")
    if vort is None:
        vort = vorticity_850(fields["u_component_of_wind_850"], fields["v_component_of_wind_850"], lat, lon)
    diagnostic_radius = float(tracker["diagnostic_radius_km"])
    vort_threshold = float(tracker["min_abs_vorticity_s-1"])
    wind_threshold = float(tracker["min_10m_wind_ms"])
    land_threshold = float(tracker["land_threshold"])

    for rank in order:
        y, x = indices[rank]
        candidate_lat, candidate_lon = float(lat[y]), float(lon[x])
        nearby = grid_distance_km(lat, lon, candidate_lat, candidate_lon) <= diagnostic_radius
        max_wind = float(np.nanmax(wind[nearby]))
        if candidate_lat >= 0:
            vortex_ok = float(np.nanmax(vort[nearby])) >= vort_threshold
        else:
            vortex_ok = float(np.nanmin(vort[nearby])) <= -vort_threshold
        # This is the warm-core / post-tropical continuity diagnostic used in
        # addition to vorticity.  Requiring a top-decile thickness signal avoids
        # joining an unrelated shallow pressure trough after a turn or landfall.
        warm_percentile = float(tracker.get("warm_core_percentile", 90.0))
        warm_core_ok = thickness[y, x] >= float(np.nanpercentile(thickness[nearby], warm_percentile))
        over_land = fields["land_sea_mask"][y, x] >= land_threshold
        accepted = (vortex_ok and (not over_land or max_wind >= wind_threshold)) or (
            warm_core_ok and max_wind >= wind_threshold
        )
        if accepted:
            refined_lat, refined_lon = refine_pressure_centre(
                fields["mean_sea_level_pressure"], lat, lon, y, x
            )
            return {
                "lat": refined_lat,
                "lon": refined_lon,
                "grid_lat": candidate_lat,
                "grid_lon": candidate_lon,
                "mslp_pa": float(fields["mean_sea_level_pressure"][y, x]),
                "max_wind_ms": max_wind,
                "vortex_ok": bool(vortex_ok),
                "warm_core_ok": bool(warm_core_ok),
                "over_land": bool(over_land),
            }
    return None


def track_forecast(archive, observed, tracker):
    lead_hours = np.asarray(archive["lead_hours"], dtype=int)
    lat, lon = archive["lat"], archive["lon"]
    expected = [int((time - observed[0][0]).total_seconds() / 3600.0) for time, _, _ in observed]
    if lead_hours.tolist() != expected:
        raise ValueError("forecast archive and IBTrACS case use different lead-time grids")
    tracks = []
    previous_lat, previous_lon = observed[0][1], observed[0][2]
    for index, (valid_time, true_lat, true_lon) in enumerate(observed):
        lead = int(lead_hours[index])
        if index == 0:
            eye = {"lat": previous_lat, "lon": previous_lon, "mslp_pa": np.nan,
                   "max_wind_ms": np.nan, "vortex_ok": True, "warm_core_ok": True,
                   "grid_lat": previous_lat, "grid_lon": previous_lon,
                   "over_land": nearest_grid_value(archive["land_sea_mask"], lat, lon, previous_lat, previous_lon) >= float(tracker["land_threshold"])}
        elif not np.isfinite(previous_lat):
            eye = None
        else:
            fields = {name: archive[name][index] for name in archive.files if name in {
                "mean_sea_level_pressure", "10m_u_component_of_wind", "10m_v_component_of_wind",
                "geopotential_200", "geopotential_850", "u_component_of_wind_850", "v_component_of_wind_850",
            }}
            fields["land_sea_mask"] = archive["land_sea_mask"]
            eye = find_eye(fields, lat, lon, previous_lat, previous_lon, tracker)
        if eye is None:
            row = {"lead_hours": lead, "valid_time": valid_time, "lat": np.nan, "lon": np.nan,
                   "error_km": np.nan, "status": "terminated", "land": False,
                   "grid_lat": np.nan, "grid_lon": np.nan, "mslp_pa": np.nan,
                   "max_wind_ms": np.nan, "vortex_ok": False, "warm_core_ok": False}
            previous_lat, previous_lon = np.nan, np.nan
        else:
            error = haversine_km(eye["lat"], eye["lon"], true_lat, true_lon) if np.isfinite(true_lat) else np.nan
            row = {"lead_hours": lead, "valid_time": valid_time, "lat": eye["lat"], "lon": eye["lon"],
                   "error_km": float(error), "status": "tracked", "land": eye["over_land"],
                   "grid_lat": eye["grid_lat"], "grid_lon": eye["grid_lon"],
                   "mslp_pa": eye["mslp_pa"], "max_wind_ms": eye["max_wind_ms"],
                   "vortex_ok": eye["vortex_ok"], "warm_core_ok": eye["warm_core_ok"]}
            previous_lat, previous_lon = eye["lat"], eye["lon"]
        tracks.append(row)
    return tracks


def observed_track(observed, land_mask, lat, lon, threshold):
    rows = []
    for index, (valid_time, point_lat, point_lon) in enumerate(observed):
        rows.append({
            "lead_hours": int((valid_time - observed[0][0]).total_seconds() / 3600.0),
            "valid_time": valid_time, "lat": point_lat, "lon": point_lon,
            "land": bool(np.isfinite(point_lat) and nearest_grid_value(land_mask, lat, lon, point_lat, point_lon) >= threshold),
            "status": "observed" if np.isfinite(point_lat) else "unavailable",
        })
    return rows


def first_landfall(track):
    previous_is_land = False
    for row in track:
        if row["status"] in {"tracked", "observed"} and row["land"] and not previous_is_land:
            return int(row["lead_hours"])
        if row["status"] in {"tracked", "observed"}:
            previous_is_land = row["land"]
    return None


def bearing_deg(lat_a, lon_a, lat_b, lon_b):
    lat_a, lat_b = np.deg2rad([lat_a, lat_b])
    dlon = np.deg2rad(wrapped_delta_lon(lon_a, lon_b))
    y = np.sin(dlon) * np.cos(lat_b)
    x = np.cos(lat_a) * np.sin(lat_b) - np.sin(lat_a) * np.cos(lat_b) * np.cos(dlon)
    return (np.rad2deg(np.arctan2(y, x)) + 360.0) % 360.0


def turn_events(track, threshold):
    """Mark >=threshold degree changes between adjacent 12-hour headings."""

    headings = []
    for index in range(2, len(track)):
        earlier, current = track[index - 2], track[index]
        if not (np.isfinite(earlier["lat"]) and np.isfinite(current["lat"])):
            continue
        headings.append((index, bearing_deg(earlier["lat"], earlier["lon"], current["lat"], current["lon"])))
    events = []
    for (previous_index, previous_heading), (index, heading) in zip(headings, headings[1:]):
        delta = (heading - previous_heading + 180.0) % 360.0 - 180.0
        if abs(delta) >= threshold:
            events.append({"lead_hours": int(track[index]["lead_hours"]), "heading_change_deg": float(delta)})
    return events


def write_csv(path, model_tracks, observed):
    fieldnames = ["model_id", "label", "lead_hours", "valid_time", "lat", "lon", "grid_lat", "grid_lon", "error_km", "status", "land", "mslp_pa", "max_wind_ms", "vortex_ok", "warm_core_ok"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in observed:
            writer.writerow({"model_id": "ibtracs", "label": "IBTrACS best track", **{key: row.get(key, "") for key in fieldnames if key not in {"model_id", "label"}}, "valid_time": row["valid_time"].isoformat()})
        for model_id, item in model_tracks.items():
            for row in item["track"]:
                writer.writerow({"model_id": model_id, "label": item["label"], **{key: row.get(key, "") for key in fieldnames if key not in {"model_id", "label"}}, "valid_time": row["valid_time"].isoformat()})


def _csv_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def load_tracks_csv(path):
    """Load already tracked centres without rerunning the expensive tracker."""

    observed = []
    model_tracks = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            model_id = row["model_id"]
            track_row = {
                "lead_hours": int(row["lead_hours"]),
                "valid_time": parse_time(row["valid_time"]),
                "lat": _csv_float(row.get("lat")),
                "lon": _csv_float(row.get("lon")),
                "error_km": _csv_float(row.get("error_km")),
                "status": row.get("status", ""),
                "land": row.get("land", "").strip().lower() == "true",
            }
            if model_id == "ibtracs":
                observed.append(track_row)
            else:
                item = model_tracks.setdefault(model_id, {"label": row["label"], "track": []})
                item["track"].append(track_row)
    if not observed or not model_tracks:
        raise ValueError(f"tracks CSV is incomplete: {path}")
    return observed, model_tracks


def value_at_lead(track, lead, key="error_km"):
    for row in track:
        if int(row["lead_hours"]) == lead:
            return row.get(key, np.nan)
    return np.nan


def display_number(value, precision=1):
    return "—" if value is None or not np.isfinite(value) else f"{value:.{precision}f}"


def smooth_segments(lon, lat, passes=2):
    """Return bounded display-only corner-cut curves through finite centres.

    The tracker returns one centre per six-hourly, 1.40625-degree model grid.
    Cubic interpolation can overshoot sharp, repeated grid centres and invent a
    visual loop.  Chaikin corner cutting uses convex combinations of adjacent
    centres only, so the display line remains within the raw-segment envelope.
    The separately drawn markers are still the actual centres used for all
    tracking and error calculations.
    """

    lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    finite = np.isfinite(lon) & np.isfinite(lat)
    segments, start = [], None
    for index, valid in enumerate(np.r_[finite, False]):
        if valid and start is None:
            start = index
        elif not valid and start is not None:
            indices = np.arange(start, index)
            start = None
            points = np.column_stack((np.rad2deg(np.unwrap(np.deg2rad(lon[indices]))), lat[indices]))
            curve = points.copy()
            for _ in range(passes if len(curve) >= 3 else 0):
                left, right = curve[:-1], curve[1:]
                quarter = 0.75 * left + 0.25 * right
                three_quarter = 0.25 * left + 0.75 * right
                curve = np.vstack((curve[0], np.column_stack((quarter, three_quarter)).reshape(-1, 2), curve[-1]))
            segments.append((wrap_longitude(curve[:, 0]), curve[:, 1]))
    return segments


def plot_land_background(axis, archive):
    """Use the common ERA5 land--sea mask as a data-consistent map background."""

    lon = wrap_longitude(np.asarray(archive["lon"], dtype=float))
    lat = np.asarray(archive["lat"], dtype=float)
    order = np.argsort(lon)
    land = np.asarray(archive["land_sea_mask"], dtype=float)[:, order]
    axis.contourf(lon[order], lat, land, levels=(-0.01, 0.5, 1.01),
                  colors=("#dcecf5", "#e8e1ce"), alpha=1.0, zorder=0)
    axis.contour(lon[order], lat, land, levels=(0.5,), colors="#7c7665",
                 linewidths=0.65, zorder=1)


def draw_geographic_boundaries(axis, geojson_path):
    """Overlay public-domain country/coastline vectors without a GIS dependency."""

    if not geojson_path.is_file():
        raise FileNotFoundError(f"map boundary file is missing: {geojson_path}")
    with geojson_path.open(encoding="utf-8") as handle:
        features = json.load(handle).get("features", [])
    for feature in features:
        geometry = feature.get("geometry") or {}
        kind, coordinates = geometry.get("type"), geometry.get("coordinates", [])
        polygons = [coordinates] if kind == "Polygon" else coordinates if kind == "MultiPolygon" else []
        for polygon in polygons:
            for ring in polygon:
                points = np.asarray(ring, dtype=float)
                if points.ndim != 2 or points.shape[1] < 2:
                    continue
                axis.fill(wrap_longitude(points[:, 0]), points[:, 1], color="#e8e1ce",
                          alpha=0.92, linewidth=0.0, zorder=1.1)
                axis.plot(wrap_longitude(points[:, 0]), points[:, 1], color="#756f60",
                          linewidth=0.48, alpha=0.72, zorder=1.25)


def draw_track(axis, lon, lat, *, label, color, alpha, linewidth, zorder, marker_stride=4):
    """Draw a bounded display connector plus sampled, grid-resolved centres."""

    first = True
    for smooth_lon, smooth_lat in smooth_segments(lon, lat):
        axis.plot(smooth_lon, smooth_lat, label=label if first else None, color=color,
                  alpha=alpha, linewidth=linewidth, solid_capstyle="round",
                  solid_joinstyle="round", zorder=zorder)
        first = False
    finite = np.isfinite(lon) & np.isfinite(lat)
    indices = np.flatnonzero(finite)
    shown = indices[::marker_stride]
    if len(indices) and indices[-1] not in shown:
        shown = np.r_[shown, indices[-1]]
    axis.scatter(wrap_longitude(np.asarray(lon)[shown]), np.asarray(lat)[shown], s=12,
                 color=color, alpha=alpha, edgecolors="white", linewidths=0.35, zorder=zorder + 0.2)


def plot_trajectory(path, observed, model_tracks, reference, basemap_path, highlighted,
                    muted_alpha, muted_width, highlighted_width, storm_name, season,
                    max_lead):
    observed = [row for row in observed if row["lead_hours"] <= max_lead]
    fig, axis = plt.subplots(figsize=(10.4, 7.0), constrained_layout=True)
    all_lon = [row["lon"] for row in observed if np.isfinite(row["lon"])]
    all_lat = [row["lat"] for row in observed if np.isfinite(row["lat"])]
    palette = {
        "weaver": "#c62828", "stormer": "#1565c0", "afno": "#e68613",
        "pangu": "#00897b", "graphcast": "#7b4ab8", "arrow_moe": "#c03a78",
        "weaver_hierarchy_24_12_6": "#ef6c00",
        "weaver_divisible_interval": "#2e7d32",
        "fixed6": "#7f8c8d", "greedy_longest": "#1565c0",
        "divisible_ensemble": "#00897b", "schedule_ensemble": "#c62828",
    }
    for model_id, item in model_tracks.items():
        track = [row for row in item["track"] if row["lead_hours"] <= max_lead]
        model_lon = np.array([row["lon"] for row in track], dtype=float)
        model_lat = np.array([row["lat"] for row in track], dtype=float)
        all_lon.extend(model_lon[np.isfinite(model_lon)].tolist())
        all_lat.extend(model_lat[np.isfinite(model_lat)].tolist())
        focused = model_id in highlighted
        draw_track(axis, model_lon, model_lat, label=item["label"],
                   color=palette.get(model_id, "#9aa0a6"), alpha=1.0 if focused else muted_alpha,
                   linewidth=highlighted_width if focused else muted_width,
                   zorder=4 if focused else 2)
        if len(model_tracks) == 1:
            endpoint = next((row for row in reversed(track)
                             if row["lead_hours"] == max_lead
                             and np.isfinite(row["lat"]) and np.isfinite(row["lon"])), None)
            if endpoint is not None:
                axis.text(wrap_longitude(endpoint["lon"]) + 0.25, endpoint["lat"] + 0.15,
                          f"Weaver {max_lead} h", fontsize=8,
                          color=palette.get(model_id, "#9aa0a6"), zorder=6)
    obs_lon = np.array([row["lon"] for row in observed], dtype=float)
    obs_lat = np.array([row["lat"] for row in observed], dtype=float)
    if all_lon and all_lat:
        wrapped = wrap_longitude(np.asarray(all_lon))
        axis.set_xlim(np.nanmin(wrapped) - 4.0, np.nanmax(wrapped) + 4.0)
        axis.set_ylim(np.nanmin(all_lat) - 3.0, np.nanmax(all_lat) + 3.0)
    plot_land_background(axis, reference)
    draw_geographic_boundaries(axis, basemap_path)
    draw_track(axis, obs_lon, obs_lat, label="IBTrACS best track", color="black", alpha=1.0,
               linewidth=2.6, zorder=5, marker_stride=4)
    axis.scatter(wrap_longitude(obs_lon[0]), obs_lat[0], marker="*", color="black", s=105, zorder=6, label="Initial centre")
    for row in observed:
        if row["lead_hours"] in REPORT_LEADS and np.isfinite(row["lat"]):
            axis.text(wrap_longitude(row["lon"]) + 0.25, row["lat"] + 0.15, f"{row['lead_hours']} h", fontsize=8, color="black")
    axis.set_xlabel("Longitude (°)")
    axis.set_ylabel("Latitude (°N)")
    axis.set_title(f"Typhoon {storm_name.title()} ({season}): 0–{max_lead} h track forecast")
    axis.set_aspect(1.0 / np.cos(np.deg2rad(np.nanmean(all_lat))))
    axis.grid(True, linewidth=0.45, alpha=0.35, zorder=1.5)
    axis.legend(loc="best", fontsize=7, ncol=2, frameon=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_errors(path, model_tracks, highlighted, muted_alpha, muted_width,
                highlighted_width, max_lead):
    fig, axis = plt.subplots(figsize=(10.4, 5.9), constrained_layout=True)
    palette = {
        "weaver": "#c62828", "stormer": "#1565c0", "afno": "#e68613",
        "pangu": "#00897b", "graphcast": "#7b4ab8", "arrow_moe": "#c03a78",
        "weaver_hierarchy_24_12_6": "#ef6c00",
        "weaver_divisible_interval": "#2e7d32",
        "fixed6": "#7f8c8d", "greedy_longest": "#1565c0",
        "divisible_ensemble": "#00897b", "schedule_ensemble": "#c62828",
    }
    for model_id, item in model_tracks.items():
        rows = [row for row in item["track"] if row["lead_hours"] <= max_lead]
        lead = [row["lead_hours"] for row in rows]
        error = [row["error_km"] for row in rows]
        focused = model_id in highlighted
        axis.plot(lead, error, label=item["label"], color=palette.get(model_id, "#9aa0a6"),
                  alpha=1.0 if focused else muted_alpha, linewidth=highlighted_width if focused else muted_width,
                  zorder=4 if focused else 2)
    for lead in REPORT_LEADS:
        if lead > max_lead:
            continue
        axis.axvline(lead, color="#424242", linewidth=0.7, alpha=0.35)
    axis.set_xlim(0, max_lead)
    axis.set_xticks(range(0, max_lead + 1, 24))
    axis.set_xlabel("Lead time (h)")
    axis.set_ylabel("Direct position error (km)")
    axis.set_title("6-hourly direct position error against IBTrACS")
    axis.grid(True, linewidth=0.5, alpha=0.4)
    axis.legend(loc="upper left", fontsize=7, ncol=2, frameon=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _interactive_track_data(track, max_lead):
    rows = [row for row in track if row["lead_hours"] <= max_lead]
    lon = np.asarray([row["lon"] for row in rows], dtype=float)
    lat = np.asarray([row["lat"] for row in rows], dtype=float)
    segments = []
    for smooth_lon, smooth_lat in smooth_segments(lon, lat):
        segments.append([
            [float(point_lon), float(point_lat)]
            for point_lon, point_lat in zip(smooth_lon, smooth_lat)
        ])
    markers = [
        [float(row["lon"]), float(row["lat"]), int(row["lead_hours"])]
        for row in rows
        if np.isfinite(row["lon"]) and np.isfinite(row["lat"])
    ]
    errors = [
        [int(row["lead_hours"]), float(row["error_km"])]
        for row in rows
        if np.isfinite(row["error_km"])
    ]
    return {"segments": segments, "markers": markers, "errors": errors}


def plot_interactive_dashboard(path, observed, model_tracks, basemap_path,
                               highlighted, storm_name, season, max_lead):
    """Write a dependency-free HTML dashboard with checkbox-controlled curves.

    The page uses inline SVG and JavaScript rather than a remote plotting
    library, so it remains usable on a cluster filesystem or when copied to a
    paper-results directory without an internet connection.
    """

    palette = {
        "weaver": "#c62828", "stormer": "#1565c0", "afno": "#e68613",
        "pangu": "#00897b", "graphcast": "#7b4ab8", "arrow_moe": "#c03a78",
        "weaver_hierarchy_24_12_6": "#ef6c00",
        "weaver_divisible_interval": "#2e7d32",
        "fixed6": "#7f8c8d", "greedy_longest": "#1565c0",
        "divisible_ensemble": "#00897b", "schedule_ensemble": "#c62828",
    }
    observed_rows = [row for row in observed if row["lead_hours"] <= max_lead]
    observed_data = {
        "markers": [
            [float(row["lon"]), float(row["lat"]), int(row["lead_hours"])]
            for row in observed_rows
            if np.isfinite(row["lon"]) and np.isfinite(row["lat"])
        ],
    }
    observed_lon = np.asarray([row["lon"] for row in observed_rows], dtype=float)
    observed_lat = np.asarray([row["lat"] for row in observed_rows], dtype=float)
    observed_segments = smooth_segments(observed_lon, observed_lat)
    observed_data["segments"] = [
        [[float(point_lon), float(point_lat)] for point_lon, point_lat in zip(seg_lon, seg_lat)]
        for seg_lon, seg_lat in observed_segments
    ]

    models = {}
    for model_id, item in model_tracks.items():
        models[model_id] = {
            "label": item["label"],
            "color": palette.get(model_id, "#9aa0a6"),
            **_interactive_track_data(item["track"], max_lead),
        }
    with basemap_path.open(encoding="utf-8") as handle:
        basemap = json.load(handle)

    all_points = observed_data["markers"][:]
    for item in models.values():
        all_points.extend(item["markers"])
    if all_points:
        longitudes = np.asarray([point[0] for point in all_points], dtype=float)
        latitudes = np.asarray([point[1] for point in all_points], dtype=float)
        bounds = [
            float(np.nanmin(longitudes) - 4.0), float(np.nanmax(longitudes) + 4.0),
            float(np.nanmin(latitudes) - 3.0), float(np.nanmax(latitudes) + 3.0),
        ]
    else:
        bounds = [0.0, 1.0, 0.0, 1.0]
    payload = {
        "title": f"Typhoon {storm_name.title()} ({season}): 0–{max_lead} h forecast",
        "maxLead": int(max_lead),
        "observedLabelLeads": list(range(0, int(max_lead) + 1, 24)),
        "modelLabelLeads": [lead for lead in REPORT_LEADS if lead <= int(max_lead)],
        "bounds": bounds,
        "observed": observed_data,
        "models": models,
        "defaultVisible": sorted(set(highlighted) & set(models)) or list(models),
        "basemap": basemap,
    }
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    encoded = encoded.replace("</", "<\\/")
    html = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { color-scheme: light; font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: #f4f6f8; color: #263238; }
  .page { max-width: 1420px; margin: 0 auto; padding: 20px; }
  h1 { margin: 0 0 5px; font-size: 22px; }
  .subtitle { color: #546e7a; margin-bottom: 14px; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; background: white; border: 1px solid #d9e0e5; border-radius: 8px; padding: 11px 13px; box-shadow: 0 1px 2px #0000000c; }
  .toolbar strong { margin-right: 4px; }
  .control { display: inline-flex; gap: 6px; align-items: center; white-space: nowrap; cursor: pointer; font-size: 13px; }
  .swatch { width: 12px; height: 4px; border-radius: 2px; display: inline-block; }
  button { border: 1px solid #b0bec5; background: #fff; border-radius: 4px; padding: 4px 9px; cursor: pointer; color: #37474f; }
  button:hover { background: #eef3f5; }
  .panel { background: white; border: 1px solid #d9e0e5; border-radius: 8px; margin-top: 14px; padding: 10px; box-shadow: 0 1px 2px #0000000c; }
  .panel h2 { font-size: 15px; margin: 4px 6px 8px; }
  svg { width: 100%; height: auto; display: block; }
  .note { color: #607d8b; font-size: 12px; margin: 10px 6px 2px; }
  .axis-label { fill: #455a64; font-size: 12px; }
  .tick-label { fill: #607d8b; font-size: 11px; }
  .grid { stroke: #90a4ae; stroke-width: .7; opacity: .28; }
  .model-line { fill: none; stroke-linecap: round; stroke-linejoin: round; }
  .model-point { stroke: white; stroke-width: .8; }
  .time-label { font-size: 10px; font-weight: 650; paint-order: stroke; stroke: white; stroke-width: 3px; stroke-linejoin: round; }
  .observed-time-label { fill: #111; }
</style>
</head>
<body>
<main class="page">
  <h1 id="page-title"></h1>
  <div class="subtitle">Interactive model selection · IBTrACS is always shown as the verification reference</div>
  <div class="toolbar">
    <strong>显示模型：</strong>
    <span id="controls"></span>
    <button id="select-all">全选</button>
    <button id="select-none">全不选</button>
  </div>
  <section class="panel">
    <h2>0–240 h track comparison</h2>
    <svg id="track-svg" viewBox="0 0 1120 690" role="img" aria-label="Interactive track comparison"></svg>
    <div class="note">实心圆点为 6 h 追踪中心；IBTrACS 每 24 h 标注时效；各被勾选的预报曲线标注 72/120/168/240 h。曲线仅为相邻追踪中心之间的限界平滑连接，不参与误差计算。</div>
  </section>
  <section class="panel">
    <h2>Hourly-position error at the 6 h output times</h2>
    <svg id="error-svg" viewBox="0 0 1120 420" role="img" aria-label="Interactive position error curves"></svg>
  </section>
</main>
<script>
const DATA = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const $ = (id) => document.getElementById(id);
const checked = new Set(DATA.defaultVisible);
$("page-title").textContent = DATA.title;

function node(tag, attrs, parent) {
  const item = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs || {})) item.setAttribute(key, value);
  if (parent) parent.appendChild(item);
  return item;
}
function text(parent, value, attrs) { const item = node("text", attrs, parent); item.textContent = value; return item; }
function project(lon, lat, bounds, width, height, margin) {
  const [lo0, lo1, la0, la1] = bounds;
  return [margin.left + (lon - lo0) / Math.max(lo1 - lo0, 1e-6) * (width - margin.left - margin.right),
          height - margin.bottom - (lat - la0) / Math.max(la1 - la0, 1e-6) * (height - margin.top - margin.bottom)];
}
function pathFromPoints(points, projectFn) {
  return points.map((p, i) => { const q = projectFn(p[0], p[1]); return (i ? "L" : "M") + q[0].toFixed(2) + "," + q[1].toFixed(2); }).join(" ");
}
function line(parent, x1, y1, x2, y2, attrs={}) { return node("line", {x1, y1, x2, y2, ...attrs}, parent); }
function geoRings(geometry) {
  if (!geometry) return [];
  if (geometry.type === "Polygon") return geometry.coordinates || [];
  if (geometry.type === "MultiPolygon") return (geometry.coordinates || []).flat();
  return [];
}
function selected(id) { return checked.has(id); }
function markerAtLead(markers, lead) { return markers.find(point => point[2] === lead); }
function addTimeLabels(parent, markers, leads, projectFn, className, dx, dy) {
  for (const lead of leads) {
    const point = markerAtLead(markers, lead);
    if (!point) continue;
    const p = projectFn(point[0], point[1]);
    text(parent, `${lead} h`, {x:p[0] + dx, y:p[1] + dy, class:className});
  }
}

function drawTrackChart() {
  const svg = $("track-svg"); while (svg.firstChild) svg.removeChild(svg.firstChild);
  const width = 1120, height = 690, margin = {left: 62, right: 28, top: 24, bottom: 48};
  const projectFn = (lon, lat) => project(lon, lat, DATA.bounds, width, height, margin);
  node("rect", {x:0, y:0, width, height, fill:"#dcecf5"}, svg);
  const map = node("g", {}, svg);
  for (const feature of (DATA.basemap.features || [])) {
    for (const ring of geoRings(feature.geometry)) {
      const coords = ring.map(p => projectFn(p[0], p[1]));
      if (coords.length > 2) node("path", {d: pathFromPoints(coords, (x,y)=>[x,y]), fill:"#e8e1ce", stroke:"#756f60", "stroke-width":".7", opacity:".9"}, map);
    }
  }
  const [lo0, lo1, la0, la1] = DATA.bounds;
  const lonStep = (lo1 - lo0) > 35 ? 10 : 5, latStep = (la1 - la0) > 25 ? 10 : 5;
  for (let lon = Math.ceil(lo0 / lonStep) * lonStep; lon <= lo1; lon += lonStep) { const p = projectFn(lon, la0); line(svg, p[0], margin.top, p[0], height-margin.bottom, {class:"grid"}); text(svg, `${lon}°`, {x:p[0]+2, y:height-margin.bottom+18, class:"tick-label"}); }
  for (let lat = Math.ceil(la0 / latStep) * latStep; lat <= la1; lat += latStep) { const p = projectFn(lo0, lat); line(svg, margin.left, p[1], width-margin.right, p[1], {class:"grid"}); text(svg, `${lat}°N`, {x:7, y:p[1]+4, class:"tick-label"}); }
  const tracks = node("g", {}, svg);
  for (const [id, item] of Object.entries(DATA.models)) {
    const group = node("g", {id:"track-"+id, display:selected(id)?"inline":"none"}, tracks);
    for (const segment of item.segments) node("path", {d:pathFromPoints(segment, projectFn), stroke:item.color, "stroke-width":"2.8", class:"model-line"}, group);
    for (const point of item.markers) { const p = projectFn(point[0], point[1]); node("circle", {cx:p[0], cy:p[1], r:3.2, fill:item.color, class:"model-point"}, group); }
    addTimeLabels(group, item.markers, DATA.modelLabelLeads, projectFn, "time-label", 5, -5);
  }
  const observed = node("g", {}, svg);
  for (const segment of DATA.observed.segments) node("path", {d:pathFromPoints(segment, projectFn), stroke:"#111", "stroke-width":"3.4", class:"model-line"}, observed);
  for (const point of DATA.observed.markers) { const p = projectFn(point[0], point[1]); node("circle", {cx:p[0], cy:p[1], r:3.4, fill:"#111", class:"model-point"}, observed); }
  addTimeLabels(observed, DATA.observed.markers, DATA.observedLabelLeads, projectFn, "time-label observed-time-label", 6, -7);
  if (DATA.observed.markers.length) { const p = projectFn(DATA.observed.markers[0][0], DATA.observed.markers[0][1]); node("path", {d:`M ${p[0]} ${p[1]-10} L ${p[0]+8} ${p[1]+7} L ${p[0]-8} ${p[1]+7} Z`, fill:"#111"}, observed); }
  text(svg, "Longitude (°)", {x:width/2-35, y:height-8, class:"axis-label"});
  const ylabel = text(svg, "Latitude (°N)", {x:15, y:height/2, class:"axis-label"}); ylabel.setAttribute("transform", `rotate(-90 15 ${height/2})`);
}

function drawErrorChart() {
  const svg = $("error-svg"); while (svg.firstChild) svg.removeChild(svg.firstChild);
  const width = 1120, height = 420, margin = {left: 68, right: 28, top: 20, bottom: 48};
  const finite = [];
  for (const item of Object.values(DATA.models)) for (const p of item.errors) finite.push(p[1]);
  const ymax = Math.max(100, Math.ceil((Math.max(...finite, 0) * 1.08) / 100) * 100);
  const x = lead => margin.left + lead / DATA.maxLead * (width-margin.left-margin.right);
  const y = value => height-margin.bottom - value/ymax*(height-margin.top-margin.bottom);
  node("rect", {x:0,y:0,width,height,fill:"#fff"}, svg);
  for (let lead=0; lead<=DATA.maxLead; lead+=24) { line(svg,x(lead),margin.top,x(lead),height-margin.bottom,{class:"grid"}); text(svg, `${lead}`, {x:x(lead)-7,y:height-margin.bottom+18,class:"tick-label"}); }
  for (let value=0; value<=ymax; value+=Math.max(100, ymax/4)) { line(svg,margin.left,y(value),width-margin.right,y(value),{class:"grid"}); text(svg, `${Math.round(value)}`, {x:8,y:y(value)+4,class:"tick-label"}); }
  for (const lead of [72,120,168,240]) if (lead <= DATA.maxLead) line(svg,x(lead),margin.top,x(lead),height-margin.bottom,{stroke:"#455a64","stroke-width":"1","stroke-dasharray":"4 4",opacity:".5"});
  const groups = node("g", {}, svg);
  for (const [id,item] of Object.entries(DATA.models)) {
    const group = node("g", {id:"error-"+id, display:selected(id)?"inline":"none"}, groups);
    let segment = [];
    const flush = () => { if (segment.length > 1) node("path", {d:pathFromPoints(segment,(lead,value)=>[x(lead),y(value)]),stroke:item.color,"stroke-width":"2.7",class:"model-line"},group); segment=[]; };
    for (const p of item.errors) { if (Number.isFinite(p[1])) segment.push(p); else flush(); } flush();
  }
  text(svg,"Lead time (h)",{x:width/2-30,y:height-8,class:"axis-label"});
  const ylabel=text(svg,"Direct position error (km)",{x:16,y:height/2,class:"axis-label"}); ylabel.setAttribute("transform",`rotate(-90 16 ${height/2})`);
}

function buildControls() {
  const holder = $("controls");
  for (const [id,item] of Object.entries(DATA.models)) {
    const label = document.createElement("label"); label.className = "control";
    const input = document.createElement("input"); input.type="checkbox"; input.checked=selected(id); input.dataset.model=id;
    input.addEventListener("change", () => { input.checked ? checked.add(id) : checked.delete(id); drawTrackChart(); drawErrorChart(); });
    const swatch = document.createElement("span"); swatch.className="swatch"; swatch.style.background=item.color;
    const name = document.createElement("span"); name.textContent=item.label;
    label.append(input,swatch,name); holder.appendChild(label);
  }
  $("select-all").onclick=()=>{Object.keys(DATA.models).forEach(id=>checked.add(id)); document.querySelectorAll('input[data-model]').forEach(i=>i.checked=true); drawTrackChart(); drawErrorChart();};
  $("select-none").onclick=()=>{checked.clear(); document.querySelectorAll('input[data-model]').forEach(i=>i.checked=false); drawTrackChart(); drawErrorChart();};
}
buildControls(); drawTrackChart(); drawErrorChart();
</script>
</body>
</html>
'''
    html = html.replace("__TITLE__", payload["title"]).replace("__DATA__", encoded)
    path.write_text(html, encoding="utf-8")


def write_report(path, case, model_tracks, observed, observed_turns):
    observed_landfall = first_landfall(observed)
    if case.get("forecast_policy") == "model_native_greedy":
        protocol_summary = (
            "该补充案例固定同一起报时刻、同一 ERA5 HDF5 初始场、同一 6 h 输出时刻和同一中心追踪器；"
            "每个模型在其可用的训练时间间隔中采用最少迭代的贪心组合。真实路径为 IBTrACS；"
            "误差为预测中心与 IBTrACS 同一有效时刻的球面距离。"
        )
    elif case.get("forecast_policy") == "weaver_temporal_strategies":
        protocol_summary = (
            "该补充实验固定同一 Weaver checkpoint、同一起报场、同一 6 h 输出时刻和同一中心追踪器；"
            "仅改变 6/12/24 h 时间递推、层次组合及天气场集合策略。所有策略均在推理前固定，"
            "IBTrACS 只用于事后评分，不参与分支选择或集合加权。"
        )
    else:
        protocol_summary = (
            "该案例固定同一起报时刻、同一 ERA5 HDF5 初始场、同一 6 h 自回归步长和同一中心追踪器。"
            "真实路径为 IBTrACS；误差为预测中心与 IBTrACS 同一有效时刻的球面距离。"
        )
    lines = [
        f"# {case['case_id']}：10 天台风路径预报结果",
        "",
        protocol_summary,
        "",
        f"- 起报：{case['storm']['start_time']}；时效：0–{case['forecast']['lead_hours']} h；时间间隔：{case['forecast']['step_hours']} h。",
        "- 追踪：在前一中心 445 km 内寻找局地 MSLP 最低点，并在 278 km 内以 850 hPa 涡度、200–850 hPa 厚度和 10 m 风诊断筛选；所有模型使用完全相同的规则。每个通过筛选的网格极小值再以同一 3×3 MSLP 二次盆地拟合定位到子网格中心（限于 0.6 格以内）；候选选择和诊断本身仍在原网格完成。",
        "- 登陆：IBTrACS 与各模型均用同一份 ERA5 land–sea mask 的海到陆首次跨越定义。追踪器终止后显示为 `—`，并不按零误差处理。",
        "- 路径图中的小圆点是实际 6 h 子网格追踪中心；原网格候选中心另存于 `tracks.csv` 的 `grid_lat/grid_lon`，便于复核。连线使用限界角点切割，仅取相邻中心的凸组合，不会在网格拐点外过冲或制造假螺旋；它不参与中心追踪或误差计算。海陆底图和海岸线来自共同 ERA5 land–sea mask。",
        f"- 模型口径：{case.get('comparison_note', '未提供额外说明')}",
        "",
        "## 指定时效位置误差（km）",
        "",
        "| Model | 72 h | 120 h | 168 h | 240 h | 72–240 h mean | 72–240 h max |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in model_tracks.values():
        track = item["track"]
        window = [row["error_km"] for row in track if 72 <= row["lead_hours"] <= 240 and np.isfinite(row["error_km"])]
        values = [display_number(value_at_lead(track, lead)) for lead in REPORT_LEADS]
        lines.append(
            f"| {item['label']} | {' | '.join(values)} | {display_number(np.mean(window) if window else np.nan)} | {display_number(np.max(window) if window else np.nan)} |"
        )
    lines += ["", "## 72–240 h 转向、登陆与路径误差", ""]
    observed_turn_text = ", ".join(f"{event['lead_hours']} h ({event['heading_change_deg']:+.0f}°)" for event in observed_turns if event["lead_hours"] >= 72) or "未检出"
    lines.append(f"- IBTrACS 转向事件（12 h 航向变化 ≥ {case['tracker']['turn_angle_deg']}°，72–240 h）：{observed_turn_text}。")
    lines.append(f"- IBTrACS 同掩膜登陆时效：{observed_landfall if observed_landfall is not None else '未检出'} h。")
    lines.append("")
    lines.append("| Model | First tracked landfall | Δ vs IBTrACS | 72–240 h turn events | Tracking status at 240 h |")
    lines.append("| --- | ---: | ---: | --- | --- |")
    for item in model_tracks.values():
        landfall = first_landfall(item["track"])
        delta = None if landfall is None or observed_landfall is None else landfall - observed_landfall
        turns = turn_events(item["track"], float(case["tracker"]["turn_angle_deg"]))
        turn_text = ", ".join(f"{event['lead_hours']} h ({event['heading_change_deg']:+.0f}°)" for event in turns if event["lead_hours"] >= 72) or "未检出"
        status_240 = next((row["status"] for row in item["track"] if row["lead_hours"] == 240), "missing")
        lines.append(f"| {item['label']} | {landfall if landfall is not None else '—'} | {delta if delta is not None else '—'} h | {turn_text} | {status_240} |")
    lines += [
        "",
        "The interactive dashboard provides the corresponding event-level views.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=CASE_DIR / "case.yaml")
    parser.add_argument("--models", nargs="*", help="optional model ids; default is every registered model")
    parser.add_argument("--plot-max-lead", type=int, default=None,
                        help="crop newly rendered plots to this lead without changing tracking")
    parser.add_argument("--plots-only", action="store_true",
                        help="do not rewrite tracks.csv or REPORT.md")
    parser.add_argument("--trajectory-only", action="store_true",
                        help="render only the trajectory plot (implies --plots-only)")
    parser.add_argument("--dashboard-only", action="store_true",
                        help="refresh interactive_dashboard.html from the existing tracks.csv")
    parser.add_argument("--tracks-source", type=Path,
                        help="tracks.csv to read with --dashboard-only; defaults to output-dir/tracks.csv")
    parser.add_argument("--output-dir", type=Path,
                        help="optional directory for rendered outputs")
    args = parser.parse_args()
    case = load_yaml(args.case)
    selected = set(args.models) if args.models else None
    specs = [item for item in case["models"] if selected is None or item["id"] in selected]
    if selected is not None and {item["id"] for item in specs} != selected:
        raise KeyError("--models contains an id absent from case.yaml")
    case_output_dir = WEAVER_ROOT / case["output_dir"]
    output_dir = args.output_dir.resolve() if args.output_dir else case_output_dir
    if args.dashboard_only:
        tracks_source = args.tracks_source
        if tracks_source is None:
            tracks_source = output_dir / "tracks.csv"
        elif not tracks_source.is_absolute():
            tracks_source = WORKSPACE_ROOT / tracks_source
        observed, model_tracks = load_tracks_csv(tracks_source)
        if selected is not None:
            model_tracks = {model_id: item for model_id, item in model_tracks.items() if model_id in selected}
        highlighted = set(case["plot"]["highlighted_models"])
        basemap_path = resolve_case_path(case["plot"]["basemap_geojson"])
        max_lead = int(args.plot_max_lead or case["forecast"]["lead_hours"])
        interactive_path = output_dir / "interactive_dashboard.html"
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_interactive_dashboard(interactive_path, observed, model_tracks, basemap_path,
                                   highlighted, case["storm"]["name"], case["storm"]["season"], max_lead)
        print(f"wrote {interactive_path}")
        return
    forecast_dir = case_output_dir / "forecasts"
    archives = {}
    for spec in specs:
        archive_path = forecast_dir / f"{spec['id']}.npz"
        if not archive_path.is_file():
            raise FileNotFoundError(f"required model archive missing: {archive_path}")
        archives[spec["id"]] = np.load(archive_path, allow_pickle=False)
    reference = next(iter(archives.values()))
    observed_raw = read_ibtracs(case)
    observed = observed_track(observed_raw, reference["land_sea_mask"], reference["lat"], reference["lon"], float(case["tracker"]["land_threshold"]))
    model_tracks = {}
    for spec in specs:
        archive = archives[spec["id"]]
        model_tracks[spec["id"]] = {"label": spec["label"], "track": track_forecast(archive, observed_raw, case["tracker"])}
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_only = args.plots_only or args.trajectory_only
    if not plots_only:
        write_csv(output_dir / "tracks.csv", model_tracks, observed)
    highlighted = set(case["plot"]["highlighted_models"])
    basemap_path = resolve_case_path(case["plot"]["basemap_geojson"])
    max_lead = int(args.plot_max_lead or case["forecast"]["lead_hours"])
    suffix = f"_0_{max_lead}h" if args.plot_max_lead is not None else ""
    trajectory_path = output_dir / f"track_comparison{suffix}.png"
    error_path = output_dir / f"position_error{suffix}.png"
    plot_trajectory(trajectory_path, observed, model_tracks, reference, basemap_path, highlighted,
                    float(case["plot"]["muted_alpha"]), float(case["plot"]["muted_linewidth"]),
                    float(case["plot"]["highlighted_linewidth"]), case["storm"]["name"],
                    case["storm"]["season"], max_lead)
    if not args.trajectory_only:
        plot_errors(error_path, model_tracks, highlighted,
                    float(case["plot"]["muted_alpha"]), float(case["plot"]["muted_linewidth"]),
                    float(case["plot"]["highlighted_linewidth"]), max_lead)
    interactive_path = output_dir / "interactive_dashboard.html"
    plot_interactive_dashboard(interactive_path, observed, model_tracks, basemap_path,
                               highlighted, case["storm"]["name"], case["storm"]["season"], max_lead)
    observed_turns = turn_events(observed, float(case["tracker"]["turn_angle_deg"]))
    if not plots_only:
        write_report(output_dir / "REPORT.md", case, model_tracks, observed, observed_turns)
    print(f"wrote {trajectory_path}")
    if not args.trajectory_only:
        print(f"wrote {error_path}")
    print(f"wrote {interactive_path}")
    if not plots_only:
        print(f"wrote {output_dir / 'tracks.csv'}")
        print(f"wrote {output_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()
