"""Golden Batch operating windows, profiles, and advisory comparisons."""

from __future__ import annotations

from typing import Any

# Exact Golden Operating Windows from the Spray Dryer presentation
GOLDEN_OPERATING_WINDOWS: list[dict[str, Any]] = [
    {"key": "air_outlet_temp", "name": "Air Outlet Temp", "unit": "°C", "min": 80.77, "max": 85.32, "tag": "SDP1_01_350TT"},
    {"key": "ifbd_temp", "name": "IFBD Temp", "unit": "°C", "min": 82.43, "max": 86.71, "tag": "SDP1_07_461TT"},
    {"key": "vfbd_1st_temp", "name": "VFBD 1st Temp", "unit": "°C", "min": 49.25, "max": 50.87, "tag": "SDP1_07_462TT"},
    {"key": "vfbd_2nd_temp", "name": "VFBD 2nd Temp", "unit": "°C", "min": 29.20, "max": 30.72, "tag": "SDP1_07_761TT"},
    {"key": "vfbd_3rd_temp", "name": "VFBD 3rd Temp", "unit": "°C", "min": 17.80, "max": 26.55, "tag": "SDP1_07_861TT"},
    {"key": "conc_feed_rate", "name": "Concentrate Feed Rate", "unit": "kg/hr", "min": 3093.53, "max": 3652.78, "tag": "SDP1_01_365FT"},
    {"key": "conc_density", "name": "Concentrate Density", "unit": "kg/m³", "min": 1159.27, "max": 1200.36, "tag": "SDP1_01_365DT"},
    {"key": "conc_temp", "name": "Concentrate Temp", "unit": "°C", "min": 53.92, "max": 57.80, "tag": "SDP1_01_365TT"},
    {"key": "feed_pump_pressure", "name": "Feed Pump Pressure", "unit": "bar", "min": 3.45, "max": 5.01, "tag": "SDP1_01_365PT"},
    {"key": "neck_cooling_temp", "name": "Neck Cooling Temp", "unit": "°C", "min": 48.64, "max": 56.84, "tag": "SDP1_03_161TT"},
    {"key": "steam_flow", "name": "Steam Flow", "unit": "kg/hr", "min": 5624.10, "max": 5625.72, "tag": "USW1_26_160FT"},
    {"key": "cyclone_a_vac_a", "name": "Cyclone A Vacuum A", "unit": "mmWc", "min": -52.92, "max": -29.14, "tag": "SDP1_04_364DPTA"},
    {"key": "cyclone_a_vac_b", "name": "Cyclone A Vacuum B", "unit": "mmWc", "min": -256.25, "max": -205.03, "tag": "SDP1_04_364DPTB"},
    {"key": "cyclone_b_vac_a", "name": "Cyclone B Vacuum A", "unit": "mmWc", "min": -50.00, "max": -16.61, "tag": "SDP1_04_365DPTA"},
    {"key": "cyclone_b_vac_b", "name": "Cyclone B Vacuum B", "unit": "mmWc", "min": -283.13, "max": -215.39, "tag": "SDP1_04_365DPTB"},
    {"key": "chamber_vacuum", "name": "Chamber Vacuum", "unit": "mmWc", "min": -8.04, "max": 0.0, "tag": "SDP1_12_230PT"},
    {"key": "vfbd_vacuum", "name": "VFBD Vacuum", "unit": "mmWc", "min": -2.35, "max": 188.33, "tag": "SDP1_12_430PT"},
    {"key": "motor_current_1", "name": "Motor Current 1 (Atomizer)", "unit": "Amp", "min": 41.47, "max": 48.62, "tag": "SDP1_03_139M_ACT_CURR"},
    {"key": "motor_current_2", "name": "Motor Current 2 (Exhaust Fan)", "unit": "Amp", "min": 121.85, "max": 141.58, "tag": "SDP1_12_230M_ACT_CURR"},
    {"key": "motor_current_3", "name": "Motor Current 3 (Air Blower)", "unit": "Amp", "min": 108.50, "max": 127.06, "tag": "SDP1_02_230M_ACT_CURR"},
]

AIR_INLET_MEDIAN = {"key": "air_inlet_temp", "name": "Air Inlet Temp", "unit": "°C", "median": 183.0, "tag": "SDP1_02_263TT"}

GOLDEN_PROFILES: dict[str, dict[str, Any]] = {
    "economic": {
        "id": "economic",
        "name": "Profile 1: Economic Profile",
        "subtitle": "Balanced throughput and steam efficiency near historical nominal medians.",
        "target_moisture": None,
        "observed_label": "Expected Air Outlet",
        "targets": {
            "air_inlet_temp": {"label": "Air Inlet", "value": 183.0, "unit": "°C"},
            "ifbd_temp": {"label": "IFBD", "value": 85.370, "unit": "°C"},
            "vfbd_1st_temp": {"label": "VFBD 1st", "value": 49.975, "unit": "°C"},
            "vfbd_2nd_temp": {"label": "VFBD 2nd", "value": 29.970, "unit": "°C"},
            "vfbd_3rd_temp": {"label": "VFBD 3rd", "value": 21.040, "unit": "°C"},
            "neck_cooling_temp": {"label": "Neck Cooling", "value": 50.270, "unit": "°C"},
            "conc_feed_rate": {"label": "Concentrate Feed Rate", "value": 3502.495, "unit": "kg/hr"},
            "feed_pump_pressure": {"label": "Feed Pump Pressure", "value": 4.320, "unit": "bar"},
            "steam_flow": {"label": "Steam Flow", "value": 5624.820, "unit": "kg/hr"},
            "air_outlet_temp": {"label": "Expected Air Outlet", "value": 82.995, "unit": "°C"},
        },
    },
    "max_moisture": {
        "id": "max_moisture",
        "name": "Profile 2: Maximum Moisture Profile",
        "subtitle": "Historical operating point associated with 4.77% target moisture.",
        "target_moisture": 4.77,
        "observed_label": "Observed Air Outlet",
        "targets": {
            "air_inlet_temp": {"label": "Air Inlet", "value": 183.36, "unit": "°C"},
            "ifbd_temp": {"label": "IFBD", "value": 84.1, "unit": "°C"},
            "vfbd_1st_temp": {"label": "VFBD 1st", "value": 49.8, "unit": "°C"},
            "vfbd_2nd_temp": {"label": "VFBD 2nd", "value": 30.19, "unit": "°C"},
            "vfbd_3rd_temp": {"label": "VFBD 3rd", "value": 20.4, "unit": "°C"},
            "neck_cooling_temp": {"label": "Neck Cooling", "value": 50.73, "unit": "°C"},
            "conc_feed_rate": {"label": "Concentrate Feed Rate", "value": 3392.58, "unit": "kg/hr"},
            "feed_pump_pressure": {"label": "Feed Pump Pressure", "value": 3.59, "unit": "bar"},
            "steam_flow": {"label": "Steam Flow", "value": 5625.18, "unit": "kg/hr"},
            "air_outlet_temp": {"label": "Observed Air Outlet", "value": 81.33, "unit": "°C"},
        },
    },
}

SAFETY_DISCLAIMER = (
    "Advisory Notice: These Golden Batch operating windows and profiles are derived from historical production "
    "presentations. They are not certified safety limits, and this system never automatically adjusts plant equipment."
)


def _advice_for_deviation(key: str, name: str, direction: str) -> str:
    if key == "air_outlet_temp":
        return (
            "Air Outlet Temp is low — higher risk of elevated powder moisture; verify Concentrate Feed Rate and Steam Flow."
            if direction == "low"
            else "Air Outlet Temp is high — powder may over-dry (lower moisture / higher energy usage); review feed rate and inlet heat."
        )
    if key in ("ifbd_temp", "vfbd_1st_temp", "vfbd_2nd_temp", "vfbd_3rd_temp"):
        return f"{name} is {'below' if direction == 'low' else 'above'} the historical fluid-bed band; review fluidizing air temperature and bed residence."
    if key == "conc_feed_rate":
        return (
            "Concentrate Feed Rate is below Golden range; verify pump speed and concentrate supply."
            if direction == "low"
            else "Concentrate Feed Rate is above Golden range; watch Air Outlet Temp for downward drift and moisture rise."
        )
    if key == "feed_pump_pressure":
        return (
            "Feed Pump Pressure is low; inspect pump performance or nozzle wear."
            if direction == "low"
            else "Feed Pump Pressure is high; inspect atomizer nozzles for partial blockage or elevated concentrate viscosity."
        )
    if "vac" in key:
        return f"{name} is outside its historical differential pressure band; inspect cyclone/filter differential pressure and exhaust fan load."
    if "motor_current" in key:
        return f"{name} is outside its historical current window; verify mechanical load and motor drive stability."
    return f"{name} is {'below minimum' if direction == 'low' else 'above maximum'} of the Golden operating window; monitor downstream moisture."


def evaluate_golden_batch(canonical_values: dict[str, float | None], profile_id: str = "economic") -> dict[str, Any]:
    """Compare a canonical reading dictionary against the 20 Golden Windows and selected profile."""
    profile = GOLDEN_PROFILES.get(profile_id, GOLDEN_PROFILES["economic"])
    window_results: list[dict[str, Any]] = []
    counts = {"green": 0, "orange": 0, "red": 0, "grey": 0}
    advisories: list[str] = []

    for w in GOLDEN_OPERATING_WINDOWS:
        val = canonical_values.get(w["key"])
        span = max(w["max"] - w["min"], 1e-6)
        near_margin = span * 0.10

        if val is None:
            status = "grey"
            deviation = None
            note = "Unavailable in current input."
        elif val < w["min"]:
            status = "red"
            deviation = round(val - w["min"], 3)
            note = f"Below min by {abs(deviation):.2f} {w['unit']}"
            advisories.append(_advice_for_deviation(w["key"], w["name"], "low"))
        elif val > w["max"]:
            status = "red"
            deviation = round(val - w["max"], 3)
            note = f"Above max by {deviation:.2f} {w['unit']}"
            advisories.append(_advice_for_deviation(w["key"], w["name"], "high"))
        elif (val - w["min"]) <= near_margin or (w["max"] - val) <= near_margin:
            status = "orange"
            edge_dist = min(val - w["min"], w["max"] - val)
            deviation = round(edge_dist, 3)
            note = f"Within range, near boundary ({edge_dist:.2f} {w['unit']} from limit)"
        else:
            status = "green"
            deviation = 0.0
            note = "Well within Golden window"

        counts[status] += 1
        window_results.append(
            {
                "key": w["key"],
                "name": w["name"],
                "tag": w["tag"],
                "unit": w["unit"],
                "min": w["min"],
                "max": w["max"],
                "actual": round(float(val), 3) if val is not None else None,
                "status": status,
                "deviation": deviation,
                "note": note,
            }
        )

    # Air Inlet median check (informational)
    air_inlet_val = canonical_values.get("air_inlet_temp")
    air_inlet_info = {
        "key": AIR_INLET_MEDIAN["key"],
        "name": AIR_INLET_MEDIAN["name"],
        "tag": AIR_INLET_MEDIAN["tag"],
        "unit": AIR_INLET_MEDIAN["unit"],
        "documented_median": AIR_INLET_MEDIAN["median"],
        "actual": round(float(air_inlet_val), 3) if air_inlet_val is not None else None,
        "delta_from_median": round(float(air_inlet_val) - AIR_INLET_MEDIAN["median"], 3)
        if air_inlet_val is not None
        else None,
        "note": "Documented median 183°C only; no min/max Golden window specified in presentation.",
    }

    # Profile comparison
    profile_comparisons: list[dict[str, Any]] = []
    for pkey, pinfo in profile["targets"].items():
        actual_val = canonical_values.get(pkey)
        target_val = float(pinfo["value"])
        delta = round(float(actual_val) - target_val, 3) if actual_val is not None else None
        pct_diff = round((delta / target_val) * 100.0, 2) if (delta is not None and target_val != 0) else None
        profile_comparisons.append(
            {
                "key": pkey,
                "label": pinfo["label"],
                "unit": pinfo["unit"],
                "target": target_val,
                "actual": round(float(actual_val), 3) if actual_val is not None else None,
                "delta": delta,
                "pct_diff": pct_diff,
            }
        )

    if counts["red"] > 0:
        overall_status = "Outside Golden Window"
    elif counts["orange"] > 0:
        overall_status = "Near Boundary"
    elif counts["green"] > 0:
        overall_status = "Within Golden Window"
    else:
        overall_status = "Insufficient Data"

    if not advisories and counts["green"] > 0:
        advisories.append("All available parameters sit inside the historical Golden operating windows.")

    return {
        "overall_status": overall_status,
        "counts": counts,
        "window_results": window_results,
        "air_inlet_info": air_inlet_info,
        "selected_profile": {
            "id": profile["id"],
            "name": profile["name"],
            "subtitle": profile["subtitle"],
            "target_moisture": profile["target_moisture"],
            "comparisons": profile_comparisons,
        },
        "advisories": advisories[:8],
        "disclaimer": SAFETY_DISCLAIMER,
    }
