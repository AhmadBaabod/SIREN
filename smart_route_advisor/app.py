"""SIREN demo app (Streamlit).   Launch from smart_route_advisor/:   streamlit run app.py

UI only. Forecasting = src.forecasting.predict_traffic (MTGNN), routing = src.route_advisor.recommend_route, glue and
caching = src.app_logic, figures = src.app_plots.
"""
import datetime as dt
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="SIREN Sensor-Network Route Advisor", layout="wide")
STATEMENT = ("SIREN is currently a sensor-network demonstration using historical METR-LA data. "
             "It is not a live traffic service or real GPS navigation system.")
st.title("SIREN: Sensor-Network Smart Route Advisor")
st.warning(STATEMENT)

try:
    import pandas as pd
    from src import app_logic as al, app_plots as ap, config
except ImportError as e:
    st.error(f"A required package is missing: {e.name or e}. Install the dependencies with "
             "`pip install -r requirements.txt` (torch, networkx, pandas, matplotlib, streamlit), then reload.")
    st.stop()

missing = al.missing_dependencies()
if missing:
    st.error("Missing dependencies: " + ", ".join(missing) + ". Install with `pip install " + " ".join(missing) + "`.")
    st.stop()
problems = al.preflight()
if problems:
    st.error("The app cannot start:\n\n" + "\n\n".join(f"- {p}" for p in problems))
    st.stop()


# ------------------------------------------------------------------ cached resources (one per server process)
@st.cache_resource(show_spinner="Loading historical METR-LA data ...")
def get_history():
    return al.load_history()


@st.cache_resource
def get_sensors():
    return al.load_sensors()


@st.cache_resource
def get_forecast_cache():
    """Holds full (12, 207) forecasts keyed by model + window end + window content; the MTGNN model itself is loaded
    once and cached inside predict_traffic."""
    return al.ForecastCache()


try:
    data, stamps = get_history()
    sensors = get_sensors()
except al.AppError as e:
    st.error(str(e))
    st.stop()

ids = sorted(int(s) for s in sensors["sensor_id"])
lo, hi = al.history_bounds(stamps)

# ------------------------------------------------------------------------------------------------ sidebar
sb = st.sidebar
sb.header("Trip")
origin = sb.selectbox("Origin sensor", ids, index=ids.index(al.DEFAULT_ORIGIN) if al.DEFAULT_ORIGIN in ids else 0)
destination = sb.selectbox("Destination sensor", ids,
                           index=ids.index(al.DEFAULT_DESTINATION) if al.DEFAULT_DESTINATION in ids else 1)
horizon = sb.radio("Prediction horizon (minutes)", al.HORIZONS, horizontal=True)
graph_label = sb.radio("Graph", ["Forecast graph (default)", "All-pairs graph"],
                       help="Forecast graph: 1,515 short edges, fewer trips connected. All-pairs: 11,546 longer edges, "
                            "more trips connected. Both come from the same sensor distance table.")
graph = "forecast" if graph_label.startswith("Forecast") else "all_pairs"

sb.header("Historical window")
default_dt = pd.Timestamp(al.DEFAULT_WINDOW_END)
day = sb.date_input("Window ends on (recorded date)", value=default_dt.date(), min_value=lo.date(), max_value=hi.date())
time_ = sb.time_input("Window ends at", value=default_dt.time(), step=300)
sb.caption(f"Recorded history: {lo} to {hi} (5-minute grid). This is an old recording, not live traffic.")
sb.header("Forecast model")
sb.write(f"**{config.MODEL_LABELS[config.DEFAULT_MODEL]}** (selected on validation in Phase 3)")

# ------------------------------------------------------------------------------------------- window + forecast
try:
    t = al.locate_window_end(stamps, dt.datetime.combine(day, time_))
    last_ts = stamps[t]
    window = al.get_window(data, t)
except al.AppError as e:
    st.error(str(e))
    st.stop()

split = al.split_of(t, len(data))
st.subheader("1. Historical window")
c1, c3 = st.columns(2)
c1.metric("Window ends (historical)", str(last_ts))
c3.metric("Phase 3 split", split)
st.caption(f"The window covers the 12 recorded readings from {stamps[t - 11]} to {last_ts}.")
if split == "train":
    st.info("This window lies in the TRAINING part of the recording, so the forecast is in-sample. Use a 'test' window "
            "(2012-06-04 04:10 or later) for an out-of-sample demonstration.")
n_missing = int((window[-1] == 0).sum())
st.caption(f"{n_missing} of {config.N_SENSORS} sensors have no reading (0) at the last step; the baseline cannot use them.")

fc_cache = get_forecast_cache()
try:
    with st.spinner("Running the MTGNN forecast for this window (cached afterwards) ..."):
        full_forecast = fc_cache.get(window, last_ts, model=None)
except al.AppError as e:
    st.error(str(e))
    st.stop()

st.subheader(f"2. MTGNN forecast (+{horizon} min)")
table = al.predicted_speed_table(full_forecast, horizon, sensors)
bad = table[~table["usable"]]
m1, m2, m3 = st.columns(3)
m1.metric("Horizon", f"+{horizon} min")
m2.metric("Mean predicted speed", f"{table.loc[table['usable'], 'predicted_mph'].mean():.1f} mph" if table["usable"].any() else "n/a")
m3.metric("Sensors with an unusable predicted speed", len(bad))
if len(bad):
    st.warning("These predicted speeds cannot be used for routing (zero, negative, non-finite, under 1 mph or over 120 mph); "
               "edges touching these sensors are excluded, no value is substituted.")
    st.dataframe(bad[["sensor_id", "predicted_mph", "problem"]], hide_index=True)
chart_ids = st.multiselect("Sensors to plot", ids, default=[s for s in dict.fromkeys([origin, destination])])
if chart_ids:
    st.pyplot(ap.forecast_figure(window, full_forecast, sensors, chart_ids, horizon))
with st.expander("Predicted speeds of all 207 sensors"):
    st.dataframe(table, hide_index=True)

# ---------------------------------------------------------------------------------------------------- route
st.subheader("3. Route recommendation")
if origin == destination:
    st.warning("Origin and destination are the same sensor: choose two different sensors to get a route.")
    st.stop()
try:
    result = al.recommend(origin, destination, window, last_ts, horizon, graph, full_forecast)
except al.AppError as e:
    st.error(str(e))
    st.stop()

m, b = result["mtgnn"], result["baseline"]
if m["status"] != "ok":
    st.error(f"No MTGNN route is available from {origin} to {destination} on the {graph.replace('_', '-')} graph: {m['reason']}.")
    if graph == "forecast":
        st.info("The forecast graph has 13 disconnected parts, so some trips have no path. Try the All-pairs graph, or "
                "another window if the cause is an unusable speed.")
else:
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Hops", m["hops"])
    r2.metric("Total distance", f"{m['distance_m'] / 1000:.2f} km")
    r3.metric("Estimated time (MTGNN speeds)", f"{m['estimated_time_min']:.1f} min")
    r4.metric("Graph", graph.replace("_", "-"))
    st.write("**Recommended sensor path:** " + " → ".join(str(s) for s in m["route"]))
    st.dataframe(pd.DataFrame(m["edge_details"]).rename(columns={"from": "from sensor", "to": "to sensor"}), hide_index=True)
st.caption("Distances are in meters (an inference from the data, not documented upstream). Each edge uses the harmonic mean of "
           "its two end-sensor speeds. This is a sensor-to-sensor path, not turn-by-turn directions.")
for tag, r in (("MTGNN", m), ("Baseline", b)):
    if r.get("invalid_sensors"):
        with st.expander(f"{tag}: {len(r['invalid_sensors'])} sensors unusable, {r['excluded_edges']} of {r['total_edges']} edges excluded"):
            st.dataframe(pd.DataFrame(r["invalid_sensors"]), hide_index=True)

# ------------------------------------------------------------------------------------------------ comparison
st.subheader("4. Baseline vs MTGNN")
st.markdown("**Baseline** = the last observed speed of each sensor in the window (a router that sees recent traffic but has no "
            "forecast). **MTGNN** = predicted speeds at the chosen horizon. Same cost formula and same routing for both.")
if b["status"] != "ok":
    st.warning(f"No baseline route: {b['reason']}.")
if b["status"] == "ok" and m["status"] == "ok":
    cmp = al.time_comparison(result)
    st.markdown(f"**Route changed:** {'Yes' if cmp['route_changed'] else 'No'}")
    st.write("Baseline path: " + " → ".join(map(str, b["route"])))
    st.write("MTGNN path: " + " → ".join(map(str, m["route"])))
    own, same = cmp["own_speed_source"], cmp["same_forecast"]
    a_col, b_col = st.columns(2)
    with a_col:
        st.markdown("##### (1) Each route with its own speed source")
        st.caption("Baseline route timed with observed speeds; MTGNN route timed with predicted speeds. The two numbers rest on "
                   "different information, so their difference is not a clean measure of route quality.")
        st.metric("Baseline", f"{own['baseline_min']:.2f} min")
        st.caption(f"Baseline route distance: {own['baseline_distance_m'] / 1000:.2f} km")
        st.metric("MTGNN", f"{own['mtgnn_min']:.2f} min")
        st.caption(f"MTGNN route distance: {own['mtgnn_distance_m'] / 1000:.2f} km")
        st.write(f"Difference (MTGNN − baseline): **{own['difference_min']:+.2f} min**")
    with b_col:
        st.markdown("##### (2) Both routes under the same MTGNN forecast")
        st.caption("Both routes timed with the SAME predicted speeds: the fairer comparison of the two routes. It is a "
                   "forecast-based estimate, not a measured travel time.")
        if same["baseline_route_min"] is None:
            st.warning("The baseline route uses an edge that has no usable MTGNN speed, so it cannot be timed under the forecast.")
        else:
            st.metric("Baseline route", f"{same['baseline_route_min']:.2f} min")
            st.metric("MTGNN route", f"{same['mtgnn_route_min']:.2f} min")
            st.write(f"Time saved by the MTGNN route: **{same['time_saved_by_mtgnn_route_min']:+.2f} min**")
    st.pyplot(ap.time_figure(cmp))
    st.caption("A route change or a time gain here is one example on one historical window. It does not show that MTGNN always "
               "improves travel time.")
    lb = al.look_back(result, data, t, horizon)
    with st.expander("Look-back with the speeds actually recorded later (history only)"):
        if lb is None:
            st.write("Not available: the recording has no data that far ahead, or a route needs a sensor with no valid recorded speed.")
        else:
            st.write(f"Speeds recorded at {lb['recorded_at']} applied to both routes: baseline route **{lb['baseline_route_min']:.2f} min**, "
                     f"MTGNN route **{lb['mtgnn_route_min']:.2f} min**. A real router would not have these speeds; this only looks back.")

# ------------------------------------------------------------------------------------------------------ map
st.subheader("5. Where the sensors are")
st.pyplot(ap.map_figure(result, sensors, graph.replace("_", "-")))
st.caption("Markers are sensor LOCATIONS (latitude/longitude). No roads or street geometry are drawn, and nothing here shows the "
           "path a vehicle would drive. Numbers give the order in which the MTGNN route visits the sensors.")
