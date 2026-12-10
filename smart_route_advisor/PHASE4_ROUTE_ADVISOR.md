# Phase 4: Sensor-Network Smart Route Advisor

> **This is a sensor-network routing demonstration, not real GPS navigation.** There are no streets, intersections,
> turn-by-turn directions or street geometry. Nodes are the 207 METR-LA loop sensors; a route is an ordered list of
> sensors. Trips can only start and end at a sensor. Real road routing (for example OpenStreetMap) is future work.

## Architecture
```
window (12 x 207 mph, 0 = missing) + last_timestamp
   |-- baseline speeds: newest row of the window (measured, no model)
   |-- MTGNN speeds:    src.forecasting.predict_traffic(window, ts, horizon_minutes=h)   (existing API, selected model)
   v
edge travel time = distance / speed  (speed per edge from its two end sensors, units below)
   v
NetworkX Dijkstra on travel time, once per speed source  ->  recommend_route(...)  ->  structured dict
```
Files: `src/route_advisor.py` (logic and public API), `src/demo_route.py` (demo + survey), `tests/test_route_advisor.py`.
Phase 2 and 3 files, the notebook, the weights and `results/` are untouched.

## MTGNN integration
`recommend_route` calls `predict_traffic(window, last_timestamp, horizon_minutes=h, model=model)` and nothing else: no model
loading or forecasting logic is duplicated. The default model is `config.DEFAULT_MODEL` (`mtgnn`, the model selected on
validation in Phase 3). The seed handling and caching of `predict_traffic` apply, so the same input gives the same route.
Sensor ids map to forecast columns through `model_index` from `data/processed/sensors.csv` (node attribute of the graph);
the window columns must be in that order. Tests check the mapping for all 207 sensors.

## Sensor graph and the choice between the two
| | Forecast graph (default) | All-pairs graph |
|---|---|---|
| Edges | 1,515 directed pairs (`in_forecast_graph`) | 11,546 directed pairs |
| Longest / mean edge | about 3.9 km / 2.6 km | about 11.9 km / 7.0 km |
| Strongly connected components | 13 | 2 |
| Ordered pairs with a path | about 93.8% | about 99.5% |

**Decision: `graph="forecast"` by default.** Each edge gets one speed, built from its two end sensors. A 7 km edge can step over
slow sensors it never measures (Phase 2 report, finding 2); 2.6 km edges keep the speed assumption closer to what the sensors
see. The price is connectivity: some trips have no route on this graph. That is reported as `status = "no_route"` and never
patched. `graph="all_pairs"` is available for those trips. The distance data is not changed or filtered: the graph is chosen
at call time from `edges.csv`. In the 5-window survey below, the forecast graph routed 85.2% of random pairs and the
all-pairs graph 94.0% (each also loses pairs whose sensors have an unusable speed).

## Routing algorithm
`nx.dijkstra_path` on the edge attribute `time_s`, from origin to destination, run once with baseline speeds and once with
MTGNN speeds. Directed edges are respected. Ties are decided by NetworkX's deterministic order.

## Edge travel time and units
* Edge speed = harmonic mean of the two end-sensor speeds: `v = 2 / (1/v_from + 1/v_to)` (half of the distance at each speed).
* `time_s = distance_m / (v_mph * 0.44704)`. 1 mph = 0.44704 m/s exactly. Distances are meters.
* **The meter unit is an inference** (Phase 2 report, section 3: ratio to GPS distance), not documented upstream.
* One horizon (default 15 min) applies to the whole route; speeds are not advanced along the trip.

## Invalid speeds: nothing is substituted
A speed is valid if finite and `1 <= v <= 120` mph. Zero (METR-LA's missing marker), negative, NaN, inf, below 1 mph and above 120 mph
are invalid. An edge with an invalid speed at either end is **excluded**. The result lists `invalid_sensors` (with reasons),
`excluded_edges`, `usable_edges`, `total_edges`. If no path is left, the status is `no_route` with a reason. No fallback speed is invented,
and `edge_travel_time_s` raises instead of dividing by an invalid speed. The 1 mph and 120 mph bounds are our documented choice.

## Baseline and comparison
* **Baseline** = the last observed row of the window (the measured reading at `last_timestamp`), run through the same cost formula.
  It stands for a router that sees current traffic but has no forecast. Zero readings are missing and handled as above.
* **Smart** = MTGNN speeds at the chosen horizon.
* The result reports both routes, distances, times, the time difference and `route_changed`. Since each route is scored with its own
  speeds, it also scores **both routes under the MTGNN speeds** (`comparison.*_under_mtgnn_speeds`,
  `time_saved_min_under_mtgnn_speeds`), the like-for-like number. It is a forecast-based estimate, not a measured travel time.
* Routes are never forced to differ. Caveat: the two speed sources have different invalid sensors, so a changed route is not always
  caused by traffic, and many changes are tiny (see the survey medians).

## Public API
`recommend_route(origin_sensor, destination_sensor, window, last_timestamp, horizon_minutes=15, graph="forecast", model=None)`
returns a JSON-serialisable dict (schema 1):
`schema, title, status ("ok" | "no_route" | "same_sensor"), origin, destination, horizon_minutes, graph, forecast_model, last_timestamp,
route, distance_m, estimated_time_min, edge_details` (the MTGNN route, at top level for app use), `baseline` and `mtgnn` (status, reason, route,
hops, distance_m, estimated_time_min, edge_details, speed_source, invalid_sensors, excluded_edges, usable_edges, total_edges),
`comparison` (route_changed, distance_difference_m, time_difference_min, the two `*_under_mtgnn_speeds` scores, time_saved_min_under_mtgnn_speeds),
`limitations`. Each edge detail has `from, to, distance_m, speed_mph, time_s`.
Unknown sensor ids, bad horizons (not 5, 10, ..., 60) and wrong window shapes raise `RouteAdvisorError` / `ValueError`.
`origin == destination` returns `status = "same_sensor"` with a zero-length route and no forecast.

## Run
From `smart_route_advisor/`:
```
python -m src.demo_route                                   # one test-split window (2012-06-18 17:00), seeded sensor pair
python -m src.demo_route --origin 760650 --destination 773916 --window-end "2012-06-18 17:00" --horizon 30 --graph all_pairs
python -m src.demo_route --survey 5 --pairs 100            # statistics over 5 test weekday windows x 100 pairs
python -m pytest tests -q                                   # full suite
```
Needs the packages in `requirements.txt` (torch, networkx, pytest). Raw data is downloaded by `python -m src.graph_builder` if missing.

## Sample output (actual run, default graph)
```
(no pair given: seeded pick 760650 -> 773916, chosen by hop count only, not by outcome)

SIREN - Sensor-Network Smart Route Advisor
(sensor-network demonstration: not GPS, not turn-by-turn, no street geometry)

Origin:      760650
Destination: 773916
Window ends: 2012-06-18 17:00:00   horizon: +15 min   graph: forecast   model: mtgnn

Baseline route (latest observed row of the window (reading at 2012-06-18 17:00:00)):
  760650 -> 772669 -> 716953 -> 716956 -> 759591 -> 759602 -> 761599 -> 717576 -> 773906 -> 718204 -> 773916   [10 hops]
MTGNN route (MTGNN forecast at +15 min):
  760650 -> 772669 -> 716953 -> 716956 -> 759602 -> 761599 -> 717576 -> 718204 -> 773916   [8 hops]

Baseline distance: 17975 m
MTGNN distance:    17976 m

Baseline estimated time (baseline speeds): 14.16 min
MTGNN estimated time (MTGNN speeds):       15.07 min
Time difference (MTGNN - baseline, each under its own speeds): +0.91 min
Baseline route scored with MTGNN speeds:   15.17 min -> time saved by the MTGNN route: +0.10 min

Route changed: Yes
  [baseline] 11 sensors with an unusable speed, 142 of 1515 edges excluded: [717481, 717510, 717513, 717610, 718045, 718072, 718076, 762329]...

MTGNN route, edge by edge (distance, speed assigned to the edge, time):
  760650 -> 772669: 2270 m at 22.4 mph = 226 s
  772669 -> 716953: 2458 m at 39.9 mph = 138 s
  716953 -> 716956: 1785 m at 49.8 mph = 80 s
  716956 -> 759602: 2366 m at 63.3 mph = 84 s
  759602 -> 761599: 2318 m at 62.0 mph = 84 s
  761599 -> 717576: 2545 m at 58.6 mph = 97 s
  717576 -> 718204: 3176 m at 53.5 mph = 133 s
  718204 -> 773916: 1058 m at 37.6 mph = 63 s

Limitations:
  Sensor-network demonstration, not GPS or turn-by-turn navigation; no street geometry.
  Edges are sensor-to-sensor distance pairs (meters inferred, not documented), not road segments.
  One speed per edge (harmonic mean of its two end sensors), one horizon for the whole route.
```

## Survey (actual run; `python -m src.demo_route --survey 5 --pairs 100`, then the same with `--graph all_pairs`)
```
SURVEY  graph=forecast  horizon=+15 min  5 test-split weekday windows x 100 random pairs
  pairs asked: 500; both methods found a route: 426 (85.2%)
  routes that differ between baseline and MTGNN: 332 (77.9% of routable pairs)
  baseline route scored with MTGNN speeds minus MTGNN route time (forecast-based): mean 0.900 min, median 0.038 min, max 27.99 min over 426 pairs
  Among 272 changed routes scored with the speeds that were really recorded at +15 min (look-back only, valid speeds required): MTGNN route faster 174, baseline route faster 98, equal 0; mean advantage of MTGNN route +0.290 min
  These are sensor-network estimates on a handful of windows, not a proof of better real-world navigation.
SURVEY  graph=all_pairs  horizon=+15 min  5 test-split weekday windows x 100 random pairs
  pairs asked: 500; both methods found a route: 470 (94.0%)
  routes that differ between baseline and MTGNN: 298 (63.4% of routable pairs)
  baseline route scored with MTGNN speeds minus MTGNN route time (forecast-based): mean 0.546 min, median 0.028 min, max 7.40 min over 470 pairs
  Among 250 changed routes scored with the speeds that were really recorded at +15 min (look-back only, valid speeds required): MTGNN route faster 157, baseline route faster 93, equal 0; mean advantage of MTGNN route +0.331 min
  These are sensor-network estimates on a handful of windows, not a proof of better real-world navigation.
```
Reading it honestly: most routes differ somewhere, but the median gain under the forecast is only a few seconds; the mean is pulled by a few large cases.
On the changed routes scored with speeds recorded at +15 min, the MTGNN route was faster in about 64% of cases (174 of 272; 157 of 250 = 63% on the all-pairs graph), baseline in the rest.
This is 5 windows, one horizon, and only routes whose sensors all have valid recorded speeds; it is evidence of a sensible tendency, not proof.

## Limitations and assumptions
1. Sensor-network demonstration, not GPS, not turn-by-turn, no street geometry; start and end only at sensors.
2. Edges are sensor-to-sensor distance pairs (up to 3.9 km on the default graph), not road segments; one speed per edge.
3. Distance units (meters) are inferred; the edge direction semantics are inferred too (Phase 2 report).
4. Speeds are in mph and sensor speeds are point measurements; unmeasured stretches use the end-sensor harmonic mean.
5. One forecast horizon for the whole trip; no time-dependent routing, no incidents, signals or turn costs.
6. The forecast graph does not connect every pair (13 components); the advisor says so rather than inventing a path.
7. Forecast quality is Phase 3's (MTGNN test MAE 2.69 / 3.05 / 3.49 mph at 15 / 30 / 60 min); routes inherit those errors.
8. Not future work done here: OpenStreetMap snapping, GUI/app, deployment.
