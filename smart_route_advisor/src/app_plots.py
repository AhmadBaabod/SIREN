"""Matplotlib figures for the SIREN demo app (no Streamlit import; each function returns a Figure).

The map shows SENSOR LOCATIONS only. No roads or street geometry are drawn and nothing connects the markers: the numbers
give the order in which the route visits the sensors.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import config  # noqa: E402

C_BASE, C_MTGNN, C_OBS, C_GRID = "#d95f02", "#1b6ca8", "#555555", "#dddddd"


def forecast_figure(window: np.ndarray, full_forecast: np.ndarray, sensors, sensor_ids: list[int], horizon_minutes: int):
    """Last observed hour (0 = missing, drawn as gaps) and the MTGNN forecast for the next hour, for chosen sensors."""
    idx = dict(zip(sensors["sensor_id"].astype(int), sensors["model_index"].astype(int)))
    past = np.arange(-(config.SEQ_IN - 1) * config.STEP_MINUTES, 1, config.STEP_MINUTES)
    fut = np.arange(1, config.SEQ_OUT + 1) * config.STEP_MINUTES
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    colors = plt.get_cmap("tab10").colors
    for k, s in enumerate(sensor_ids):
        i, c = idx[int(s)], colors[k % 10]
        obs = np.where(window[:, i] > 0, window[:, i], np.nan)
        ax.plot(past, obs, "-o", ms=3, color=c, label=f"{s} observed")
        ax.plot(np.r_[0, fut], np.r_[obs[-1], full_forecast[:, i]], "--s", ms=3, color=c, label=f"{s} MTGNN forecast")
    ax.axvline(0, color=C_OBS, lw=0.8)
    ax.axvline(horizon_minutes, color=C_MTGNN, lw=0.8, ls=":")
    ax.text(horizon_minutes, ax.get_ylim()[0], f" +{horizon_minutes} min", color=C_MTGNN, va="bottom", fontsize=8)
    ax.set_xlabel("minutes relative to the window end (0 = last observed reading)")
    ax.set_ylabel("speed (mph)")
    ax.grid(color=C_GRID)
    ax.legend(fontsize=7, ncol=min(4, 2 * len(sensor_ids)), loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    ax.set_title("Observed speeds (recorded) and MTGNN forecast", fontsize=10)
    fig.tight_layout()
    return fig


def time_figure(cmp: dict):
    """Two separate panels: (1) each route with its own speed source, (2) both routes under the same MTGNN forecast."""
    own, same = cmp["own_speed_source"], cmp["same_forecast"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    panels = [("Each route, its own speed source", [("Baseline route\n(observed speeds)", own["baseline_min"], C_BASE),
                                                     ("MTGNN route\n(MTGNN speeds)", own["mtgnn_min"], C_MTGNN)]),
              ("Both routes, same MTGNN forecast", [("Baseline route", same["baseline_route_min"], C_BASE),
                                                     ("MTGNN route", same["mtgnn_route_min"], C_MTGNN)])]
    top = max([v for _, bars in panels for _, v, _ in bars if v is not None] or [1.0])
    for ax, (title, bars) in zip(axes, panels):
        for k, (label, v, c) in enumerate(bars):
            if v is None:
                ax.text(k, top * 0.05, "n/a", ha="center", color=C_OBS)
            else:
                ax.bar(k, v, color=c, width=0.6)
                ax.text(k, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", color=C_GRID)
        ax.set_ylim(0, top * 1.18)
    axes[0].set_ylabel("estimated travel time (min)")
    fig.tight_layout()
    return fig


def map_figure(result: dict, sensors, graph_name: str):
    """Sensor locations (grey), the baseline route and the MTGNN route as NUMBERED markers. No lines, no roads."""
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.scatter(sensors["longitude"], sensors["latitude"], s=10, color="#bbbbbb", label="METR-LA sensors", zorder=1)
    pos = {int(r.sensor_id): (r.longitude, r.latitude) for r in sensors.itertuples()}
    b, m = result["baseline"], result["mtgnn"]
    if b.get("status") == "ok":
        xs, ys = zip(*(pos[s] for s in b["route"]))
        ax.scatter(xs, ys, s=95, facecolors="none", edgecolors=C_BASE, linewidths=1.8, label="baseline route sensors", zorder=2)
    if m.get("status") == "ok":
        xs, ys = zip(*(pos[s] for s in m["route"]))
        ax.scatter(xs, ys, s=38, color=C_MTGNN, label="MTGNN route sensors", zorder=3)
        for k, s in enumerate(m["route"], 1):
            ax.annotate(str(k), pos[s], xytext=(4, 4), textcoords="offset points", fontsize=7, color=C_MTGNN, zorder=4)
    for sid, label, c in ((result["origin"], "origin", "#2a9d3f"), (result["destination"], "destination", "#c0392b")):
        ax.scatter(*pos[sid], s=170, marker="*", color=c, zorder=5, label=f"{label} {sid}")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_aspect(1 / np.cos(np.radians(sensors["latitude"].mean())))
    ax.grid(color=C_GRID)
    ax.legend(fontsize=7, loc="best")
    ax.set_title(f"Sensor locations only: not a road map ({graph_name} graph; numbers = visiting order)", fontsize=9)
    fig.tight_layout()
    return fig
