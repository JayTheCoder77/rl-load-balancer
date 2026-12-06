"""
simpy_animation.py  —  SDN Load-Balancing Interactive Visualisation
====================================================================

A fully interactive, user-friendly animation that shows:
  * WHERE requests originate (animated source burst at h0)
  * HOW each request is routed (colour-coded animated packets with labels)
  * WHAT policy is making the decision (switchable live)
  * Live event log with per-request routing decisions
  * Real-time utilisation, latency & packet-loss charts
  * Interactive controls: policy picker, scenario picker, speed slider,
    pause/resume button — all rendered inside the matplotlib window.

Usage
-----
    python scripts/simpy_animation.py
    python scripts/simpy_animation.py --scenario high --policy "Round Robin"
    python scripts/simpy_animation.py --duration
     120
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

# -- matplotlib backend (try interactive ones first) -------------------------
import matplotlib
for _backend in ("TkAgg", "Qt5Agg", "QtAgg", "WxAgg", "MacOSX"):
    try:
        matplotlib.use(_backend)
        import matplotlib.pyplot as _plt_test   # noqa: F401
        break
    except Exception:
        continue

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, RadioButtons, Slider
import numpy as np

# -- project imports ---------------------------------------------------------
from sdn_rl.config import Config
from sdn_rl.environment import LoadBalancingEnv
from sdn_rl.baselines import (
    ShortestPathPolicy, RoundRobinPolicy, WeightedRoundRobinPolicy,
    LeastLoadedPolicy, RandomPolicy, ECMPHashPolicy,
    PowerOfTwoChoicesPolicy, AdaptiveThresholdPolicy,
)

# ===========================================================================
# COLOUR PALETTE
# ===========================================================================
BG       = "#0d1117"
PANEL_BG = "#161b22"
BORDER   = "#30363d"
ACCENT   = "#58a6ff"
ORANGE   = "#f78166"
GREEN    = "#3fb950"
YELLOW   = "#d29922"
PURPLE   = "#bc8cff"
GREY     = "#8b949e"
WHITE    = "#e6edf3"

PATH_COLORS = ["#58a6ff", "#3fb950", "#d29922"]   # blue, green, yellow
PATH_LABELS = [
    "Path 0  h0->s0->s1->h1",
    "Path 1  h0->s2->s3->h1",
    "Path 2  h0->s2->s1->h1",
]
PATH_CAPS = [60, 100, 40]   # Mbps

POLICY_MAP = {
    "Least Loaded":   lambda: LeastLoadedPolicy(),
    "Round Robin":    lambda: RoundRobinPolicy(),
    "Shortest Path":  lambda: ShortestPathPolicy(),
    "Random":         lambda: RandomPolicy(42),
    "ECMP/Hash":      lambda: ECMPHashPolicy(),
    "Pow-2 Choices":  lambda: PowerOfTwoChoicesPolicy(42),
    "Adapt. Thresh.": lambda: AdaptiveThresholdPolicy(0.70),
    "Weighted RR":    lambda: WeightedRoundRobinPolicy(),
}
POLICY_NAMES   = list(POLICY_MAP.keys())
SCENARIO_NAMES = ["low", "medium", "high", "burst", "periodic", "dynamic"]

# ===========================================================================
# TOPOLOGY
# ===========================================================================
NODE_POS = {
    "h0": (0.06, 0.50),
    "s0": (0.33, 0.80),
    "s1": (0.60, 0.80),
    "s2": (0.33, 0.20),
    "s3": (0.60, 0.20),
    "h1": (0.94, 0.50),
}

PATH_SEGS = [
    [("h0", "s0"), ("s0", "s1"), ("s1", "h1")],
    [("h0", "s2"), ("s2", "s3"), ("s3", "h1")],
    [("h0", "s2"), ("s2", "s1"), ("s1", "h1")],
]

ALL_EDGES: set = set()
for _segs in PATH_SEGS:
    for _e in _segs:
        ALL_EDGES.add(_e)


# ===========================================================================
# PACKET  (animated request blob)
# ===========================================================================
@dataclass
class Packet:
    req_id:   int
    path_idx: int
    progress: float = 0.0   # 0 -> 1
    alive:    bool  = True
    policy:   str   = ""


# ===========================================================================
# SHARED DATA  (simulation thread -> animation thread)
# ===========================================================================
class SimData:
    MAX_LOG = 120

    def __init__(self):
        self.lock          = threading.Lock()
        self.done          = False
        self.paused        = False
        self.t:            List[float] = []
        self.util:         List[List[float]] = [[], [], []]
        self.latency:      List[float] = []
        self.pkt_loss:     List[float] = []
        self.action_hist   = [0, 0, 0]
        self.packets:      List[Packet] = []
        self._req_counter  = itertools.count(1)
        self.source_pulses: List[float] = []
        self.log:          deque = deque(maxlen=self.MAX_LOG)
        self.step_count    = 0
        self.current_time  = 0.0
        self.desired_policy   = POLICY_NAMES[0]
        self.desired_scenario = "medium"
        self.speed            = 1.0
        self.restart_flag     = False

    def record_step(self, t: float, utils, lat: float, loss: float,
                    action: int, policy_name: str, scenario: str):
        req_id = next(self._req_counter)
        path_label = PATH_LABELS[action] if action < 3 else f"Path {action}"
        with self.lock:
            self.t.append(t)
            for i, u in enumerate(utils[:3]):
                self.util[i].append(float(u))
            self.latency.append(float(lat))
            self.pkt_loss.append(float(loss))
            if action < 3:
                self.action_hist[action] += 1
            self.packets.append(Packet(req_id, action, policy=policy_name))
            self.source_pulses.append(0.0)
            self.step_count += 1
            self.current_time = t
            log_line = (
                f"  [{t:6.1f}s]  Req#{req_id:04d}  ->  {path_label}  "
                f"({policy_name})  lat={lat:.1f}ms  loss={loss:.2f}%"
            )
            self.log.appendleft(log_line)

    def advance_packets(self, speed: float = 0.06):
        with self.lock:
            for p in self.packets:
                if p.alive:
                    p.progress += speed
                    if p.progress >= 1.0:
                        p.alive = False
            for i in range(len(self.source_pulses)):
                self.source_pulses[i] += 0.035
            self.source_pulses = [v for v in self.source_pulses if v < 1.0]


# ===========================================================================
# SIMULATION THREAD
# ===========================================================================
def run_simulation(data: SimData, cfg: dict, init_scenario: str,
                   duration: float, init_policy: str):
    def make_env(scenario: str):
        cfg2 = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
        cfg2["simulation"] = dict(cfg["simulation"])
        cfg2["simulation"]["duration"] = duration
        env = LoadBalancingEnv(cfg2, seed=42, scenario=scenario)
        env.reset()
        return env

    current_scenario    = init_scenario
    current_policy_name = init_policy
    policy = POLICY_MAP[current_policy_name]()
    env    = make_env(current_scenario)

    while True:
        with data.lock:
            if data.restart_flag:
                data.restart_flag = False
                data.done = False
                data.t.clear()
                for u in data.util:
                    u.clear()
                data.latency.clear()
                data.pkt_loss.clear()
                data.action_hist = [0, 0, 0]
                data.packets.clear()
                data.source_pulses.clear()
                data.log.clear()
                data.step_count = 0
            new_scenario = data.desired_scenario
            new_policy   = data.desired_policy
            speed        = data.speed
            paused       = data.paused

        if paused:
            time.sleep(0.1)
            continue

        if new_scenario != current_scenario or new_policy != current_policy_name:
            current_scenario    = new_scenario
            current_policy_name = new_policy
            policy = POLICY_MAP[current_policy_name]()
            env    = make_env(current_scenario)

        try:
            action = policy.select(env)
        except Exception:
            action = 0

        state, reward, done, info = env.step(action)
        utils = info.get("path_utilizations", [0.0, 0.0, 0.0])
        if not isinstance(utils, (list, tuple)):
            utils = state[:3].tolist()

        data.record_step(
            info["time"], utils,
            info["latency"], info["packet_loss"],
            action, current_policy_name, current_scenario,
        )

        delay = 0.03 / max(speed, 0.1)
        time.sleep(delay)

        if done:
            with data.lock:
                data.done = True
            time.sleep(2.0)
            env = make_env(current_scenario)
            with data.lock:
                data.done = False


# ===========================================================================
# FIGURE LAYOUT
# ===========================================================================
def build_figure():
    fig = plt.figure(figsize=(18, 10), facecolor=BG)
    try:
        fig.canvas.manager.set_window_title(
            "SDN Load-Balancing -- Interactive Animation"
        )
    except Exception:
        pass

    outer = gridspec.GridSpec(
        1, 3, figure=fig,
        left=0.01, right=0.99,
        top=0.93, bottom=0.04,
        wspace=0.04,
        width_ratios=[0.18, 0.48, 0.34],
    )

    ctrl_ax = fig.add_subplot(outer[0, 0])
    ctrl_ax.set_facecolor(PANEL_BG)
    for sp in ctrl_ax.spines.values():
        sp.set_color(BORDER)
    ctrl_ax.set_xticks([])
    ctrl_ax.set_yticks([])

    centre_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0, 1],
        hspace=0.08, height_ratios=[0.62, 0.38],
    )
    topo_ax = fig.add_subplot(centre_gs[0, 0])
    log_ax  = fig.add_subplot(centre_gs[1, 0])

    right_gs = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=outer[0, 2],
        hspace=0.45, height_ratios=[0.36, 0.36, 0.28],
    )
    util_ax    = fig.add_subplot(right_gs[0, 0])
    latency_ax = fig.add_subplot(right_gs[1, 0])
    pie_ax     = fig.add_subplot(right_gs[2, 0])

    for ax in (topo_ax, log_ax, util_ax, latency_ax, pie_ax):
        ax.set_facecolor(PANEL_BG)
        for sp in ax.spines.values():
            sp.set_color(BORDER)
        ax.tick_params(colors=GREY, labelsize=7.5)

    fig.text(
        0.5, 0.965,
        "SDN Load-Balancing  *  Interactive SimPy Animation",
        ha="center", va="center", fontsize=13, fontweight="bold",
        color=ACCENT,
        path_effects=[pe.withStroke(linewidth=3, foreground=BG)],
    )

    return fig, dict(
        ctrl=ctrl_ax, topo=topo_ax, log=log_ax,
        util=util_ax, latency=latency_ax, pie=pie_ax,
    )


# ===========================================================================
# PANEL 1 -- TOPOLOGY
# ===========================================================================
_topo_init     = [False]
_topo_dyn_art: list = []


def _draw_topo_static(ax):
    ax.clear()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor(PANEL_BG)
    ax.set_title(
        "Network Topology  --  watch requests flow!",
        color=ACCENT, fontsize=9, pad=5, fontweight="bold",
    )

    for u, v in ALL_EDGES:
        x0, y0 = NODE_POS[u]
        x1, y1 = NODE_POS[v]
        ax.plot([x0, x1], [y0, y1], color=BORDER, lw=2.5, zorder=1,
                solid_capstyle="round")

    for pi, segs in enumerate(PATH_SEGS):
        for u, v in segs:
            x0, y0 = NODE_POS[u]
            x1, y1 = NODE_POS[v]
            ax.annotate(
                "", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=PATH_COLORS[pi],
                    lw=1.4, alpha=0.22,
                    mutation_scale=10,
                ),
                zorder=2,
            )

    for node, (x, y) in NODE_POS.items():
        is_host = node.startswith("h")
        color   = "#1f6feb" if is_host else "#21262d"
        border  = ACCENT   if is_host else GREY
        size    = 320 if is_host else 200
        ax.scatter(x, y, s=size, c=color, edgecolors=border,
                   linewidths=2, zorder=5)
        ax.text(x, y, node, ha="center", va="center",
                fontsize=7.5, color="white", fontweight="bold", zorder=6)

    ax.text(NODE_POS["h0"][0], NODE_POS["h0"][1] + 0.10,
            "Source\n(h0)", ha="center", fontsize=7, color=ACCENT,
            fontweight="bold")
    ax.text(NODE_POS["h1"][0], NODE_POS["h1"][1] + 0.10,
            "Destination\n(h1)", ha="center", fontsize=7, color=GREEN,
            fontweight="bold")

    for i, (lbl, col) in enumerate(zip(PATH_LABELS, PATH_COLORS)):
        ax.plot([], [], color=col, lw=2.5, label=lbl)
    ax.legend(loc="lower right", fontsize=6.5, framealpha=0.25,
              labelcolor="white", facecolor=PANEL_BG, edgecolor=BORDER)


def update_topology(ax, data: SimData):
    global _topo_dyn_art

    if not _topo_init[0]:
        _draw_topo_static(ax)
        _topo_init[0] = True

    for a in _topo_dyn_art:
        try:
            a.remove()
        except Exception:
            pass
    _topo_dyn_art = []

    data.advance_packets(speed=0.055)

    with data.lock:
        packets_snap = [
            (p.req_id, p.path_idx, p.progress, p.policy)
            for p in data.packets if p.alive
        ]
        action_hist = list(data.action_hist)
        pulses      = list(data.source_pulses)

    hx, hy = NODE_POS["h0"]
    for prog in pulses:
        radius = 0.04 + prog * 0.10
        alpha  = max(0, 0.8 - prog)
        ring = plt.Circle((hx, hy), radius, color=ACCENT,
                           fill=False, lw=1.5, alpha=alpha, zorder=3)
        ax.add_patch(ring)
        _topo_dyn_art.append(ring)

    total = max(sum(action_hist), 1)
    for pi, segs in enumerate(PATH_SEGS):
        weight = action_hist[pi] / total
        lw     = 1.5 + 5.0 * weight
        alpha  = 0.15 + 0.65 * weight
        for u, v in segs:
            x0, y0 = NODE_POS[u]
            x1, y1 = NODE_POS[v]
            ln, = ax.plot([x0, x1], [y0, y1],
                          color=PATH_COLORS[pi],
                          lw=lw, alpha=alpha, zorder=2,
                          solid_capstyle="round")
            _topo_dyn_art.append(ln)

    for req_id, path_idx, progress, policy_name in packets_snap:
        segs   = PATH_SEGS[path_idx]
        n_segs = len(segs)
        seg_f  = 1.0 / n_segs
        s_idx  = min(int(progress / seg_f), n_segs - 1)
        local  = (progress - s_idx * seg_f) / seg_f
        u, v   = segs[s_idx]
        x0, y0 = NODE_POS[u]
        x1, y1 = NODE_POS[v]
        px = x0 + local * (x1 - x0)
        py = y0 + local * (y1 - y0)

        col  = PATH_COLORS[path_idx]
        glow = plt.Circle((px, py), 0.035, color=col,
                           alpha=0.18, zorder=4)
        ax.add_patch(glow)
        _topo_dyn_art.append(glow)

        dot = ax.scatter(px, py, s=80, c=col, zorder=6,
                         edgecolors="white", linewidths=0.8)
        _topo_dyn_art.append(dot)

        lbl = ax.text(px, py + 0.065, f"#{req_id}",
                      ha="center", va="bottom", fontsize=5.5,
                      color=col, fontweight="bold", zorder=7, alpha=0.9)
        _topo_dyn_art.append(lbl)

    for i in range(3):
        pct = action_hist[i] / max(total, 1) * 100
        t = ax.text(
            0.01 + i * 0.13, 0.01,
            f"P{i}: {pct:.0f}%",
            transform=ax.transAxes, fontsize=6.5,
            color=PATH_COLORS[i], va="bottom", fontweight="bold",
            bbox=dict(fc=PANEL_BG, ec="none", alpha=0.6, pad=1),
        )
        _topo_dyn_art.append(t)


# ===========================================================================
# PANEL 2 -- EVENT LOG
# ===========================================================================
_log_artists: list = []


def update_log_panel(ax, data: SimData):
    global _log_artists
    for a in _log_artists:
        try:
            a.remove()
        except Exception:
            pass
    _log_artists = []

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    title = ax.text(
        0.01, 0.97, ">>  Live Routing Event Log",
        transform=ax.transAxes, fontsize=8.5, color=ACCENT,
        va="top", fontweight="bold",
    )
    _log_artists.append(title)

    with data.lock:
        log_snap = list(data.log)

    visible = log_snap[:18]
    for idx, line in enumerate(visible):
        col = GREY
        for pi in range(3):
            if f"Path {pi}" in line:
                col = PATH_COLORS[pi]
                break
        alpha = max(0.35, 1.0 - idx * 0.045)
        t = ax.text(
            0.01, 0.91 - idx * 0.048, line,
            transform=ax.transAxes, fontsize=6.2,
            color=col, va="top", alpha=alpha,
            fontfamily="monospace",
        )
        _log_artists.append(t)


# ===========================================================================
# PANEL 3 -- UTILISATION BARS
# ===========================================================================
_util_init_done = [False]
_util_artists: list = []


def _init_util(ax):
    ax.set_title("Link Utilisation  (live)", color=ACCENT,
                 fontsize=8.5, pad=4)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(
        [f"Path 0\n{PATH_CAPS[0]} Mbps",
         f"Path 1\n{PATH_CAPS[1]} Mbps",
         f"Path 2\n{PATH_CAPS[2]} Mbps"],
        fontsize=7, color=GREY,
    )
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"],
                       fontsize=7, color=GREY)
    ax.axhline(0.80, color=ORANGE, ls="--", lw=0.8, alpha=0.6)
    ax.text(2.6, 0.80, "80%", color=ORANGE, fontsize=6.5,
            va="center", clip_on=False)
    ax.set_facecolor(PANEL_BG)


def update_util(ax, data: SimData):
    global _util_artists, _util_init_done
    if not _util_init_done[0]:
        _init_util(ax)
        _util_init_done[0] = True
    for a in _util_artists:
        try:
            a.remove()
        except Exception:
            pass
    _util_artists = []

    with data.lock:
        utils = [u[-1] if u else 0.0 for u in data.util]

    for i, u in enumerate(utils):
        col = GREEN if u < 0.6 else (YELLOW if u < 0.8 else ORANGE)
        bar = ax.bar(i, u, color=col, alpha=0.85, width=0.6,
                     edgecolor=BORDER, linewidth=0.8)
        _util_artists.extend(bar)
        pct = ax.text(i, u + 0.025, f"{u * 100:.1f}%",
                      ha="center", va="bottom", fontsize=8,
                      color="white", fontweight="bold")
        _util_artists.append(pct)


# ===========================================================================
# PANEL 4 -- LATENCY + LOSS
# ===========================================================================
_lat_ax2       = [None]
_lat_init_done = [False]
_lat_artists: list = []


def _init_latency(ax):
    ax.set_title("Latency & Packet Loss  (live)", color=ACCENT,
                 fontsize=8.5, pad=4)
    ax.set_xlabel("Sim time (s)", fontsize=7.5, color=GREY)
    ax.set_ylabel("Latency (ms)", fontsize=7.5, color=ACCENT)
    ax.tick_params(axis="y", colors=ACCENT, labelsize=7)
    ax2 = ax.twinx()
    ax2.set_facecolor(PANEL_BG)
    ax2.set_ylabel("Loss (%)", fontsize=7.5, color=ORANGE)
    ax2.tick_params(axis="y", colors=ORANGE, labelsize=7)
    for sp in ax2.spines.values():
        sp.set_color(BORDER)
    _lat_ax2[0] = ax2


def update_latency(ax, data: SimData):
    global _lat_artists, _lat_init_done
    if not _lat_init_done[0]:
        _init_latency(ax)
        _lat_init_done[0] = True
    for a in _lat_artists:
        try:
            a.remove()
        except Exception:
            pass
    _lat_artists = []

    ax2 = _lat_ax2[0]

    with data.lock:
        ts   = list(data.t)
        lats = list(data.latency)
        loss = list(data.pkt_loss)

    if len(ts) < 2:
        return

    W = 15

    def smooth(arr):
        return [np.mean(arr[max(0, i - W):i + 1]) for i in range(len(arr))]

    sl  = smooth(lats)
    slo = smooth(loss)

    ln1, = ax.plot(ts, sl,  color=ACCENT,  lw=2.0, alpha=0.9)
    ln2, = ax2.plot(ts, slo, color=ORANGE, lw=1.6, ls="--", alpha=0.85)
    _lat_artists += [ln1, ln2]

    fill = ax.fill_between(
        ts, sl, 50,
        where=[v > 50 for v in sl],
        color=ORANGE, alpha=0.15, interpolate=True,
    )
    _lat_artists.append(fill)

    sla = ax.axhline(50, color=ORANGE, ls=":", lw=0.8, alpha=0.45)
    _lat_artists.append(sla)

    ax.set_xlim(0, max(ts) + 1)
    ax.set_ylim(0, max(max(lats) * 1.15, 60))
    ax2.set_ylim(0, max(max(loss) * 1.5, 2))

    try:
        ax.get_legend().remove()
    except Exception:
        pass
    leg = ax.legend(
        handles=[
            mpatches.Patch(color=ACCENT, label="Latency (ms)"),
            mpatches.Patch(color=ORANGE, label="Loss (%)"),
        ],
        loc="upper left", fontsize=6, framealpha=0.2,
        facecolor=PANEL_BG, edgecolor=BORDER, labelcolor="white",
    )
    _lat_artists.append(leg)


# ===========================================================================
# PANEL 5 -- REQUEST DISTRIBUTION PIE
# ===========================================================================
_pie_artists: list = []


def update_pie(ax, data: SimData):
    global _pie_artists
    for a in _pie_artists:
        try:
            a.remove()
        except Exception:
            pass
    _pie_artists = []

    with data.lock:
        hist = list(data.action_hist)

    total = sum(hist)
    if total == 0:
        t = ax.text(0.5, 0.5, "No data yet...",
                    transform=ax.transAxes, ha="center",
                    va="center", color=GREY, fontsize=8)
        _pie_artists.append(t)
        return

    ax.clear()
    ax.set_facecolor(PANEL_BG)
    ax.set_title("Request Distribution", color=ACCENT,
                 fontsize=8.5, pad=4)

    labels  = [f"P{i}\n{hist[i]}" for i in range(3)]
    explode = [0.05] * 3
    wedges, texts, autotexts = ax.pie(
        hist, labels=labels, colors=PATH_COLORS,
        autopct="%1.0f%%", explode=explode, startangle=90,
        textprops={"color": WHITE, "fontsize": 7},
        wedgeprops={"edgecolor": BG, "linewidth": 1.5},
    )
    for at in autotexts:
        at.set_fontsize(7)
        at.set_color(BG)
        at.set_fontweight("bold")
    _pie_artists.extend(wedges + texts + autotexts)


# ===========================================================================
# CONTROL PANEL (matplotlib widgets in left column)
# ===========================================================================
class ControlPanel:
    def __init__(self, fig, data: SimData, init_policy: str,
                 init_scenario: str):
        self.fig     = fig
        self.data    = data
        self.widgets = []   # keep refs so GC doesn't collect

        LEFT = 0.013
        W    = 0.163
        top  = 0.88

        def ax_at(y, h):
            return fig.add_axes([LEFT, y, W, h])

        fig.text(LEFT + W / 2, top + 0.03, "Controls",
                 ha="center", color=ACCENT, fontsize=9, fontweight="bold")

        # Policy radio
        fig.text(LEFT, top - 0.01, "Routing Policy",
                 color=GREY, fontsize=7.5)
        pol_h  = len(POLICY_NAMES) * 0.030 + 0.02
        ax_pol = ax_at(top - 0.03 - pol_h, pol_h)
        ax_pol.set_facecolor("#1c2128")
        for sp in ax_pol.spines.values():
            sp.set_color(BORDER)
        self.radio_pol = RadioButtons(
            ax_pol, POLICY_NAMES,
            active=POLICY_NAMES.index(init_policy),
            activecolor=ACCENT,
        )
        for lbl in self.radio_pol.labels:
            lbl.set_color(WHITE)
            lbl.set_fontsize(7.0)
        self.radio_pol.on_clicked(self._set_policy)
        self.widgets.append(self.radio_pol)

        # Scenario radio
        gap = top - 0.03 - pol_h - 0.06
        fig.text(LEFT, gap + 0.01, "Traffic Scenario",
                 color=GREY, fontsize=7.5)
        sc_h  = len(SCENARIO_NAMES) * 0.030 + 0.02
        ax_sc = ax_at(gap - sc_h, sc_h)
        ax_sc.set_facecolor("#1c2128")
        for sp in ax_sc.spines.values():
            sp.set_color(BORDER)
        self.radio_sc = RadioButtons(
            ax_sc, SCENARIO_NAMES,
            active=SCENARIO_NAMES.index(init_scenario),
            activecolor=GREEN,
        )
        for lbl in self.radio_sc.labels:
            lbl.set_color(WHITE)
            lbl.set_fontsize(7.0)
        self.radio_sc.on_clicked(self._set_scenario)
        self.widgets.append(self.radio_sc)

        # Speed slider
        sp_top = gap - sc_h - 0.06
        fig.text(LEFT, sp_top + 0.005, "Simulation Speed",
                 color=GREY, fontsize=7.5)
        ax_spd = ax_at(sp_top - 0.035, 0.025)
        ax_spd.set_facecolor("#1c2128")
        self.slider_spd = Slider(ax_spd, "", 0.25, 4.0,
                                 valinit=1.0, valstep=0.25, color=PURPLE)
        self.slider_spd.label.set_color(GREY)
        self.slider_spd.valtext.set_color(WHITE)
        self.slider_spd.on_changed(self._set_speed)
        self.widgets.append(self.slider_spd)
        for v, lbl in [(0.25, "1/4x"), (1.0, "1x"), (2.0, "2x"), (4.0, "4x")]:
            ax_spd.text(
                (v - 0.25) / (4.0 - 0.25), -0.9, lbl,
                transform=ax_spd.transAxes, ha="center",
                fontsize=6, color=GREY,
            )

        # Pause button
        btn_top = sp_top - 0.035 - 0.055
        ax_btn  = ax_at(btn_top, 0.040)
        self.btn_pause = Button(ax_btn, "Pause",
                                color="#21262d", hovercolor="#30363d")
        self.btn_pause.label.set_color(WHITE)
        self.btn_pause.label.set_fontsize(8)
        self.btn_pause.on_clicked(self._toggle_pause)
        self.widgets.append(self.btn_pause)
        self._paused = False

        # Restart button
        ax_rst = ax_at(btn_top - 0.055, 0.040)
        self.btn_rst = Button(ax_rst, "Restart",
                              color="#21262d", hovercolor="#30363d")
        self.btn_rst.label.set_color(WHITE)
        self.btn_rst.label.set_fontsize(8)
        self.btn_rst.on_clicked(self._restart)
        self.widgets.append(self.btn_rst)

        self.status_txt = fig.text(
            LEFT + W / 2, 0.05, "",
            ha="center", va="bottom", fontsize=6.8, color=GREY,
        )

    def update_status(self):
        with self.data.lock:
            step = self.data.step_count
            t    = self.data.current_time
            done = self.data.done
            paus = self.data.paused
        state = "PAUSED" if paus else ("DONE" if done else "RUNNING")
        self.status_txt.set_text(
            f"t = {t:.1f}s\nsteps = {step}\n[{state}]"
        )

    def _set_policy(self, label):
        with self.data.lock:
            self.data.desired_policy = label

    def _set_scenario(self, label):
        with self.data.lock:
            self.data.desired_scenario = label

    def _set_speed(self, val):
        with self.data.lock:
            self.data.speed = float(val)

    def _toggle_pause(self, _event):
        self._paused = not self._paused
        with self.data.lock:
            self.data.paused = self._paused
        self.btn_pause.label.set_text(
            "Resume" if self._paused else "Pause"
        )

    def _restart(self, _event):
        with self.data.lock:
            self.data.restart_flag = True
        _topo_init[0]      = False
        _util_init_done[0] = False
        _lat_init_done[0]  = False


# ===========================================================================
# ANIMATION LOOP
# ===========================================================================
def make_animation(fig, axes, data: SimData, ctrl: ControlPanel,
                   interval_ms: int = 120):
    def update(frame):
        update_topology(axes["topo"], data)
        update_log_panel(axes["log"],  data)
        update_util(axes["util"],      data)
        update_latency(axes["latency"], data)
        update_pie(axes["pie"],        data)
        ctrl.update_status()
        return []

    return FuncAnimation(fig, update, interval=interval_ms,
                         blit=False, cache_frame_data=False)


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="SDN SimPy Interactive Animation"
    )
    parser.add_argument("--scenario", default="medium",
                        choices=SCENARIO_NAMES)
    parser.add_argument("--policy", default="Least Loaded",
                        choices=POLICY_NAMES)
    parser.add_argument("--duration", type=float, default=120.0)
    args = parser.parse_args()

    cfg = Config.load(os.path.join(ROOT, "configs", "default.json")).raw

    print()
    print("  +==============================================+")
    print("  |  SDN Load-Balancing -- Interactive Animation |")
    print("  +==============================================+")
    print(f"  | scenario : {args.scenario:<35}|")
    print(f"  | policy   : {args.policy:<35}|")
    print(f"  | duration : {args.duration:<35}|")
    print("  +----------------------------------------------+")
    print("  | Controls are in the LEFT PANEL:              |")
    print("  |  - Change routing policy (radio buttons)     |")
    print("  |  - Change traffic scenario                   |")
    print("  |  - Adjust simulation speed                   |")
    print("  |  - Pause / Resume / Restart                  |")
    print("  +----------------------------------------------+")
    print("  | Close the window to exit.                    |")
    print("  +==============================================+")
    print()

    data = SimData()
    data.desired_policy   = args.policy
    data.desired_scenario = args.scenario

    sim_thread = threading.Thread(
        target=run_simulation,
        args=(data, cfg, args.scenario, args.duration, args.policy),
        daemon=True,
    )
    sim_thread.start()

    fig, axes = build_figure()
    ctrl = ControlPanel(fig, data, args.policy, args.scenario)
    anim = make_animation(fig, axes, data, ctrl, interval_ms=110)

    plt.show(block=True)
    sim_thread.join(timeout=3)
    print("  Window closed -- simulation complete.")


if __name__ == "__main__":
    main()