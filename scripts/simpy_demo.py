"""
simpy_demo.py  —  SDN Load-Balancing Live Visualisation Dashboard
==================================================================

Opens a matplotlib window with FOUR live-updating panels that animate
as the SimPy simulation runs:

  Panel 1 (top-left)  – Network topology with animated packet flows
  Panel 2 (top-right) – Real-time link utilisation bars
  Panel 3 (bot-left)  – Cumulative reward for every baseline policy
  Panel 4 (bot-right) – Rolling latency + packet-loss time-series

Usage
-----
    python scripts/simpy_demo.py               # interactive window, all scenarios
    python scripts/simpy_demo.py --scenario high
    python scripts/simpy_demo.py --duration 60
    python scripts/simpy_demo.py --no-window   # headless, saves PNG instead
"""
import argparse
import os
import sys
import time
import itertools
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

# ── matplotlib: choose interactive backend ──────────────────────────────────
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
import matplotlib.patheffects as pe
import numpy as np

# Try interactive backends in priority order
for _backend in ("TkAgg", "Qt5Agg", "QtAgg", "WxAgg", "MacOSX"):
    try:
        matplotlib.use(_backend)
        import matplotlib.pyplot as _plt_test   # noqa: F401
        break
    except Exception:
        continue

# ── project imports ──────────────────────────────────────────────────────────
from sdn_rl.config import Config
from sdn_rl.environment import LoadBalancingEnv
from sdn_rl.baselines import (
    ShortestPathPolicy, RoundRobinPolicy, WeightedRoundRobinPolicy,
    LeastLoadedPolicy, LeastConnectionsPolicy, RandomPolicy, ECMPHashPolicy,
    PowerOfTwoChoicesPolicy, AdaptiveThresholdPolicy,
)

# ── palette ──────────────────────────────────────────────────────────────────
BG       = "#0d1117"
PANEL_BG = "#161b22"
ACCENT   = "#58a6ff"
ORANGE   = "#f78166"
GREEN    = "#3fb950"
YELLOW   = "#d29922"
PURPLE   = "#bc8cff"
GREY     = "#8b949e"

POLICY_COLORS = {
    "Random":           "#8ecae6",
    "Shortest Path":    "#219ebc",
    "Round Robin":      "#457b9d",
    "Weighted RR":      "#1d3557",
    "ECMP/Hash":        "#52b788",
    "Least Loaded":     "#2dc653",
    "Pow-2 Choices":    "#74c69d",
    "Adapt. Threshold": "#d4a017",
    "Actor-Critic RL":  "#f78166",
}

PATH_COLORS = ["#58a6ff", "#3fb950", "#d29922"]
PATH_LABELS = ["Path 0: h0→s0→s1→h1", "Path 1: h0→s2→s3→h1", "Path 2: h0→s2→s1→h1"]
PATH_CAPS   = [60, 100, 40]   # Mbps per config

# ── shared data store (filled by simulation thread) ──────────────────────────
class SimData:
    def __init__(self):
        self.lock         = threading.Lock()
        self.done         = False
        self.t            = []              # simulation timestamps
        self.util         = [[], [], []]    # per-path utilisation
        self.latency      = []
        self.pkt_loss     = []
        self.cum_rewards  = {}             # {policy_name: [cumulative]}
        self.ts_list      = []            # timestamps for cum_rewards
        self.action_hist  = [0, 0, 0]     # how many times each path was chosen
        # animated packet blobs: list of (path_idx, progress 0→1, alive)
        self.packets      = []
        self.step_count   = 0
        self.MAX_PACKETS  = 40

    def record_step(self, t, utils, lat, loss, action):
        with self.lock:
            self.t.append(t)
            for i, u in enumerate(utils[:3]):
                self.util[i].append(u)
            self.latency.append(lat)
            self.pkt_loss.append(loss)
            if action < len(self.action_hist):
                self.action_hist[action] += 1
            self.packets.append([action, 0.0, True])
            if len(self.packets) > self.MAX_PACKETS:
                self.packets = self.packets[-self.MAX_PACKETS:]
            self.step_count += 1

    def record_cum_reward(self, name, t, cum):
        with self.lock:
            if name not in self.cum_rewards:
                self.cum_rewards[name] = []
            self.cum_rewards[name].append(cum)
            if name == list(self.cum_rewards.keys())[0]:
                self.ts_list.append(t)

    def advance_packets(self, speed=0.06):
        with self.lock:
            for p in self.packets:
                if p[2]:
                    p[1] += speed
                    if p[1] >= 1.0:
                        p[2] = False
            self.packets = [p for p in self.packets if p[2]]


# ── topology node positions (for panel 1) ───────────────────────────────────
NODE_POS = {
    "h0": (0.05, 0.50),
    "s0": (0.30, 0.78),
    "s1": (0.55, 0.78),
    "s2": (0.30, 0.22),
    "s3": (0.55, 0.22),
    "h1": (0.95, 0.50),
}

# Path 0: h0→s0→s1→h1   Path 1: h0→s2→s3→h1   Path 2: h0→s2→s1→h1
PATH_NODE_SEGS = [
    [("h0","s0"), ("s0","s1"), ("s1","h1")],
    [("h0","s2"), ("s2","s3"), ("s3","h1")],
    [("h0","s2"), ("s2","s1"), ("s1","h1")],
]

ALL_EDGES = set()
for segs in PATH_NODE_SEGS:
    for e in segs: ALL_EDGES.add(e)


# ════════════════════════════════════════════════════════════════════════════
# SIMULATION THREAD
# ════════════════════════════════════════════════════════════════════════════
def run_simulation(data: SimData, cfg: dict, scenario: str, duration: float):
    """
    Runs every baseline policy sequentially (for the cum-reward panel)
    then runs one final live episode with Least-Loaded while updating
    data.util, data.latency etc. for the real-time panels.
    """

    # ── Phase 1: run all baselines for cumulative-reward panel ──────────
    policies_for_reward = [
        ("Random",           RandomPolicy(42)),
        ("Shortest Path",    ShortestPathPolicy()),
        ("Round Robin",      RoundRobinPolicy()),
        ("Weighted RR",      WeightedRoundRobinPolicy()),
        ("ECMP/Hash",        ECMPHashPolicy()),
        ("Least Connections", LeastConnectionsPolicy()),
        ("Least Loaded",     LeastLoadedPolicy()),
        ("Pow-2 Choices",    PowerOfTwoChoicesPolicy(42)),
        ("Adapt. Threshold", AdaptiveThresholdPolicy(0.70)),
    ]

    cfg_short = {k: dict(v) if isinstance(v, dict) else v for k, v in cfg.items()}
    cfg_short["simulation"] = dict(cfg["simulation"])
    cfg_short["simulation"]["duration"] = duration

    for name, policy in policies_for_reward:
        env = LoadBalancingEnv(cfg_short, seed=42, scenario=scenario)
        _ = env.reset()
        cum = 0.0
        while True:
            action = policy.select(env)
            state, reward, done, info = env.step(action)
            cum += reward
            data.record_cum_reward(name, info["time"], cum)
            if done:
                break

    # ── Phase 2: live episode with Least-Loaded (fills real-time panels) ──
    live_policy = LeastLoadedPolicy()
    env = LoadBalancingEnv(cfg_short, seed=99, scenario=scenario)
    _ = env.reset()
    while True:
        action = live_policy.select(env)
        state, reward, done, info = env.step(action)
        utils = info.get("path_utilizations", [0, 0, 0])
        if not isinstance(utils, (list, tuple)):
            utils = state[:3].tolist()
        data.record_step(
            info["time"], utils,
            info["latency"], info["packet_loss"], action
        )
        time.sleep(0.02)   # throttle so animation is visible
        if done:
            break

    with data.lock:
        data.done = True


# ════════════════════════════════════════════════════════════════════════════
# PLOT SETUP
# ════════════════════════════════════════════════════════════════════════════
def build_figure():
    fig = plt.figure(figsize=(16, 9), facecolor=BG)
    fig.canvas.manager.set_window_title("SDN Load-Balancing — SimPy Live Dashboard")

    gs = gridspec.GridSpec(2, 2, figure=fig,
                           left=0.06, right=0.97,
                           top=0.92, bottom=0.07,
                           hspace=0.38, wspace=0.30)

    axes = {
        "topo":    fig.add_subplot(gs[0, 0]),
        "util":    fig.add_subplot(gs[0, 1]),
        "reward":  fig.add_subplot(gs[1, 0]),
        "latency": fig.add_subplot(gs[1, 1]),
    }

    for ax in axes.values():
        ax.set_facecolor(PANEL_BG)
        for spine in ax.spines.values():
            spine.set_color("#30363d")
        ax.tick_params(colors=GREY, labelsize=8)
        ax.xaxis.label.set_color(GREY)
        ax.yaxis.label.set_color(GREY)

    fig.text(0.5, 0.965,
             "SDN Load-Balancing — Live SimPy Simulation Dashboard",
             ha="center", va="center", fontsize=13, fontweight="bold",
             color=ACCENT)

    return fig, axes


# ────────────────────────────────────────────────────────────────────────────
# Panel 1 — Topology
# ────────────────────────────────────────────────────────────────────────────
def draw_topology_static(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Network Topology  (animated flows)", color=ACCENT,
                 fontsize=9, pad=4)

    # draw all background edges
    for (u, v) in ALL_EDGES:
        x0, y0 = NODE_POS[u]
        x1, y1 = NODE_POS[v]
        ax.plot([x0, x1], [y0, y1], color="#30363d", lw=2, zorder=1)

    # draw nodes
    for node, (x, y) in NODE_POS.items():
        color  = "#1f6feb" if node.startswith("h") else "#21262d"
        border = ACCENT    if node.startswith("h") else GREY
        size   = 280       if node.startswith("h") else 180
        ax.scatter(x, y, s=size, c=color, edgecolors=border, linewidths=1.5,
                   zorder=4)
        ax.text(x, y - 0.09, node, ha="center", va="top",
                fontsize=7.5, color="white", fontweight="bold")

    # path-colour legend
    for i, (lbl, col) in enumerate(zip(PATH_LABELS, PATH_COLORS)):
        ax.plot([], [], color=col, lw=2, label=lbl)
    ax.legend(loc="upper right", fontsize=6, framealpha=0.2,
              labelcolor="white", facecolor=PANEL_BG, edgecolor="#30363d")


packet_artists = []   # global so we can remove them


def update_topology(ax, data: SimData):
    global packet_artists
    for a in packet_artists:
        try: a.remove()
        except Exception: pass
    packet_artists = []

    data.advance_packets(speed=0.07)

    with data.lock:
        packets_snap = [list(p) for p in data.packets if p[2]]
        action_hist  = list(data.action_hist)

    # re-draw path edges with colour tinted by action frequency
    total = max(sum(action_hist), 1)
    for path_idx, segs in enumerate(PATH_NODE_SEGS):
        weight = action_hist[path_idx] / total
        alpha  = 0.25 + 0.75 * weight
        lw     = 1.5  + 3.0  * weight
        col    = PATH_COLORS[path_idx]
        for (u, v) in segs:
            x0, y0 = NODE_POS[u]
            x1, y1 = NODE_POS[v]
            a, = ax.plot([x0, x1], [y0, y1], color=col,
                         lw=lw, alpha=alpha, zorder=2)
            packet_artists.append(a)

    # animated packet blobs
    for path_idx, progress, alive in packets_snap:
        if not alive: continue
        segs   = PATH_NODE_SEGS[path_idx]
        n_segs = len(segs)
        seg_len = 1.0 / n_segs
        s_idx  = min(int(progress / seg_len), n_segs - 1)
        local  = (progress - s_idx * seg_len) / seg_len
        u, v   = segs[s_idx]
        x0, y0 = NODE_POS[u]
        x1, y1 = NODE_POS[v]
        px = x0 + local * (x1 - x0)
        py = y0 + local * (y1 - y0)
        art = ax.scatter(px, py, s=55, c=PATH_COLORS[path_idx],
                         zorder=5, edgecolors="white", linewidths=0.6)
        packet_artists.append(art)

    # action count overlay
    txt = ax.text(0.02, 0.02,
        "  ".join(f"P{i}:{action_hist[i]}" for i in range(3)),
        transform=ax.transAxes, fontsize=7.5, color=GREY,
        va="bottom", ha="left")
    packet_artists.append(txt)


# ────────────────────────────────────────────────────────────────────────────
# Panel 2 — Utilisation bars
# ────────────────────────────────────────────────────────────────────────────
util_bar_artists = []

def init_util_panel(ax):
    ax.set_title("Link Utilisation (live)", color=ACCENT, fontsize=9, pad=4)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Path 0\n60 Mbps", "Path 1\n100 Mbps", "Path 2\n40 Mbps"],
                       fontsize=7.5, color=GREY)
    ax.set_ylabel("Utilisation", fontsize=8)
    ax.axhline(0.8, color=ORANGE, ls="--", lw=0.8, alpha=0.7)
    ax.text(2.6, 0.80, "80%", color=ORANGE, fontsize=7, va="center",
            clip_on=False)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0%","20%","40%","60%","80%","100%"], fontsize=7)


def update_util_panel(ax, data: SimData):
    global util_bar_artists
    for a in util_bar_artists:
        try: a.remove()
        except Exception: pass
    util_bar_artists = []

    with data.lock:
        utils = [u[-1] if u else 0.0 for u in data.util]

    for i, u in enumerate(utils):
        color = GREEN if u < 0.6 else (YELLOW if u < 0.8 else ORANGE)
        bar = ax.bar(i, u, color=color, alpha=0.85, width=0.6,
                     edgecolor="#30363d", linewidth=0.8)
        util_bar_artists.extend(bar)
        pct = ax.text(i, u + 0.02, f"{u*100:.1f}%",
                      ha="center", va="bottom", fontsize=8,
                      color="white", fontweight="bold")
        util_bar_artists.append(pct)


# ────────────────────────────────────────────────────────────────────────────
# Panel 3 — Cumulative reward
# ────────────────────────────────────────────────────────────────────────────
reward_line_artists = []
_reward_legend_drawn = [False]

def update_reward_panel(ax, data: SimData):
    global reward_line_artists
    for a in reward_line_artists:
        try: a.remove()
        except Exception: pass
    reward_line_artists = []

    ax.set_title("Cumulative Reward — all baselines", color=ACCENT,
                 fontsize=9, pad=4)
    ax.set_xlabel("Simulation time (s)", fontsize=8)
    ax.set_ylabel("Cumulative Reward", fontsize=8)

    with data.lock:
        cum_snap = {k: list(v) for k, v in data.cum_rewards.items()}
        ts_snap  = list(data.ts_list)

    if not ts_snap:
        return

    handles = []
    for name, vals in cum_snap.items():
        ts = ts_snap[:len(vals)]
        col = POLICY_COLORS.get(name, GREY)
        lw  = 2.2 if name in ("Least Loaded", "Pow-2 Choices") else 1.2
        ln, = ax.plot(ts, vals, color=col, lw=lw, alpha=0.9, label=name)
        reward_line_artists.append(ln)
        handles.append(ln)

    if handles and not _reward_legend_drawn[0]:
        leg = ax.legend(handles=handles, fontsize=6, ncol=2,
                        framealpha=0.25, labelcolor="white",
                        facecolor=PANEL_BG, edgecolor="#30363d",
                        loc="lower right")
        _reward_legend_drawn[0] = True
        reward_line_artists.append(leg)


# ────────────────────────────────────────────────────────────────────────────
# Panel 4 — Latency + loss
# ────────────────────────────────────────────────────────────────────────────
lat_line_artists = []
_lat_ax2 = [None]

def init_latency_panel(ax):
    ax.set_title("Latency & Packet-Loss (live)", color=ACCENT, fontsize=9, pad=4)
    ax.set_xlabel("Simulation time (s)", fontsize=8)
    ax.set_ylabel("Latency (ms)", fontsize=8, color=ACCENT)
    ax.tick_params(axis="y", colors=ACCENT)

    ax2 = ax.twinx()
    ax2.set_facecolor(PANEL_BG)
    ax2.set_ylabel("Packet Loss (%)", fontsize=8, color=ORANGE)
    ax2.tick_params(axis="y", colors=ORANGE, labelsize=7)
    for spine in ax2.spines.values():
        spine.set_color("#30363d")
    _lat_ax2[0] = ax2


def update_latency_panel(ax, data: SimData):
    global lat_line_artists
    for a in lat_line_artists:
        try: a.remove()
        except Exception: pass
    lat_line_artists = []

    ax2 = _lat_ax2[0]

    with data.lock:
        ts   = list(data.t)
        lats = list(data.latency)
        loss = list(data.pkt_loss)

    if len(ts) < 2:
        return

    window = 20
    def smooth(arr):
        if len(arr) <= window:
            return arr
        return [np.mean(arr[max(0, i-window):i+1]) for i in range(len(arr))]

    sm_lat  = smooth(lats)
    sm_loss = smooth(loss)

    ln1, = ax.plot(ts, sm_lat, color=ACCENT, lw=1.8, label="Latency (ms)")
    ln2, = ax2.plot(ts, sm_loss, color=ORANGE, lw=1.5, ls="--",
                    label="Packet Loss %")
    lat_line_artists.extend([ln1, ln2])

    # Shade SLA breach zone (>50ms)
    fill = ax.fill_between(ts, sm_lat, 50,
                           where=[v > 50 for v in sm_lat],
                           color=ORANGE, alpha=0.12, interpolate=True)
    lat_line_artists.append(fill)

    if ts:
        ax.set_xlim(0, max(ts) + 1)
    ax.set_ylim(0, max(max(lats) * 1.15, 60))
    ax2.set_ylim(0, max(max(loss) * 1.5, 2))

    # SLA line
    sla = ax.axhline(50, color=ORANGE, ls=":", lw=0.8, alpha=0.5)
    lat_line_artists.append(sla)


# ════════════════════════════════════════════════════════════════════════════
# ANIMATION LOOP
# ════════════════════════════════════════════════════════════════════════════
def make_animation(fig, axes, data: SimData, interval_ms=150):
    topo_initialised = [False]

    def update(frame):
        # Panel 1 — topology
        if not topo_initialised[0]:
            draw_topology_static(axes["topo"])
            init_util_panel(axes["util"])
            init_latency_panel(axes["latency"])
            topo_initialised[0] = True
        update_topology(axes["topo"], data)

        # Panel 2 — utilisation
        update_util_panel(axes["util"], data)

        # Panel 3 — rewards
        update_reward_panel(axes["reward"], data)

        # Panel 4 — latency / loss
        update_latency_panel(axes["latency"], data)

        # Status bar
        with data.lock:
            step  = data.step_count
            done  = data.done
            t_now = data.t[-1] if data.t else 0.0
        status = (f"  t = {t_now:.1f} s   |   steps = {step}" +
                  ("   |  [DONE]" if done else "   |  [RUNNING...]"))
        fig.texts = [ft for ft in fig.texts
                     if ft.get_text().startswith("SDN")]   # keep title only
        fig.text(0.5, 0.01, status, ha="center", va="bottom",
                 fontsize=8, color=GREY)

        return []

    anim = FuncAnimation(fig, update, interval=interval_ms,
                         blit=False, cache_frame_data=False)
    return anim


# ════════════════════════════════════════════════════════════════════════════
# HEADLESS (--no-window) mode
# ════════════════════════════════════════════════════════════════════════════
def run_headless(cfg, scenario, duration):
    print("[headless] Running simulation...")
    data = SimData()
    run_simulation(data, cfg, scenario, duration)
    print(f"[headless] Done. Steps={data.step_count}")

    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), facecolor=BG)
    axes_dict = {
        "topo":    axes[0, 0],
        "util":    axes[0, 1],
        "reward":  axes[1, 0],
        "latency": axes[1, 1],
    }
    for ax in axes_dict.values():
        ax.set_facecolor(PANEL_BG)

    draw_topology_static(axes_dict["topo"])
    update_topology(axes_dict["topo"], data)
    init_util_panel(axes_dict["util"])
    update_util_panel(axes_dict["util"], data)
    update_reward_panel(axes_dict["reward"], data)
    _lat_ax2[0] = axes_dict["latency"].twinx()
    _lat_ax2[0].set_facecolor(PANEL_BG)
    init_latency_panel(axes_dict["latency"])
    update_latency_panel(axes_dict["latency"], data)

    out = os.path.join(ROOT, "results", "simpy_live_dashboard.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.suptitle("SDN Load-Balancing — SimPy Dashboard", color=ACCENT,
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"[headless] Saved -> {out}")


# ════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="SDN SimPy live visualisation dashboard"
    )
    parser.add_argument("--scenario", default="medium",
        choices=["low", "medium", "high", "burst", "periodic", "dynamic"])
    parser.add_argument("--duration", type=float, default=60.0,
        help="Simulation duration in seconds (default 60)")
    parser.add_argument("--no-window", action="store_true",
        help="Headless mode: save PNG instead of opening a window")
    args = parser.parse_args()

    cfg = Config.load(os.path.join(ROOT, "configs", "default.json")).raw

    if args.no_window:
        run_headless(cfg, args.scenario, args.duration)
        return

    # ── Interactive mode ────────────────────────────────────────────────────
    print(f"\n  Launching live dashboard  (scenario={args.scenario}, "
          f"duration={args.duration}s)")
    print("  Close the window to exit.\n")

    data = SimData()

    # Start simulation in background thread
    sim_thread = threading.Thread(
        target=run_simulation,
        args=(data, cfg, args.scenario, args.duration),
        daemon=True,
    )
    sim_thread.start()

    # Build figure and start animation
    fig, axes = build_figure()
    anim = make_animation(fig, axes, data, interval_ms=120)

    plt.show(block=True)   # keeps window open until user closes it

    sim_thread.join(timeout=5)
    print("\n  Dashboard closed. Simulation complete.")


if __name__ == "__main__":
    main()
