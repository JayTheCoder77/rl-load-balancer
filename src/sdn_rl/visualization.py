"""Minimal, responsive Tkinter live telemetry dashboard bound to the SimPy loop."""
from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass
from typing import List

import numpy as np

from .agent import ActorCriticAgent
from .baselines import (
    ECMPHashPolicy,
    LeastConnectionsPolicy,
    LeastLoadedPolicy,
    RandomPolicy,
    RoundRobinPolicy,
)
from .environment import LoadBalancingEnv

BG = "#0d1117"
PANEL = "#161b22"
BORDER = "#30363d"
ACCENT = "#58a6ff"
GREEN = "#3fb950"
YELLOW = "#d29922"
ORANGE = "#f78166"
CYAN = "#56d4dd"
GREY = "#8b949e"
WHITE = "#e6edf3"

POLICY_NAMES = [
    "Actor-Critic RL",
    "Least Connections",
    "Least Loaded",
    "ECMP/Hash (mod 4)",
    "Round Robin",
    "Random",
]

SCENARIO_NAMES = ["mixed", "normal", "burst", "dynamic", "high", "low"]


@dataclass
class VisualPacket:
    server_idx: int
    flow_class: str
    progress: float = 0.0


class LiveTelemetryEngine:
    """Drives one SimPy control step at a time and exposes live RL + QoS telemetry."""

    def __init__(self, cfg: dict, policy_name: str = "Actor-Critic RL", scenario: str = "mixed",
                 model_path: str | None = None, seed: int = 42, duration: float = 60.0):
        self.cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
        self.cfg["simulation"] = dict(cfg["simulation"])
        self.cfg["simulation"]["duration"] = float(duration)
        self.seed = int(seed)
        self.policy_name = policy_name if policy_name in POLICY_NAMES else POLICY_NAMES[0]
        self.scenario = scenario if scenario in SCENARIO_NAMES else "mixed"
        self.model_path = model_path

        probe = LoadBalancingEnv(self.cfg, seed=self.seed, scenario=self.scenario)
        self.agent = ActorCriticAgent(probe.state_dim, probe.action_dim, self.cfg["rl"], self.seed)
        self.checkpoint_loaded = False
        if model_path and os.path.isfile(model_path):
            try:
                self.agent.load(model_path)
                self.checkpoint_loaded = True
            except (ValueError, RuntimeError):
                self.checkpoint_loaded = False

        self.reset(self.policy_name, self.scenario)

    def _make_heuristic(self, name: str):
        return {
            "Least Connections": LeastConnectionsPolicy(),
            "Least Loaded": LeastLoadedPolicy(),
            "ECMP/Hash (mod 4)": ECMPHashPolicy(),
            "Round Robin": RoundRobinPolicy(),
            "Random": RandomPolicy(self.seed),
        }.get(name)

    def reset(self, policy_name: str | None = None, scenario: str | None = None):
        if policy_name is not None:
            self.policy_name = policy_name
        if scenario is not None:
            self.scenario = scenario
        self.heuristic = self._make_heuristic(self.policy_name)
        self.env = LoadBalancingEnv(self.cfg, seed=self.seed, scenario=self.scenario)
        self.state = self.env.reset()
        self.done = False
        self.step_count = 0
        self.action_counts = [0, 0, 0, 0]
        self.v_history: deque[float] = deque(maxlen=60)
        self.packets: List[VisualPacket] = []
        self.last_probs = np.full(self.env.action_dim, 0.25, dtype=float)
        self.last_value = 0.0
        self.last_action = 0
        self.last_info = {
            **self.env._state_dict(),
            "time": self.env.current_time,
            "degraded_servers": [False] * self.env.n_servers,
            "burst_active": False,
        }

    def step_once(self) -> dict:
        if self.done:
            self.reset()

        valid = self.env.valid_actions()
        rl_action, probs, v_s = self.agent.inspect(self.state, valid, evaluate=True)
        flow_router = None

        if self.policy_name == "Actor-Critic RL":
            action = rl_action
        else:
            action = self.heuristic.select(self.env)
            if isinstance(self.heuristic, ECMPHashPolicy):
                flow_router = self.heuristic.select_flow
            probs = np.zeros(self.env.action_dim, dtype=float)
            probs[int(action)] = 1.0

        self.state, _, self.done, info = self.env.step(action, flow_router=flow_router)
        self.step_count += 1
        self.last_action = int(action)
        self.action_counts[int(action)] += 1
        self.last_probs = probs
        self.last_value = float(v_s)
        self.v_history.append(float(v_s))
        self.last_info = info

        # Spawn at most 4 visual packets per step for O(1) lightweight rendering
        for flow, srv_idx in self.env._step_flows[:4]:
            if len(self.packets) < 28:
                self.packets.append(VisualPacket(int(srv_idx), flow.flow_class, 0.05))
        return info

    def advance_packets(self, dt_progress: float = 0.14):
        for p in self.packets:
            p.progress += dt_progress
        self.packets = [p for p in self.packets if p.progress < 1.0]


class LiveTelemetryApp:
    """Minimal, zero-lag native Tkinter dashboard for Phase 5 live telemetry."""

    def __init__(self, engine: LiveTelemetryEngine, root=None):
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.ttk = ttk
        self.engine = engine
        self.root = root or tk.Tk()
        self.root.title("SDN Load Balancer — Live SimPy + A2C Telemetry")
        self.root.configure(bg=BG)
        self.root.geometry("1120x680")
        self.root.minsize(960, 600)

        self.paused = False
        self.speed = 1.0
        self._after_id = None

        self._build_ui()
        self._render()
        self._schedule_tick()

    def _build_ui(self):
        tk, ttk = self.tk, self.ttk

        # Top control bar
        top = tk.Frame(self.root, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        top.pack(fill=tk.X, padx=10, pady=(10, 6))

        tk.Label(top, text="SDN RL Live Telemetry", bg=PANEL, fg=ACCENT,
                 font=("Segoe UI", 12, "bold")).pack(side=tk.LEFT, padx=12, pady=8)

        tk.Label(top, text="Policy:", bg=PANEL, fg=GREY, font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(10, 4))
        self.var_policy = tk.StringVar(value=self.engine.policy_name)
        cb_pol = ttk.Combobox(top, textvariable=self.var_policy, values=POLICY_NAMES, state="readonly", width=18)
        cb_pol.pack(side=tk.LEFT, padx=4)
        cb_pol.bind("<<ComboboxSelected>>", lambda _e: self._on_reset())

        tk.Label(top, text="Scenario:", bg=PANEL, fg=GREY, font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(10, 4))
        self.var_scen = tk.StringVar(value=self.engine.scenario)
        cb_sc = ttk.Combobox(top, textvariable=self.var_scen, values=SCENARIO_NAMES, state="readonly", width=10)
        cb_sc.pack(side=tk.LEFT, padx=4)
        cb_sc.bind("<<ComboboxSelected>>", lambda _e: self._on_reset())

        tk.Label(top, text="Speed:", bg=PANEL, fg=GREY, font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(12, 4))
        self.var_speed = tk.DoubleVar(value=1.0)
        tk.Scale(top, from_=0.5, to=4.0, resolution=0.5, orient=tk.HORIZONTAL,
                 variable=self.var_speed, length=100, bg=PANEL, fg=WHITE,
                 highlightthickness=0, troughcolor=BORDER, showvalue=False,
                 command=self._on_speed).pack(side=tk.LEFT)
        self.lbl_speed = tk.Label(top, text="1.0x", bg=PANEL, fg=WHITE, font=("Segoe UI", 9), width=4)
        self.lbl_speed.pack(side=tk.LEFT, padx=(2, 8))

        self.btn_pause = tk.Button(top, text="Pause", command=self._toggle_pause,
                                   bg="#21262d", fg=WHITE, relief=tk.FLAT, padx=10, pady=3)
        self.btn_pause.pack(side=tk.LEFT, padx=4)
        tk.Button(top, text="Restart", command=self._on_reset,
                  bg="#21262d", fg=WHITE, relief=tk.FLAT, padx=10, pady=3).pack(side=tk.LEFT, padx=4)

        self.lbl_status = tk.Label(top, text="t = 0.0s", bg=PANEL, fg=GREEN,
                                   font=("Consolas", 10, "bold"))
        self.lbl_status.pack(side=tk.RIGHT, padx=12)

        # Main split: Left = SimPy Topology Canvas, Right = RL Policy + QoS Readout
        main = tk.Frame(self.root, bg=BG)
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        self.topo_canvas = tk.Canvas(main, bg=PANEL, highlightbackground=BORDER,
                                     highlightthickness=1, width=610, height=560)
        self.topo_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        right = tk.Frame(main, bg=BG, width=440)
        right.pack(side=tk.RIGHT, fill=tk.BOTH)
        right.pack_propagate(False)

        # Panel A: Actor pi(a|s) + Critic V(s)
        rl_frame = tk.Frame(right, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        rl_frame.pack(fill=tk.X, pady=(0, 8))

        tk.Label(rl_frame, text="Actor Policy  π(a | s)  &  Critic  V(s)", bg=PANEL, fg=ACCENT,
                 font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, padx=10, pady=(8, 4))

        self.prob_canvas = tk.Canvas(rl_frame, bg=PANEL, height=130, highlightthickness=0)
        self.prob_canvas.pack(fill=tk.X, padx=10)

        self.lbl_critic = tk.Label(rl_frame, text="Critic V(s): +0.000", bg=PANEL, fg=WHITE,
                                   font=("Consolas", 11, "bold"))
        self.lbl_critic.pack(anchor=tk.W, padx=10, pady=(2, 2))

        self.spark_canvas = tk.Canvas(rl_frame, bg="#0f141b", height=72,
                                      highlightbackground=BORDER, highlightthickness=1)
        self.spark_canvas.pack(fill=tk.X, padx=10, pady=(0, 10))

        # Panel B: Jain's Fairness + Mice vs Elephant FCT + Drops
        qos_frame = tk.Frame(right, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        qos_frame.pack(fill=tk.BOTH, expand=True)

        tk.Label(qos_frame, text="QoS, Fairness & Bimodal FCT", bg=PANEL, fg=ACCENT,
                 font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, padx=10, pady=(8, 4))

        self.fair_canvas = tk.Canvas(qos_frame, bg=PANEL, height=48, highlightthickness=0)
        self.fair_canvas.pack(fill=tk.X, padx=10, pady=(0, 4))

        self.metric_vars = {}
        rows = [
            ("mice_fct", "Mice FCT (avg / P95)", CYAN),
            ("el_fct", "Elephant FCT (avg / P95)", ORANGE),
            ("tail_lat", "Overall P95 / P99 Latency", WHITE),
            ("drops", "Drop Rate & Count", ORANGE),
            ("tput", "Throughput & Over-Util >85%", GREEN),
            ("regime", "Hotspot / Burst State", YELLOW),
        ]
        for key, title, col in rows:
            row = tk.Frame(qos_frame, bg=PANEL)
            row.pack(fill=tk.X, padx=10, pady=4)
            tk.Label(row, text=title, bg=PANEL, fg=GREY, font=("Segoe UI", 9)).pack(side=tk.LEFT)
            var = tk.StringVar(value="--")
            self.metric_vars[key] = var
            tk.Label(row, textvariable=var, bg=PANEL, fg=col,
                     font=("Consolas", 10, "bold")).pack(side=tk.RIGHT)

        ckpt_msg = "Checkpoint loaded" if self.engine.checkpoint_loaded else "Fresh A2C weights (run train_actor_critic.py to load trained model)"
        tk.Label(qos_frame, text=ckpt_msg, bg=PANEL, fg=GREY,
                 font=("Segoe UI", 8)).pack(side=tk.BOTTOM, anchor=tk.W, padx=10, pady=8)

        self._init_static_canvas_items()

    def _init_static_canvas_items(self):
        c = self.topo_canvas
        c.delete("all")
        self._srv_bars = []
        self._srv_q_texts = []
        self._srv_badges = []
        self._edge_lines = []

        self._src_xy = (80, 270)
        self._ctrl_xy = (220, 270)
        self._srv_xys = [(430, 85), (430, 205), (430, 325), (430, 445)]

        c.create_text(305, 22, text="Live SimPy 4-Server SDN Topology  (Cyan = Mice, Orange = Elephant)",
                      fill=ACCENT, font=("Segoe UI", 10, "bold"))

        c.create_line(self._src_xy[0], self._src_xy[1], self._ctrl_xy[0], self._ctrl_xy[1],
                      fill=ACCENT, width=3)
        for idx, (sx, sy) in enumerate(self._srv_xys):
            ln = c.create_line(self._ctrl_xy[0], self._ctrl_xy[1], sx - 45, sy,
                               fill=BORDER, width=2.5)
            self._edge_lines.append(ln)

            # Server box + utilization bar
            c.create_rectangle(sx - 45, sy - 34, sx + 150, sy + 34, fill="#1c2128", outline=BORDER, width=1.5)
            c.create_text(sx - 35, sy - 20, text=f"Server {idx + 1}", anchor="w",
                          fill=WHITE, font=("Segoe UI", 9, "bold"))
            badge = c.create_text(sx + 142, sy - 20, text="", anchor="e",
                                  fill=ORANGE, font=("Consolas", 8, "bold"))
            self._srv_badges.append(badge)

            # Utilization bar background
            c.create_rectangle(sx - 35, sy - 4, sx + 140, sy + 10, fill="#0d1117", outline=BORDER)
            bar = c.create_rectangle(sx - 35, sy - 4, sx - 35, sy + 10, fill=GREEN, outline="")
            self._srv_bars.append((bar, sx - 35, sy - 4, sx + 140, sy + 10))

            q_txt = c.create_text(sx - 35, sy + 22, text="util=0%  q=0/16  conn=0/4",
                                  anchor="w", fill=GREY, font=("Consolas", 8))
            self._srv_q_texts.append(q_txt)

        # Source & controller nodes
        x0, y0 = self._src_xy
        c.create_oval(x0 - 26, y0 - 26, x0 + 26, y0 + 26, fill="#1f6feb", outline=ACCENT, width=2)
        c.create_text(x0, y0, text="h0\nSrc", fill=WHITE, font=("Segoe UI", 8, "bold"))

        xc, yc = self._ctrl_xy
        c.create_rectangle(xc - 34, yc - 26, xc + 34, yc + 26, fill="#21262d", outline=ACCENT, width=2)
        c.create_text(xc, yc, text="SDN\nCtrl", fill=WHITE, font=("Segoe UI", 8, "bold"))

        self._burst_banner = c.create_text(305, 535, text="", fill=ORANGE, font=("Consolas", 10, "bold"))
        self._pkt_items = []

        # Actor pi(a|s) bars
        self._prob_bars = []
        self._prob_lbls = []
        pc = self.prob_canvas
        pc.delete("all")
        for i in range(4):
            y = 14 + i * 29
            pc.create_text(6, y + 8, text=f"Server {i + 1}", anchor="w", fill=WHITE, font=("Segoe UI", 9))
            pc.create_rectangle(75, y, 330, y + 17, fill="#0d1117", outline=BORDER)
            b = pc.create_rectangle(75, y, 75, y + 17, fill=ACCENT, outline="")
            lbl = pc.create_text(338, y + 8, text="0.0%", anchor="w", fill=WHITE, font=("Consolas", 9))
            self._prob_bars.append((b, y))
            self._prob_lbls.append(lbl)

        # Jain's fairness bar
        fc = self.fair_canvas
        fc.delete("all")
        self._fair_lbl = fc.create_text(6, 12, text="Jain's Fairness Index J = 1.000", anchor="w",
                                        fill=GREEN, font=("Consolas", 10, "bold"))
        fc.create_rectangle(6, 26, 406, 40, fill="#0d1117", outline=BORDER)
        self._fair_bar = fc.create_rectangle(6, 26, 406, 40, fill=GREEN, outline="")

    def _on_speed(self, val):
        self.speed = float(val)
        self.lbl_speed.configure(text=f"{self.speed:.1f}x")

    def _toggle_pause(self):
        self.paused = not self.paused
        self.btn_pause.configure(text="Resume" if self.paused else "Pause")

    def _on_reset(self):
        self.engine.reset(self.var_policy.get(), self.var_scen.get())
        self._render()

    def _render(self):
        info = self.engine.last_info
        t = info.get("time", 0.0)
        dur = self.engine.cfg["simulation"]["duration"]
        state_lbl = "PAUSED" if self.paused else "LIVE"
        self.lbl_status.configure(text=f"t = {t:5.1f}s / {dur:.0f}s  [{state_lbl}]")

        # Update topology bars & packets
        c = self.topo_canvas
        utils = info.get("server_utils", [0.0] * 4)
        queues = info.get("server_queues", [0] * 4)
        conns = info.get("server_conns", [0] * 4)
        degraded = info.get("degraded_servers", [False] * 4)
        max_q = int(self.engine.cfg["network"].get("max_queue_len", 16))
        max_c = int(self.engine.cfg["network"].get("max_conn", 4))

        for i in range(4):
            u = float(utils[i])
            bar, x0, y0, x1, y1 = self._srv_bars[i]
            col = GREEN if u < 0.60 else (YELLOW if u <= 0.85 else ORANGE)
            c.coords(bar, x0, y0, x0 + (x1 - x0) * min(max(u, 0.0), 1.0), y1)
            c.itemconfig(bar, fill=col)
            c.itemconfig(self._srv_q_texts[i], text=f"util={u*100:4.0f}%  q={queues[i]:2d}/{max_q}  c={conns[i]}/{max_c}")
            c.itemconfig(self._srv_badges[i], text="THROTTLED" if degraded[i] else "")
            c.itemconfig(
                self._edge_lines[i],
                fill=ACCENT if i == self.engine.last_action else BORDER,
                width=4.0 if i == self.engine.last_action else 2.0,
            )

        burst_txt = "!! 3x POISSON BURST ACTIVE !!" if info.get("burst_active") else ""
        c.itemconfig(self._burst_banner, text=burst_txt)

        # Redraw bounded active packets
        for item in self._pkt_items:
            c.delete(item)
        self._pkt_items.clear()
        xc, yc = self._ctrl_xy
        for pkt in self.engine.packets:
            sx, sy = self._srv_xys[pkt.server_idx % 4]
            px = xc + pkt.progress * ((sx - 45) - xc)
            py = yc + pkt.progress * (sy - yc)
            r = 7 if pkt.flow_class == "elephant" else 4
            pcol = ORANGE if pkt.flow_class == "elephant" else CYAN
            self._pkt_items.append(c.create_oval(px - r, py - r, px + r, py + r, fill=pcol, outline=WHITE))

        # Actor pi(a|s) bars
        probs = self.engine.last_probs
        for i in range(4):
            p = float(probs[i])
            b, y = self._prob_bars[i]
            bcol = ACCENT if i == self.engine.last_action else "#388bfd"
            self.prob_canvas.coords(b, 75, y, 75 + 255 * min(max(p, 0.0), 1.0), y + 17)
            self.prob_canvas.itemconfig(b, fill=bcol)
            self.prob_canvas.itemconfig(self._prob_lbls[i], text=f"{p * 100:5.1f}%")

        # Critic V(s) & sparkline
        v = self.engine.last_value
        self.lbl_critic.configure(text=f"Critic V(s): {v:+.3f}   (selected: Server {self.engine.last_action + 1})")
        sc = self.spark_canvas
        sc.delete("line")
        vh = list(self.engine.v_history)
        if len(vh) >= 2:
            w = max(sc.winfo_width(), 380)
            h = 70
            lo, hi = min(vh), max(vh)
            span = max(hi - lo, 0.2)
            pts = []
            for idx, val in enumerate(vh):
                px = 6 + (w - 12) * idx / max(len(vh) - 1, 1)
                py = h - 8 - (h - 16) * ((val - lo) / span)
                pts.extend((px, py))
            sc.create_line(*pts, fill=ACCENT, width=2, tags="line")

        # Jain's Fairness Index
        j = float(info.get("jains_fairness", 1.0))
        jcol = GREEN if j >= 0.85 else (YELLOW if j >= 0.65 else ORANGE)
        self.fair_canvas.itemconfig(self._fair_lbl, text=f"Jain's Fairness Index J = {j:.3f}", fill=jcol)
        self.fair_canvas.coords(self._fair_bar, 6, 26, 6 + 400 * min(max(j, 0.0), 1.0), 40)
        self.fair_canvas.itemconfig(self._fair_bar, fill=jcol)

        # Mice vs Elephant FCT & QoS
        self.metric_vars["mice_fct"].set(f"{info.get('mice_fct_ms', 0.0):.1f} / {info.get('mice_p95_ms', 0.0):.1f} ms")
        self.metric_vars["el_fct"].set(f"{info.get('elephant_fct_ms', 0.0):.1f} / {info.get('elephant_p95_ms', 0.0):.1f} ms")
        self.metric_vars["tail_lat"].set(f"{info.get('p95_latency', 0.0):.1f} / {info.get('p99_latency', 0.0):.1f} ms")
        self.metric_vars["drops"].set(
            f"{info.get('packet_loss', 0.0):.2f}%  ({info.get('dropped', 0)}/{info.get('offered', 0)})"
        )
        self.metric_vars["tput"].set(
            f"{info.get('throughput_mbps', 0.0):.1f} Mbps  |  {info.get('over_util_pct', 0.0):.1f}%"
        )
        deg_list = [f"S{i + 1}" for i, d in enumerate(degraded) if d]
        status_parts = []
        if info.get("burst_active"):
            status_parts.append("3x Burst")
        if deg_list:
            status_parts.append(f"Thermal({','.join(deg_list)})")
        self.metric_vars["regime"].set(" + ".join(status_parts) if status_parts else "Nominal")

    def _schedule_tick(self):
        delay_ms = int(max(40, 140 / max(self.speed, 0.5)))
        self._after_id = self.root.after(delay_ms, self._tick)

    def _tick(self):
        if not self.paused:
            self.engine.advance_packets(0.22)
            self.engine.step_once()
            self._render()
        self._schedule_tick()

    def run(self):
        self.root.mainloop()


def launch_live_dashboard(cfg: dict, policy: str = "Actor-Critic RL", scenario: str = "mixed",
                          duration: float = 60.0, model_path: str | None = None):
    engine = LiveTelemetryEngine(cfg, policy_name=policy, scenario=scenario,
                                 model_path=model_path, duration=duration)
    app = LiveTelemetryApp(engine)
    app.run()
