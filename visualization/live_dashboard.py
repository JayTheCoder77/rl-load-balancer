"""Launch the Phase 5 live Tkinter telemetry dashboard."""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from sdn_rl.config import Config
from sdn_rl.visualization import POLICY_NAMES, SCENARIO_NAMES, LiveTelemetryEngine, launch_live_dashboard


def main():
    parser = argparse.ArgumentParser(description="Live Tkinter SimPy + A2C Telemetry Dashboard")
    parser.add_argument("--scenario", default="mixed", choices=SCENARIO_NAMES)
    parser.add_argument("--policy", default="Actor-Critic RL", choices=POLICY_NAMES)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--model", default=os.path.join(ROOT, "results", "actor_critic.pt"))
    parser.add_argument("--headless-steps", type=int, default=0,
                        help="Run N steps without opening a window (smoke check)")
    args = parser.parse_args()

    cfg = Config.load(os.path.join(ROOT, "configs", "default.json")).raw
    if args.headless_steps > 0:
        engine = LiveTelemetryEngine(cfg, args.policy, args.scenario, args.model, duration=args.duration)
        for _ in range(args.headless_steps):
            info = engine.step_once()
        print(
            f"Headless telemetry ok: steps={engine.step_count} "
            f"V(s)={engine.last_value:.3f} J={info['jains_fairness']:.3f} "
            f"mice={info['mice_fct_ms']:.1f}ms el={info['elephant_fct_ms']:.1f}ms"
        )
        return

    launch_live_dashboard(cfg, policy=args.policy, scenario=args.scenario,
                          duration=args.duration, model_path=args.model)


if __name__ == "__main__":
    main()
