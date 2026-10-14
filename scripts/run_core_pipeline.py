"""Run the validated core workflow: smoke test, tests, training, evaluation."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
steps = [
    [sys.executable, "scripts/smoke_test.py"],
    [sys.executable, "-m", "pytest", "-q", "tests"],
    [sys.executable, "scripts/train_actor_critic.py"],
    [sys.executable, "scripts/evaluate_policies.py", "--model", "results/actor_critic.pt"],
]
for command in steps:
    print("\n==========", " ".join(command[1:]), "==========", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
print("\nCORE PIPELINE COMPLETED", flush=True)
