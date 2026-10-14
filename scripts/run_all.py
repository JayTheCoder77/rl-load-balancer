"""Recommended Colab entry point. Runs smoke test, RL training, supervised models, Bayesian context, experiments and analysis."""
import subprocess,sys
steps=["scripts/smoke_test.py","scripts/train_actor_critic.py","scripts/train_supervised.py","scripts/train_bayesian.py","scripts/run_experiments.py","scripts/analyze_results.py"]
for s in steps:
    print("\n==========",s,"==========")
    subprocess.run([sys.executable,s],check=True)
print("\nALL PIPELINE STAGES COMPLETED")
