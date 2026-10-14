# Start here in Google Colab

This ZIP includes the source changes so you do not need to apply notebook monkeypatches.

1. Upload this ZIP to Colab and extract it.
2. Open a code cell and run the commands below, adjusting the folder path if Colab extracted it somewhere else:

```python
%cd /content/adaptive_sdn_load_balancing_complete
!pip install -r requirements.txt
!python scripts/smoke_test.py
!python -m pytest -q tests
```

3. Train a fresh actor–critic model for this version of the simulator:

```python
!python scripts/train_actor_critic.py
```

4. Evaluate it against the four baselines:

```python
!python scripts/evaluate_policies.py --model results/actor_critic.pt
```

5. Download these outputs for your report:

- `results/actor_critic.pt` — trained checkpoint
- `results/actor_critic_training.csv` — training-step metrics
- `results/policy_evaluation.csv` — per-seed evaluation and action counts
- `results/policy_evaluation_summary.csv` — mean and standard deviation summary

To run the core workflow sequentially, use `!python scripts/run_core_pipeline.py`. This will train a new model and can take longer than the smoke test.

The configured link capacities are stored in `configs/default.json` and are loaded when the topology is created. Do not run old notebook monkeypatch cells on top of this version.
