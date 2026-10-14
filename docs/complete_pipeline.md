# Complete pipeline

### Core
1. `smoke_test.py` — verify event-driven environment.
2. `train_actor_critic.py` — train the main RL agent.
3. `run_experiments.py` — repeated core comparison.

### Advanced ML
4. `train_supervised.py` — Random Forest + LSTM.
5. `train_bayesian.py` — pgmpy congestion context.
6. `run_advanced_experiments.py` — all advanced policies in the same benchmark.
7. `hyperparameter_sweep.py` — Actor-Critic tuning.
8. `analyze_results.py` — statistics, Minitab CSVs, plots.

### Final study
Use held-out seeds/scenarios for the paper-quality test. Run the core comparison first; then advanced ablations. Do not combine training data with final test results.
