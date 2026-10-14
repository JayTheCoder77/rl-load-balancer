# Adaptive SDN Load Balancing with Actor–Critic Reinforcement Learning

A reproducible, simulation-based project for studying route selection in an SDN-inspired data-center network. It uses SimPy for discrete-event simulation, NetworkX for topology and candidate paths, and PyTorch for an actor–critic policy.

> **Scope and research integrity:** this is a software simulation, not a real OpenFlow/Mininet deployment. The optional per-link capacities in `configs/default.json` are explicit experimental assumptions for heterogeneous-route testing; they are not values claimed to come from the reference papers. The context-conditioned agent is Meta-RL-inspired and should not be described as a reproduction of a complete meta-reinforcement-learning/Bayesian-network method unless that method is separately implemented and validated.

## What is included

- Configurable topology and per-edge link capacities.
- SimPy link resources, finite queues, transmission delay and packet-drop accounting.
- State observations and reward calculation for three candidate routes.
- Shortest-path, random, round-robin and least-loaded baselines.
- Actor–critic training, checkpoints and repeatable policy evaluation.
- Unit tests for environment shape, capacities, routes and route-dependent latency.
- Research notes describing architecture, experiments and limitations.

## Project structure

```text
configs/default.json             Main experiment configuration
src/sdn_rl/                      Simulator, environment, agent and policies
scripts/train_actor_critic.py    Train an actor–critic checkpoint
scripts/evaluate_policies.py     Evaluate five policies on common seeds
scripts/run_experiments.py       Multi-scenario experiment pipeline
scripts/smoke_test.py            Quick environment check
tests/test_complete.py           Regression tests
docs/                            Architecture, experiment and paper mapping notes
results/                         Generated CSVs and model checkpoints
```

## Run locally

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/smoke_test.py
python -m pytest -q
python scripts/train_actor_critic.py
python scripts/evaluate_policies.py --model results/actor_critic.pt
```

The default evaluation uses low, medium and high traffic scenarios, with held-out seeds `[101, 202, 303, 404, 505]`. Adjust arguments to change the experiment. Results are written under `results/`.

## Use in Google Colab

1. Upload and extract this ZIP in Colab.
2. Change directory into the extracted `adaptive_sdn_load_balancing_complete` folder.
3. Install dependencies with `!pip install -r requirements.txt` (PyTorch is often preinstalled in Colab; if dependency resolution is slow, install the non-Torch packages separately and retain the Colab-provided Torch version).
4. Run `!python scripts/smoke_test.py` and `!python -m pytest -q`.
5. Train using `!python scripts/train_actor_critic.py`.
6. Evaluate using `!python scripts/evaluate_policies.py --model results/actor_critic.pt`.

No runtime monkeypatching or manual link-capacity synchronization is required: capacities are declared in the configuration and passed to the simulator at environment construction.

## Link-capacity configuration

`network.link_capacity_mbps` is the fallback capacity. `network.link_capacities_mbps` optionally overrides selected undirected edges. Edge keys are alphabetically normalized, e.g. `h1-s1` and `s1-s2`. Current example settings intentionally create three routes with different bottlenecks so that route-selection behavior can be tested. Remove the override map to return to a homogeneous-capacity topology.

## Important interpretation notes

- Initial `reset()` advances one control interval on Action 0 to produce the first observation; report this warm-start behavior when describing experiments.
- Throughput is completed payload bits divided by elapsed simulated time. Packet-loss rate uses recorded drops divided by offered flows, bounded by observed completion/drop counts.
- Mean latency includes service and queueing time for completed flows only. Dropped flows do not contribute a completion latency.
- A single simulation result is not proof of general performance. Report repeated seeds, dispersion, action frequencies, and baseline comparisons.
- Existing checkpoints generated before a code/configuration change should be treated as stale and retrained for final results.
