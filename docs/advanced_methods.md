# Advanced methods and what they test

## Random Forest
A supervised policy learns a routing action label from simulated state/action observations. This tests whether a tree ensemble can approximate a routing policy from tabular state features.

## LSTM
A sequence classifier receives short state histories and predicts a routing action. This tests whether temporal context improves routing decisions under periodic/dynamic traffic.

## Bayesian Network
A discrete Bayesian Network represents relationships between utilization, loss, latency and a congestion regime. It is used as a context estimator, not as a claim of reproducing the paper's complete Bayesian/meta-RL system. pgmpy supports discrete Bayesian networks, CPDs, fitting and inference.

## Meta-RL-inspired context
A context/memory abstraction summarizes recent transitions so a policy can adapt to different traffic regimes. A full meta-RL benchmark should use a dedicated meta-training/meta-testing task distribution.

## Migration
A MigrationManager records migration count and migration cost. It is an extension point for server/task migration experiments.

## Multi-controller
ControllerLoadBalancer tracks controller load and can be extended to model controller placement, handoff and failure.
