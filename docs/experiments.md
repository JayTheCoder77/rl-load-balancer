# Experimental protocol

## Primary comparison

Compare shortest-path, random, round-robin, least-loaded and actor–critic policies under the same scenario and held-out seeds. The evaluation script writes raw per-episode rows to `results/policy_evaluation.csv` and grouped mean/std summaries to `results/policy_evaluation_summary.csv`.

## Scenarios and seeds

The default evaluation covers low, medium and high traffic, using seeds 101, 202, 303, 404 and 505. Increase the number of seeds for final reporting. Include burst, periodic and dynamic scenarios as additional stress tests when runtime permits.

## Reported metrics

- Episode reward
- Mean completed-flow latency (ms)
- Throughput (Mbps)
- Packet loss (%)
- Jitter (ms)
- Load imbalance
- Completed and dropped flows
- Action frequencies (stored in raw CSV)

## Reproducibility and fairness

- Use the same config and seed set for all policies.
- Save the exact config alongside final CSV results.
- Retrain the agent after any change to the environment, reward, state, or topology.
- Report mean and standard deviation across seeds, not only the best run.
- Compare the learned policy against simple baselines; do not assume RL is superior.
- The default heterogeneous edge capacities are test assumptions and must be identified as such in a report.

## Known model limitations

This is an SDN-inspired abstraction. It does not implement real OpenFlow messages, Mininet, TCP congestion control, packet headers, or a production controller. Queue limits count the packet in service plus waiting packets. Latency is measured for completed flows; dropped flows do not have a completion latency. Interpret results within those limits.
