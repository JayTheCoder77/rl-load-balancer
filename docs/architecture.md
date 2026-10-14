# Architecture

```text
Traffic Generator
      |
      v
SimPy Event-Driven Environment
      |
      +--> Hosts / Switches / Servers / Finite Queues / Links
      |
      v
Network Monitor ----> State Builder
      |                    |
      |                    v
      |              Actor-Critic
      |                    |
      |                    v
      +<----------- SDN Controller
                           |
                           v
                    Dynamic Routing
                           |
                           v
                    Packet Execution
                           |
                           v
                     New Metrics
                           |
                           v
                         Reward
                           |
                           +----> RL update
```

## State

Path utilization (3), normalized path lengths (3), throughput, latency, packet loss, jitter, load imbalance, mean utilization, scenario context, SLA violation ratio.

## Action

Select one of up to three candidate paths. Future extensions can use a factored `(path, server)` action.

## Reward

A weighted normalized objective rewards throughput and penalizes latency, loss, jitter, imbalance and SLA violations.
