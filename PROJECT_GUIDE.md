# How This Project Works (Simple Guide)

This project is a **smart traffic router** for a simulated data center. Instead of sending internet requests blindly to servers, it uses **Reinforcement Learning (Actor-Critic / A2C)** to watch live server congestion and pick the best server in real time.

---

## The Big Idea (In Plain Words)

Imagine a supermarket with **4 checkout lanes** (`Server 1` to `Server 4`) and two kinds of customers:
- **Mice requests (85% of traffic):** Quick customers buying 1–2 items (`10–50 KB`). They should finish in a few milliseconds.
- **Elephant requests (15% of traffic):** Huge shopping carts (`5–50 MB`). Each takes a long time to finish.

If a dumb router sends a small "mouse" customer into a lane blocked by three "elephant" carts—or keeps sending traffic to a lane whose cashier suddenly slows down—the line overflows and customers leave (**dropped requests**).

Our **RL Load Balancer** watches all 4 servers every `0.5 seconds` and learns to keep traffic balanced, protect tiny Mice requests from getting stuck behind Elephants, and automatically steer away from overloaded or slowed-down servers.

---

## Step-by-Step: What Happens Inside the Simulation

```text
  Traffic Generator (Mice 85% + Elephants 15% + 3x Bursts)
          |
          v
  Routing Decision (RL Actor-Critic OR Baseline Policy)
          |
          v
  4 SimPy Servers (finite queues, 4 worker slots each, Server 2 can throttle)
          |
          v
  Network Monitor (FCT, P95/P99 latency, Drops, Jain's Fairness, Over-Util %)
          |
          v
  Reward + 20-Number State ---> Updates RL Brain  &  Live Tkinter Dashboard
```

### 1. Realistic Traffic (`src/sdn_rl/traffic.py`)
`TrafficGenerator` creates requests with two distinct sizes (`use_bimodal = true` in `configs/default.json`):
- **Mice (85%):** Random size between `10 KB` and `50 KB`.
- **Elephants (15%):** Heavy-tailed Pareto size between `5 MB` and `50 MB` (`5120–51200 KB`).
- **Scenarios you can test:**
  - `low`, `normal`, `medium`, `high`: steady Poisson traffic at different arrival speeds.
  - `mixed`: bimodal Mice + Elephant traffic with a burst window.
  - `burst`: triggers a **3x traffic spike** for `15 seconds` (from `t = 15s` to `t = 30s`).
  - `periodic` & `dynamic`: traffic waves that rise and fall mid-episode.

### 2. The 4 Servers, Finite Queues & Slowdowns (`src/sdn_rl/simulation.py`)
Each of the 4 servers (`SimServer` inside `ServerCluster`, running on **SimPy**) behaves like a real server:
- **Concurrent slots (`max_conn = 4`):** Up to 4 requests can be processed at the same time at `60 Mbps`.
- **Finite waiting queue (`max_queue_len = 16`):** If all 4 slots are busy, new requests wait in line. If the line already has 16 waiting requests—or a request waits longer than `5.0 seconds`—it is **dropped** (`packet_loss`).
- **Mid-episode thermal slowdown:** In `mixed`, `burst`, and `dynamic` scenarios, **Server 2** (`srv1`) slows down to `35%` speed at `t = 20s` (simulating overheating/throttling). Nobody tells the RL agent directly—it has to notice the slowdown from the telemetry and shift traffic elsewhere.

### 3. What the RL Agent Sees & How It Learns (`src/sdn_rl/environment.py`, `agent.py`, `reward.py`)
Every `0.5` simulation seconds (`LoadBalancingEnv.step`), the agent gets a **20-number snapshot** (`5` numbers for each of the `4` servers):
1. **Utilization (`util_i`):** How busy the server was during the last `0.5s` (`0.0` to `1.0`).
2. **Queue fill (`queue_i / max_queue`):** How full the waiting line is (`0.0` to `1.0`).
3. **Active connections (`active_conn_i / max_conn`):** How many of the 4 worker slots are occupied (`0.0` to `1.0`).
4. **Normalized latency (`norm_latency_i`):** Recent response time squashed with `tanh` into `[0, 1]`.
5. **Queue trend (`delta_queue_i`):** Whether the queue grew or shrank since the last step (`-1.0` to `+1.0`). This gives early warning *before* a server overflows.

Based on these 20 numbers, the **Actor-Critic (A2C)** model (`ActorCriticAgent`) has two neural networks:
- **The Actor (`π(a | s)`):** Outputs 4 probabilities—how likely it is to pick Server 1, 2, 3, or 4.
- **The Critic (`V(s)`):** Estimates how good or bad the current network state is overall.

After each step, `RewardCalculator` computes a score (`tanh`-normalized so values stay well-behaved):
- **Rewards:** Higher completed **throughput** (`Mbps`).
- **Penalizes:** **Dropped requests**, **mean & P95 tail latency**, **jitter**, **SLA violations**, **utilization variance**, and **queue imbalance** across servers.

### 4. The Competing Methods (`src/sdn_rl/baselines.py`, `dqn.py`)
To prove our A2C agent actually helps, we compare it against traditional routers and another RL algorithm:
- **Shortest Path:** Always picks the closest server (`Server 1`), overloading it quickly.
- **Random:** Picks a server at random.
- **Round Robin / Weighted RR:** Cycles `1 -> 2 -> 3 -> 4 -> 1...` blindly, even if Server 2 is throttled or blocked by elephants.
- **ECMP Hash (`mod 4`):** Hashes each request's `client_id:flow_id` modulo 4. Consistent, but can suffer **hash collisions** when multiple elephants land on the same server.
- **Least Connections:** Picks the server with the fewest active + queued requests.
- **Least Loaded:** Picks the server with the lowest combined utilization + queue score.
- **Power-of-Two Choices:** Samples 2 random servers and picks the less-loaded one.
- **Adaptive Threshold:** Sticks with one server until load crosses `70%`, then switches.
- **DQN (`DQNAgent`):** A value-based RL baseline (`scripts/dqn_baseline.py`) to compare against A2C.

### 5. Metrics We Track (`src/sdn_rl/monitor.py`, `metrics.py`)
Every run records:
- **Mice FCT & Elephant FCT (`ms`):** Flow Completion Time tracked separately so we can verify elephants aren't starving mice.
- **Latency (`avg`, `P95`, `P99`):** Average and worst-case tail latency in milliseconds.
- **Packet Loss (`%`) & Throughput (`Mbps`):** Sensitive to finite queue drops.
- **Jain's Fairness Index (`J`):** Measures load balance across all 4 servers from `0.25` (all traffic on 1 server) to `1.00` (perfectly balanced).
- **Over-/Under-Utilization `%`:** Percentage of simulation steps where any server exceeds `85%` load (`over_util_pct`) or sits below `20%` (`under_util_pct`).

### 6. Live Tkinter Dashboard (`src/sdn_rl/visualization.py`, `scripts/simpy_animation.py`)
Instead of slow matplotlib redraws, the live dashboard uses native **Tkinter** driven directly by `root.after(...)` ticks:
- **Left panel:** Animated 4-server topology showing **Mice** (small cyan dots) and **Elephant** (larger orange circles), live utilization bars, queue counts (`q/16`), active connections (`c/4`), a `THROTTLED` badge when Server 2 slows down, and a `3x POISSON BURST ACTIVE` banner during bursts.
- **Top-right panel:** Live **Actor probability bars `π(a | s)`** for Servers 1–4 and the **Critic state-value `V(s)`** number + sparkline graph.
- **Bottom-right panel:** Live **Jain's Fairness Index**, **Mice vs. Elephant FCT**, **P95/P99 Latency**, **Drop Rate**, and **Throughput / Over-Util %**.
- **Top controls:** Switch **Policy**, switch **Traffic Scenario**, change **Speed (`0.5x–4.0x`)**, **Pause/Resume**, or **Restart** live.

---

## Project Folder Map

- `configs/default.json` — All simulation, traffic, network, reward, and RL hyperparameters.
- `src/sdn_rl/` — Core simulation and RL Python package (`traffic.py`, `simulation.py`, `environment.py`, `agent.py`, `dqn.py`, `reward.py`, `baselines.py`, `monitor.py`, `metrics.py`, `visualization.py`).
- `visualization/` — Standalone entry point (`live_dashboard.py`) for the live Tkinter telemetry UI.
- `scripts/` — Runnable scripts for training (`train_actor_critic.py`), evaluation (`evaluate_policies.py`), DQN ablation (`dqn_baseline.py`), baseline charts (`compare_baselines.py`), and the live demo (`simpy_animation.py`).
- `tests/test_complete.py` — Automated regression tests verifying shapes, drops, bursts, thermal slowdown, ECMP, fairness math, A2C, DQN, and telemetry.
- `results/` — Saved model checkpoints (`actor_critic.pt`, `dqn.pt`) and CSV tables.

---

## Useful Commands

Run everything from the project root (`rl-load-balancer`):

```powershell
# 1. Run all automated tests
.venv\Scripts\python.exe -m pytest -q tests

# 2. Launch the live Tkinter dashboard (instant startup)
.venv\Scripts\python.exe scripts\simpy_animation.py

# 3. Train the Actor-Critic RL model (saves results/actor_critic.pt)
.venv\Scripts\python.exe scripts\train_actor_critic.py

# 4. Evaluate RL vs. Baselines across normal, mixed, burst, and dynamic scenarios
.venv\Scripts\python.exe scripts\evaluate_policies.py --model results\actor_critic.pt

# 5. Run the A2C vs. DQN ablation benchmark
.venv\Scripts\python.exe scripts\dqn_baseline.py --episodes 30
```
