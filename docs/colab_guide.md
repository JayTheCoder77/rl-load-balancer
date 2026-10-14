# Google Colab quick start

1. Upload and extract the project ZIP.
2. ` %cd /content/adaptive_sdn_load_balancing_complete` (adjust to the extraction folder).
3. `!pip install -r requirements.txt` (prefer Colab's preinstalled PyTorch if compatible).
4. `!python scripts/smoke_test.py`
5. `!python -m pytest -q`
6. `!python scripts/train_actor_critic.py`
7. `!python scripts/evaluate_policies.py --model results/actor_critic.pt`

The link-capacity mapping is stored in `configs/default.json`; the simulator reads each graph edge's capacity when constructing `SimLink`. No notebook monkeypatch is needed. Re-run the tests after editing the configuration or source.

For faster iteration, shorten `simulation.duration` and `simulation.episodes` in a copy of the configuration. Restore the intended settings before collecting final results.
