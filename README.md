# CogNet Lab

Experience-Based Cognitive Modeling of Network Troubleshooting Using ACT-R and CoALA

This classroom simulator compares an ACT-R-based diagnostic model with a fixed rule-based baseline across 12 synthetic scenarios. The simulator reads four archived evaluation files from `results/main_evaluation/`. Keep that directory with the source when running the application or tests.

## Setup and launch

Use Python 3.13.15. From the checkout root in PowerShell, run the following commands. If the Python alias is unavailable, substitute the full path of your Python 3.13 executable in the first command.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev,ui]'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

For the classroom demonstration, select A04 and the Experienced profile. Run the comparison with one inspection and repeat with two. Use Cognitive Trace to examine the recorded decisions. Memory Explorer uses a separate sandbox.

## Archived evaluation

Experiment Results reads 96 profile comparisons and 48 frequency and recency cases. The simulations use synthetic histories and uncalibrated timing parameters.

Stop Streamlit with Ctrl+C. From the same checkout, inspect the run plan and reproduce the evaluation in a separate output directory.

```powershell
.\.venv\Scripts\python.exe -m cognet.experiment_cli plan
.\.venv\Scripts\python.exe -m cognet.experiment_cli run --output results/reproduction
```

At public revision [`a1c5148`](https://github.com/kdraltntas/CogNet-Lab/commit/a1c5148c1109fd7220f8ac4d9d9cd769fffd6987), all 144 runs reproduced `runs.csv`, `summary.json`, and `traces.json` byte for byte. Compare these files in `results/reproduction/` with their counterparts in `results/main_evaluation/`.

Only `source_commit` differed in `manifest.json`. The archived value identifies the original evaluation before public release. Each rerun records the current checkout's Git revision, so you can verify the results using the public code alone.
