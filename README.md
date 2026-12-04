# Digital Twin for Remaining Useful Life (RUL) Prediction 🚀

An end-to-end **Edge → Digital Twin → Cloud ML → Evaluation → Decision** pipeline that estimates the health and Remaining Useful Life (RUL) of turbofan engines using NASA's **C-MAPSS** run-to-failure dataset.

The project demonstrates a complete predictive-maintenance workflow as a minimum viable product (MVP): sensor data is streamed in, pre-processed at a simulated edge layer, mirrored into a Digital Twin that maintains a sliding window of recent state, scored by an ML health model, and finally turned into a maintenance decision — with metrics and plots generated automatically.


<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Dataset-NASA%20C--MAPSS-0B6E99" alt="NASA C-MAPSS" />
  <img src="https://img.shields.io/badge/Focus-Predictive%20Maintenance-2E8B57" alt="Predictive Maintenance" />
  <img src="https://img.shields.io/badge/Pipeline-Edge%20%7C%20Twin%20%7C%20Cloud-6C5CE7" alt="Edge Digital Twin Cloud pipeline" />
</p>

## 🧭 Table of Contents

- [Key Features](#-key-features)
- [Architecture](#-architecture)
- [Dataset — NASA C-MAPSS](#-dataset--nasa-c-mapss)
- [Project Structure](#-project-structure)
- [Installation](#️-installation)
- [Usage](#-usage)
- [Configuration](#️-configuration)
- [How It Works](#-how-it-works)
- [Outputs](#-outputs)
- [Possible Extensions](#-possible-extensions)
- [License](#-license)

---

## ✨ Key Features

- **Edge processing layer** — selects the most informative sensors and normalizes raw readings before they leave the "device."
- **Digital Twin** — a software replica of each engine that keeps a sliding window of recent sensor state and stores the latest prediction.
- **Cloud ML inference** — a window-based health model that produces a continuous health score (0–1) and tracks per-inference latency.
- **Closed-loop decision logic** — compares the final health score against a configurable threshold to flag "Maintenance Required" vs. "System Healthy."
- **Evaluation suite** — prediction metrics (RMSE, MAE, MSE, R², NASA RUL score) and system metrics (temporal consistency, latency, state-sync error).
- **Automatic visualizations** — six plots covering health trend, RUL trend, latency, health distribution, degradation curve, and the maintenance-threshold decision boundary.
- **Two run modes** — `realtime` (streamed, with delay) and `batch`.

---

## 🏗️ Architecture

```
Physical System (C-MAPSS sensor rows)
        │
        ▼
   Edge Processing          edge/edge_processor.py
   (sensor selection + min–max normalization)
        │
        ▼
   Digital Twin             digital_twin/twin.py
   (sliding window of state, holds latest prediction)
        │
        ▼
   Cloud ML Inference       ml/inference.py
   (window-based health score + latency)
        │
        ▼
   Evaluation & Decision    evaluation/ + main.py
   (metrics, logging, threshold decision)
        │
        ▼
   Results & Plots          results/
```

---

## 🛰️ Dataset — NASA C-MAPSS

The project uses all four C-MAPSS subsets, representing engine fleets under different operating conditions and fault modes:

| Subset | Train trajectories | Test trajectories | Conditions | Fault Modes |
|--------|-------------------:|------------------:|------------|-------------|
| FD001  | 100                | 100               | 1 (Sea Level) | 1 (HPC Degradation) |
| FD002  | 260                | 259               | 6          | 1 (HPC Degradation) |
| FD003  | 100                | 100               | 1 (Sea Level) | 2 (HPC + Fan Degradation) |
| FD004  | 248                | 249               | 6          | 2 (HPC + Fan Degradation) |

Each row is one operational cycle with 26 columns: engine id, cycle, 3 operational settings, and 21 sensor measurements. Sensors are min–max normalized across the combined dataset during loading.

The dataset ships inside this repository as `data/cmapss.zip`. Extract it so the loader can find each subset at `data/cmapss/<SUBSET>/<split>_<SUBSET>.txt`:

```bash
unzip data/cmapss.zip -d data/
```

This produces `data/cmapss/FD001/train_FD001.txt`, `data/cmapss/FD001/test_FD001.txt`, and the equivalents for FD002–FD004 — the layout expected by `config.yaml` (`dataset_path: data/cmapss`).

---

## 📁 Project Structure

```
.
├── config.yaml                     # Runtime configuration
├── main.py                         # End-to-end pipeline entry point
├── evaluationvisualization.py      # Plot generation
│
├── data/
│   ├── cmapss.zip                  # Packaged C-MAPSS dataset
│   ├── cmapss_raw/                 # RUL ground-truth files + dataset readme
│   ├── data_loader.py              # Loads & normalizes all subsets
│   ├── window_generator.py         # Builds per-engine temporal windows
│   └── window_to_state.py          # Converts a window to feature dicts
│
├── edge/
│   └── edge_processor.py           # Sensor selection + normalization
│
├── digital_twin/
│   └── twin.py                     # DigitalTwin state-window model
│
├── ml/
│   └── inference.py                # SimpleHealthModel (health scoring)
│
├── streaming/
│   └── data_streamer.py            # Standalone Edge→Twin→ML stream demo
│
├── evaluation/
│   ├── prediction_metrics.py       # RMSE, MAE, MSE, R², NASA RUL score
│   ├── system_metrics.py           # Latency, temporal consistency, sync
│   └── logger.py                   # Pretty metric logging
│
├── results/
│   ├── health_rul_log.csv          # Per-step health / RUL / latency log
│   └── plots/                      # Generated visualizations
│
├── test_dataset_loading.py         # Smoke test: load → window → infer
└── test_inference_and_evaluation.py# Smoke test: inference + metrics
```

---

## ⚙️ Installation

Requires **Python 3.10+**.

```bash
# 1. Clone 🚀
git clone https://github.com/Sakethram14/Digital-Twin-Project-for-RUL-Prediction.git
cd Digital-Twin-Project-for-RUL-Prediction

# 2. (Recommended) create a virtual environment 🚀
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies 🚀
pip install numpy pandas scikit-learn matplotlib pyyaml

# 4. Extract the dataset 🚀
unzip data/cmapss.zip -d data/
```

> No `requirements.txt` ships with the repo yet. The command above installs everything the code imports: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, and `pyyaml`.

---

## 🚀 Usage

### ▶️ Run the full pipeline

```bash
# Real-time mode (streamed output with delay between steps) 🚀
python main.py --mode realtime --steps 50

# Batch mode (no delay) 🚀
python main.py --mode batch --steps 100
```

**Arguments**

| Flag      | Default    | Description |
|-----------|------------|-------------|
| `--mode`  | `realtime` | `realtime` streams step-by-step with a delay; `batch` runs without delay. |
| `--steps` | `50`       | Number of inference steps (test windows) to process. |

The run loads the datasets, generates temporal windows, runs Digital Twin inference, applies the maintenance decision, logs evaluation metrics (including a temporal-vs-snapshot baseline comparison), writes `results/health_rul_log.csv`, and regenerates all plots.

### 📡 Standalone streaming demo

```bash
python -m streaming.data_streamer
```

Streams the FD001 training file through the Edge → Digital Twin → ML path and prints live twin status. (Note: this demo reads the path set in `utils/config.py`.)

### 🧪 Smoke tests

```bash
python test_dataset_loading.py
python test_inference_and_evaluation.py
```

---

## 🎛️ Configuration

Runtime behavior is controlled by `config.yaml`:

```yaml
dataset_path: data/cmapss     # Root folder holding the FD00x subfolders
window_size: 20               # Length of each temporal window
health_threshold: 0.3         # Below this health score → Maintenance Required
max_rul: 150                  # Scale factor: RUL = health * max_rul
stream_delay_sec: 0.5         # Delay between steps in realtime mode
```

---

## 🔍 How It Works

1. **Load & normalize** — `load_all_cmapss` reads all four subsets, concatenates them, and applies min–max scaling to the 21 sensor columns.
2. **Windowing** — `generate_temporal_windows` slides a window of length `window_size` across each engine's sorted cycles, producing temporal samples.
3. **State conversion** — `window_to_state` turns each window into a list of per-cycle feature dictionaries for the model.
4. **Health inference** — `SimpleHealthModel.predict` computes mean sensor degradation across the window and returns an inverse-degradation health score in `[0, 1]`, while recording inference latency.
5. **RUL estimate** — RUL is derived as `health × max_rul`.
6. **Decision** — the final health score is compared to `health_threshold` to emit a maintenance decision.
7. **Evaluate & visualize** — metrics are logged (with a snapshot baseline for comparison), results are saved to CSV, and the six plots are regenerated.

> **Note on the model:** `SimpleHealthModel` is an interpretable heuristic chosen for this MVP (mean-degradation → inverse health), not a trained learner. The evaluation uses a fixed reference value for `y_true`, so the reported RMSE/MAE reflect the MVP setup rather than ground-truth RUL accuracy. The architecture is designed so this component can be swapped for a trained temporal model (e.g., LSTM/GRU/CNN) without changing the surrounding pipeline.

---

## 📊 Outputs

After a run, see:

- **`results/health_rul_log.csv`** — per-step `Step, Health, RUL, Latency`.
- **`results/plots/`**:
  - `health_trend.png` — health score over inference steps
  - `rul_trend.png` — estimated RUL over steps
  - `latency_trend.png` — per-step inference latency
  - `health_distribution.png` — histogram of health scores
  - `degradation_curve.png` — degradation (`1 − health`) over time
  - `decision_threshold.png` — health vs. the maintenance threshold

---

## 🧭 Possible Extensions

- Replace the heuristic with a trained deep temporal model for true RUL regression.
- Add real ground-truth RUL labels (from `data/cmapss_raw/RUL_FD00x.txt`) to make the metrics meaningful.
- Add a `requirements.txt` / `pyproject.toml` and CI.
- Build a live dashboard over `DigitalTwin.get_twin_status()`.
- Align `streaming/data_streamer.py` and `utils/config.py` with the unified `config.yaml` / `data/cmapss` layout.

---

## 📄 License

No license file is currently included. Add one (e.g., MIT) to clarify reuse terms. The C-MAPSS dataset is provided by the NASA Prognostics Center of Excellence.
