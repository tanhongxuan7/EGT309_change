# EGT309 Project – Predictive Maintenance (`maintenance_required`)

> **Status:** Task 1 (EDA), Task 2 (model training, evaluation and comparison) and the containerised
> pipeline are complete. Three models (Logistic Regression, Random Forest, Histogram Gradient Boosting)
> are tuned on `average_precision` (PR-AUC) and evaluated at a decision threshold of 0.35 (see sections
> 9–10).

## 1. Group information

| | |
|---|---|
| **Group Change** |
| **Tham Hon Shane** |
| **Khoo Jayho** |
| **https://github.com/tanhongxuan7/EGT309_change** |

### Who wrote which file

Each member must write at least one `.py` file for the code-quality assessment.

| File | Author | Description |
|------|--------|-------------|
| `eda.ipynb` | Shane (Week 6) | Task 1 exploratory data analysis |
| `src/ingest.py` | Jayho (Week 7) | CSV ingestion and validation |
| `src/features.py` | Jayho (Week 7) | Data cleaning and feature engineering |
| `src/prepare_data.py` | Jayho (Week 7) | Training/test split and CSV export |
| `src/config.yaml` | Jayho (Week 7) | Data split, feature thresholds, hyperparameters, search spaces, paths and evaluation settings |
| `src/config.py` | Jayho (Week 7) | Loads and validates the YAML config; shared command-line options |
| `src/model_factory.py` | Shane (Week 7) | Builds model pipelines and grid/random searches from the config |
| `src/artifacts.py` | Shane (Week 7) | Loads the prepared splits; saves and loads trained models |
| `src/train.py` | Shane (Week 6) | Tunes, trains and saves each configured model |
| `src/evaluate.py` | Shane (Week 6) | Test-set metrics, confusion matrices and permutation feature importance |
| `src/plots.py` | Shane (Week 7) | Model-comparison charts |
| `src/tables.py` | Shane (Week 7) | Formats result tables for terminal output |
| `run.sh` | Shane (Week 7) | Runs the full pipeline end to end |
| `agent/*.py` | Written with AI assistance (Claude Code) – declare in the GenAI Use Declaration | Optional pipeline assistant: runs the pipeline and shows the results; not part of `src/` |

## 2. Problem statement (summary)

Sensor readings from 50 machines are used to predict whether a machine is due for maintenance
(`maintenance_required`: 0 = No, 1 = Yes), so that the maintenance team can be alerted before an
unscheduled breakdown. At least three models must be built, evaluated and compared, and the features that
contribute most to the target must be identified.

## 3. Project structure

```
.
├── data/
│   └── proj_machine_readings.csv   # raw dataset (100,000 rows, 13 columns)
├── eda.ipynb                       # Task 1 – exploratory data analysis
├── README.md
├── requirements.txt                # Python dependencies of the pipeline and notebook
├── requirements-agent.txt          # requirements.txt + the Anthropic and Ollama SDKs for the chat mode
├── agent/                          # Optional pipeline assistant (section 6): runs src/ and shows results
│   ├── pipeline_tools.py           # Runs each pipeline step as a subprocess
│   ├── report.py                   # Formats metrics, tuned params and top features as tables
│   ├── llm_tools.py                # Tools and instructions shared by both chat backends
│   ├── code_tools.py               # Read-only access to the project's source files for the chat
│   ├── claude_agent.py             # Chat backend: Claude API (paid)
│   ├── ollama_agent.py             # Chat backend: local model through Ollama (free)
│   └── __main__.py                 # python -m agent [chat] | run | results | ask
├── Dockerfile, docker-compose.yml  # Containers for the pipeline, the assistant and Jupyter
├── .env.example                    # Template for the assistant's settings (copy to .env)
├── src/
│   ├── ingest.py                   # Load and validate the raw CSV
│   ├── features.py                 # Cleaning and feature engineering
│   ├── prepare_data.py             # Stratified train/test split -> data/prepared/<feature_set>/
│   ├── config.yaml                 # Preparation, model, tuning, path and evaluation settings
│   ├── config.py                   # Config loading/validation and shared CLI options
│   ├── model_factory.py            # Builds pipelines and hyperparameter searches
│   ├── artifacts.py                # Prepared-data loading, model save/load
│   ├── train.py                    # Tune, train and save models
│   ├── evaluate.py                 # Test-set metrics and feature importance
│   ├── plots.py                    # Comparison charts
│   └── tables.py                   # Terminal tables (training score matrix)
├── saved_model/<feature_set>/      # Trained models (.joblib), training_summary.json, config_used.yaml
├── reports/<feature_set>/          # metrics.csv/json, feature_importance.csv, plots, model_plots/
├── scripts/                        # Standalone helper scripts (not part of the pipeline)
│   ├── visualize_models.py         # Per-model plots: LR coefficients, RF tree + Gini importance, HGB learning curve
│   └── draw_architecture.py        # Renders docs/architecture.png
├── docs/
│   ├── architecture.mmd            # Mermaid source for the architecture diagram
│   └── architecture.png            # Rendered architecture diagram
└── run.sh                          # Runs the pipeline end to end
```

## 4. How to run the EDA notebook

Requires **Python 3.11 or newer** (tested with Python 3.12).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Open the notebook (run from the project root so the relative path data/... resolves)
jupyter notebook eda.ipynb
```

The notebook reads `data/proj_machine_readings.csv` and runs top to bottom in under a minute.

## 5. How to run the pipeline

After installing the dependencies from section 4, run from the repository root in the VS Code terminal.

```powershell
python -m src.prepare_data
```

This reads `data/proj_machine_readings.csv` and writes `train.csv` and `test.csv` under
`data/prepared/sensor/`. The default split is stratified 80/20 with seed 42. Each output includes
`maintenance_required` as its final column. These settings come from the `seed`, `data` and
`preparation` sections of [src/config.yaml](src/config.yaml) and can be overridden with `--set`:

```powershell
python -m src.prepare_data --set preparation.test_size=0.25 --set seed=7
python -m src.prepare_data --set preparation.temperature_threshold=85   # creates temp_above_85
```

If you change a feature threshold, retrain the models. `src.evaluate` stops with an error if a model
was trained on different feature columns from the test data.

`--feature-set all` writes to `data/prepared/all/` and includes derived columns that leak the target.
Use it only for comparison.

### Train and evaluate the models

```powershell
python -m src.train       # tune + train every enabled model, save to saved_model/sensor/
python -m src.evaluate    # score them on the test set, write reports/sensor/
```

Or run all three steps at once (Git Bash / Linux / Docker): `./run.sh` (or `./run.sh all`).

All settings live in [src/config.yaml](src/config.yaml), which all three steps read: the data
split and feature thresholds (`preparation`), fixed hyperparameters (`params`), tuning search spaces
(`search_space`), tuning method/CV folds/scoring, the decision threshold and the paths.
Any value can also be changed for one run without editing the file:

```powershell
python -m src.train --models random_forest                       # train only some models
python -m src.train --set models.random_forest.params.n_estimators=500
python -m src.train --set tuning.method=grid --set tuning.cv_folds=3
python -m src.train --set tuning.enabled=false                   # fixed params only (fast)
python -m src.evaluate --set evaluation.threshold=0.3            # trade precision for recall
python -m src.train --config my_experiment.yaml                  # use another config file
```

To add a model, add an entry under `models:` with the import path of any scikit-learn classifier
(e.g. `estimator: sklearn.tree.DecisionTreeClassifier`); no code changes are needed. Both scripts
validate the config before running and stop with a short error message on unknown keys, invalid
values or missing input files. Run `python -m src.train --help` for every option.

Note: the prepared CSVs already contain imputed temperatures (median from the whole training split),
so the cross-validation folds share that median. The effect is negligible here (MCAR, 14% missing).

## 6. Docker

One image ([Dockerfile](Dockerfile)) is used to run the pipeline, to run the pipeline assistant and as the
development environment. Requires Docker Desktop (or Docker Engine with the Compose plugin). Run all commands from
the repository root.

**Quick start** – run everything and see the model results in one command (no API key needed):

```powershell
docker compose run --rm --build agent run
```

### Run the pipeline (one container per stage, in order)

[docker-compose.yml](docker-compose.yml) runs each stage in its own container. Each stage starts only after the
previous one finishes successfully:

| Order | Service | Runs | Output (written to the host) |
|-------|---------|------|------------------------------|
| 1 | `prepare` | `python -m src.prepare_data` – ingest, clean, engineer features, split | `data/prepared/<feature_set>/` |
| 2 | `train` | `python -m src.train` – tune, train and save every enabled model | `saved_model/<feature_set>/` |
| 3 | `evaluate` | `python -m src.evaluate` – test-set metrics and plots | `reports/<feature_set>/` |

```powershell
docker compose up --build                                   # full pipeline, "sensor" feature set
$env:FEATURE_SET = "all"; docker compose up                 # "all" feature set (PowerShell)
docker compose run --rm --no-deps train --set tuning.enabled=false       # re-run one stage only
docker compose run --rm --no-deps evaluate --set evaluation.threshold=0.3
```

`--no-deps` re-runs just that stage using the outputs already on disk. Without it, Compose first re-runs the
earlier stages too.

`src/config.yaml` is mounted into the containers, so config changes take effect without rebuilding. Code changes
in `src/` need `--build`.

### Run the pipeline as a single container

The image's default command is `run.sh`, which runs the same three steps in order:

```powershell
docker build -t egt309 .
docker run --rm -v "${PWD}/saved_model:/app/saved_model" -v "${PWD}/reports:/app/reports" egt309
docker run --rm egt309 sensor --set tuning.enabled=false    # arguments are passed to run.sh
```

### Pipeline assistant (run everything and display the results)

The `agent` service runs the same three steps in one container and then prints the results as tables: test-set
metrics, confusion counts, tuned hyperparameters with CV scores, the top 3 features per model and the plot files.
It only calls `python -m src.<step>`, so it always matches the real pipeline. Outputs are written to the same
host folders as above.

```powershell
docker compose run --rm agent run                                    # full pipeline + results
docker compose run --rm agent run --set tuning.enabled=false         # quick run without tuning
docker compose run --rm agent run --feature-set all                  # leaky "all" feature set (comparison)
docker compose run --rm agent results                                # show the last results, run nothing
```

**Chat mode (optional).** Chat with an LLM about the project. It can run the pipeline ("run the pipeline
without tuning", "re-evaluate with threshold 0.3"), explain the results ("which features matter most?") and
answer questions about the code ("how does train.py tune the models?", "where is the threshold applied?"). It
reads the source files but cannot change them, and it cannot read `.env`, the data or the saved models. The exact
result tables are always printed, so the numbers come from the saved reports, not from the model.

| Backend | Cost | Setup |
|---------|------|-------|
| `ollama` (default) | Free, runs on your PC | Install [Ollama](https://ollama.com), run `ollama pull qwen3:8b` and keep the Ollama app running. Needs about 10 GB of GPU memory (5.2 GB model + a 32K-token context); with less it runs partly on the CPU, slower. |
| `claude` (backup) | Paid per use (cents per chat) | An [Anthropic API key](https://platform.claude.com) in `ANTHROPIC_API_KEY`. More reliable at choosing tools and explaining code. |

Copy `.env.example` to `.env` (git and Docker ignore `.env`) and put the API key there if you want the backup. The
chat starts with the local model. If that fails (Ollama not running, model not downloaded, out of memory) and a key
is set, the same question is sent to Claude, which continues the conversation. In the chat, type `/claude` to
switch to Claude by hand (e.g. when the local answer is not good enough) and `/local` to switch back.
`AGENT_BACKEND=claude` makes Claude the default; `AGENT_FALLBACK=none` turns the backup off.

```powershell
docker compose run --rm agent                                        # interactive chat; type 'exit' to quit
docker compose run --rm agent chat --backend claude                  # use Claude for this session
docker compose run --rm agent ask "Which model has the best recall?" # one question
```

The container reaches Ollama on the host at `http://host.docker.internal:11434`. If it cannot connect, set the
Windows environment variable `OLLAMA_HOST=0.0.0.0` and restart the Ollama app so it accepts connections from
Docker. Models: `OLLAMA_MODEL` (default `qwen3:8b`; it must support tool calling) and `CLAUDE_MODEL` (default
`claude-opus-5-5`; `claude-haiku-5-5` costs less).

Without Docker: `pip install -r requirements-agent.txt`, then `python -m agent` (chat), `python -m agent run` and
so on. Local runs read `.env` too.

### Development environment (Jupyter)

```powershell
docker compose --profile dev up notebook
```

Open the `http://127.0.0.1:8888/...?token=...` URL from the logs. The project folder is mounted at `/app`, so edits to
`eda.ipynb` and `src/` are saved on the host.

## 7. Summary of key EDA findings

Full details, statistics and charts are in [eda.ipynb](eda.ipynb).

### Data quality

| Issue | Evidence | Handling |
|-------|----------|----------|
| **Timestamps are day-first** (`D/M/YYYY H:MM`) | First component reaches 31, second only 3; month-first parsing fails on 50,400 rows | Parse with explicit format `%d/%m/%Y %H:%M` |
| **6,703 (6.7%) negative `vibration` values** | Magnitudes match the positive values (KS test p ≈ 0.58); the anomaly label treats < -80 the same as > 80 | Sign error → use `abs(vibration)`; no rows dropped |
| **14,000 (14%) missing `temperature`** | Missingness unrelated to the target, machine or any column (all tests non-significant after Bonferroni correction) → MCAR | Median imputation + `temperature_missing` indicator, fitted on the training split only |
| **Outliers** in temperature / vibration | High-side outliers are 100% maintenance cases | Kept – they are real high-risk events |
| `downtime_risk` | Equals `anomaly_flag` (ρ = 1.00) except 12 rows with 0.88–0.99 | Redundant – dropped |
| `failure_type` | Non-Normal only when `machine_status = 2`; 1,956 failures are labelled "Normal" | Post-failure information – dropped |
| Duplicates | None (every timestamp is unique; one reading per minute) | No action |

### Relationship with the target

1. **Class imbalance:** 19.7% of readings need maintenance (≈ 4 : 1). Always predicting "no" scores 80.3%
   accuracy, so accuracy is not a useful metric.
2. **Target leakage:** the target is exactly
   `anomaly_flag == 1 OR machine_status == 2 OR predicted_remaining_life < 20` (0 exceptions in 100,000 rows).
3. **`anomaly_flag` is a threshold rule:** `temperature > 90 °C OR |vibration| > 80 mm/s`. Every anomaly also has a
   `predicted_remaining_life` below 50 hours.
4. **Sensors:** `temperature` is the strongest sensor (rank-biserial r ≈ 0.34), then `vibration` (r ≈ 0.12), both
   with sharp step effects at 90 °C and 80 mm/s. **`humidity`, `pressure` and `energy_consumption` show no
   relationship** with the target (|r| < 0.01, mutual information ≈ 0) and are uniformly distributed.
5. **No temporal or machine effects:** maintenance rate is flat across hour, weekday, date and machine (chi-square
   p > 0.05), and lag-1 autocorrelation within each machine is ≈ 0, so readings behave as independent observations.
6. **About 45% of positives come only from the failure state** (`machine_status = 2`), which has the same sensor
   averages as normal operation. A leakage-free model that uses only sensor readings therefore has a recall ceiling
   well below 100%.

## 8. Feature engineering (implemented in the pipeline)

| Feature | Definition | Justification |
|---------|------------|---------------|
| `vibration` | `abs(vibration)` | Fixes the sign error |
| `temperature` | Median-imputed (training-split median) | MCAR; on hidden values median was as accurate as mean / per-machine median and better than KNN (RMSE 10.04 vs 10.89 °C). Iterative imputation was only ~2% better (9.83 °C) and relied on the leaky `predicted_remaining_life` column |
| `temperature_missing` | 1 if temperature was missing | Tells the model a value was imputed; 922 missing values hid readings above 90 °C |
| `temp_above_90` | 1 if temperature > 90 | Maintenance rate jumps from ~12–17% to 100% above 90 °C |
| `vibration_above_80` | 1 if \|vibration\| > 80 | Maintenance rate jumps from ~16–19% to 100% above 80 mm/s |

**Excluded from the main feature set:** `anomaly_flag`, `downtime_risk`, `machine_status`, `failure_type`,
`predicted_remaining_life` (target leakage / post-failure information), and `timestamp`, `machine_id`
(no signal). The pipeline should allow a configurable `all` feature set that includes the derived columns,
for comparison only.

## 9. Choice of models

Three models span a deliberate complexity spectrum (linear → bagged ensemble → boosted ensemble) so a
simple baseline sets the floor and the tree ensembles exploit the threshold structure found in the EDA.
All three share the same stratified train/test split, stratified 5-fold CV and `class_weight="balanced"`
so the comparison is like-for-like.

| Model | Why it fits this problem |
|-------|--------------------------|
| **Logistic Regression** (`sklearn.linear_model.LogisticRegression`) | Interpretable baseline. With `StandardScaler` and the engineered `temp_above_90` / `vibration_above_80` features, the linear decision surface can already exploit the two dominant step effects. If a tree ensemble cannot beat this, the added complexity is not worth it. |
| **Random Forest** (`sklearn.ensemble.RandomForestClassifier`) | Discovers thresholds automatically, is insensitive to feature scale and robust to noisy / uninformative features (humidity, pressure, energy consumption all have ρ ≈ 0 with the target). Bagging 200 trees reduces variance on the random sensor readings. |
| **Histogram Gradient Boosting** (`sklearn.ensemble.HistGradientBoostingClassifier`) | Same native support for threshold splits plus sequential boosting to focus on hard borderline cases. Handles missing values natively (a backup to the median imputation) and supports L2 regularisation and early stopping, which matter here because ~45% of positives come only from the failure state, giving a soft recall ceiling. |

### Hyperparameter tuning

- **Method:** `RandomizedSearchCV` with `n_iter=10` (configurable in `tuning` in `src/config.yaml`).
  `GridSearchCV` is available via `--set tuning.method=grid`. Random search is preferred because the
  tree search spaces have 48–54 combinations each and the gain from exhaustive search over 10
  stratified samples is small compared with the extra runtime.
- **Cross-validation:** stratified 5-fold, so the ~19.7% positive rate is preserved in every fold.
- **Scoring:** `average_precision` (PR-AUC) — threshold-free and robust to the 4 : 1 class imbalance.
- **Search spaces** (`search_space` in `src/config.yaml`):
  - Logistic Regression — `C ∈ {0.001, 0.01, 0.1, 1.0, 10.0}` (regularisation strength)
  - Random Forest — `max_depth ∈ {6, 10, 16, null}`, `min_samples_leaf ∈ {1, 5, 20, 50}`,
    `max_features ∈ {sqrt, 0.5, 1.0}`
  - Hist Gradient Boosting — `learning_rate ∈ {0.03, 0.1, 0.3}`,
    `max_leaf_nodes ∈ {15, 31, 63}`, `min_samples_leaf ∈ {20, 50, 100}`,
    `l2_regularization ∈ {0.0, 1.0}`
- **Best parameters selected** (from `saved_model/sensor/training_summary.json`):
  Logistic Regression `C=0.001`; Random Forest `max_depth=6, min_samples_leaf=1, max_features=0.5`;
  Hist Gradient Boosting `learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=100,
  l2_regularization=0.0`.

## 10. Evaluation metrics and results

### Why these metrics

- **Recall** on the "maintenance required" class is the primary metric: a missed case means unscheduled
  downtime, which is more costly than a false alert.
- **Precision**, **F1** and the **confusion matrix** make the false-alert rate for the maintenance team
  visible alongside recall.
- **PR-AUC** is the threshold-free view used for tuning, because accuracy is misleading at a 4 : 1
  imbalance (always predicting "no" scores 80.3% accuracy).
- **ROC-AUC** is reported for comparability but trusted less than PR-AUC on imbalanced data.

### Test-set results (threshold = 0.35, sensor feature set)

From [reports/sensor/metrics.json](reports/sensor/metrics.json):

| Model | Recall | Precision | F1 | PR-AUC | ROC-AUC | Accuracy | TP / FP / FN / TN |
|-------|-------:|---------:|----:|------:|-------:|--------:|------------------:|
| **Logistic Regression** | **0.918** | 0.210 | 0.342 | 0.609 | 0.719 | 0.304 | 3614 / 13596 / 325 / 2465 |
| Random Forest           | 0.898 | 0.213 | 0.344 | 0.611 | 0.723 | 0.325 | 3536 / 13092 / 403 / 2969 |
| Hist Gradient Boosting  | 0.776 | **0.241** | **0.368** | 0.607 | 0.716 | **0.474** | 3058 / 9641 / 881 / 6420 |

- **Logistic Regression wins on recall (91.8%)** — it catches the most maintenance cases, which matches
  the stated priority, at the cost of the highest false-alert rate.
- **Hist Gradient Boosting wins on precision, F1 and accuracy** — pick it if false alerts are more costly
  than the small drop in recall.
- All three models have almost identical PR-AUC (≈ 0.61), which means the ranking of probabilities is
  very similar; the differences in the table above come from how each model places the threshold-0.35
  cut-off, not from the underlying signal.

### Feature importance (permutation on PR-AUC)

From [reports/sensor/feature_importance.csv](reports/sensor/feature_importance.csv) — the engineered
threshold features dominate every model, confirming the EDA finding that temperature > 90 °C and
|vibration| > 80 mm/s are the two switches that drive maintenance events:

| Model | Top 3 features |
|-------|----------------|
| Logistic Regression | `temp_above_90` (0.297), `vibration_above_80` (0.126), `temperature_missing` (0.024) |
| Random Forest | `temperature` (0.107), `temp_above_90` (0.065), `vibration` (0.027) |
| Hist Gradient Boosting | `temp_above_90` (0.351), `vibration_above_80` (0.085), `temperature_missing` (0.018) |

`humidity`, `pressure` and `energy_consumption` have importance scores within one standard deviation of
zero in every model, matching the EDA (no bivariate signal).

### Plots

- [reports/sensor/confusion_matrices.png](reports/sensor/confusion_matrices.png) — side-by-side confusion
  matrices (comparison at the operating threshold)
- [reports/sensor/precision_recall_curves.png](reports/sensor/precision_recall_curves.png) — PR curves,
  threshold-free comparison with the no-skill baseline
- [reports/sensor/feature_importance.png](reports/sensor/feature_importance.png) — permutation importance
  bar charts per model
- [reports/sensor/model_plots/](reports/sensor/model_plots/) — model-specific plots generated by
  `python scripts/visualize_models.py` (logistic coefficients, one Random Forest tree, Random Forest
  built-in importance, Hist Gradient Boosting learning curve)
- [docs/architecture.png](docs/architecture.png) — overall system architecture diagram (generated by
  `python scripts/draw_architecture.py`; source: [docs/architecture.mmd](docs/architecture.mmd))
