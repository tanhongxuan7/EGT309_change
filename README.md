# EGT309 Project – Predictive Maintenance (`maintenance_required`)

> **Status:** Task 1 (EDA), data preparation and the model training/evaluation pipeline are complete.
> Model-choice and metric justifications (sections 9–10) are pending.

## 1. Group information

| | |
|---|---|
| **Group Change** | TODO |
| **Tham Hon Shane** | TODO – name |
| **Khoo Jayho** | TODO – name |
| **https://github.com/tanhongxuan7/EGT309_change** | TODO – public repo link |

### Who wrote which file

Each member must write at least one `.py` file for the code-quality assessment.

| File | Author | Description |
|------|--------|-------------|
| `eda.ipynb` | TODO | Task 1 exploratory data analysis |
| `src/ingest.py` | Khoo Jayho (Week 7) | CSV ingestion and validation |
| `src/features.py` | Khoo Jayho (Week 7) | Data cleaning and feature engineering |
| `src/prepare_data.py` | Khoo Jayho (Week 7) | Training/test split and CSV export |
| `src/config.yaml` | TODO | Data split, feature thresholds, hyperparameters, search spaces, paths and evaluation settings |
| `src/config.py` | TODO | Loads and validates the YAML config; shared command-line options |
| `src/model_factory.py` | TODO | Builds model pipelines and grid/random searches from the config |
| `src/artifacts.py` | TODO | Loads the prepared splits; saves and loads trained models |
| `src/train.py` | TODO | Tunes, trains and saves each configured model |
| `src/evaluate.py` | TODO | Test-set metrics, confusion matrices and permutation feature importance |
| `src/plots.py` | TODO | Model-comparison charts |
| `src/tables.py` | TODO | Formats result tables for terminal output |
| `run.sh` | TODO | Runs the full pipeline end to end |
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
├── reports/<feature_set>/          # metrics.csv/json, feature_importance.csv, plots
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

**TODO (Task 2).** Recommendations from the EDA:

- The relationships are threshold-shaped (step changes at 90 °C and 80 mm/s), which favours **tree-based models**
  (e.g. Random Forest, Gradient Boosting such as `HistGradientBoostingClassifier`, which also handles missing
  values natively).
- **Logistic Regression** (with standard scaling and the threshold features) as an interpretable baseline.
- Use a **stratified** train/test split and stratified cross-validation (19.7% positive class; no time
  dependence, so a random split is appropriate).
- Hyperparameter tuning method and justification: TODO.

## 10. Evaluation metrics

**TODO (Task 2)** – final choice and results. Recommendation from the EDA:

- **Recall** on the "maintenance required" class is the priority, because a missed case means unscheduled
  downtime.
- Report it together with **precision**, **F1**, **PR-AUC** and the **confusion matrix**, so the false-alert rate
  for the maintenance team is visible too.
- Do **not** rely on accuracy because of the class imbalance.
