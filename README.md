# EGT309 Project - Team Change

The project compares Logistic Regression, Random Forest and Histogram Gradient Boosting on the
same sensor-based maintenance task. Models are tuned using average precision and compared at a
shared score cutoff of 0.35. Logistic Regression has the highest recall at that cutoff. See the
[model and tuning rationale](#10-choice-of-models-and-tuning) and [test results](#11-evaluation-metrics-and-results).

## 1. Group information

| Item | Details |
|---|---|
| Group | Change |
| Members | Tham Hon Shane and Khoo Jayho |
| Repository | [EGT309_change](https://github.com/tanhongxuan7/EGT309_change) |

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
| `agent/*.py` | AI assistance is documented in the individual GenAI Use Declaration | Optional pipeline assistant for running the pipeline and explaining its results |

## 2. Problem statement (summary)

The project uses 100,000 readings from 50 machines to predict whether a reading indicates a need for
maintenance (`maintenance_required`: 0 = No, 1 = Yes). The goal is to help the maintenance team prioritise
inspections and reduce unscheduled downtime. The assignment calls for exploratory data analysis, a
comparison of at least three models and an analysis of which inputs contribute most to their predictions.
See the [problem statement and data dictionary](ProjectData/Problem%20Statement.pdf) and the
[project guidelines](ProjectData/Project%20Guidelines.pdf).

## 3. Project structure

```
.
├── ProjectData/                    # Assignment brief, guidelines and declaration template
├── data/
│   └── proj_machine_readings.csv   # raw dataset (100,000 rows, 13 columns)
├── eda.ipynb                       # Task 1 – exploratory data analysis
├── README.md
├── requirements.txt                # Python dependencies of the pipeline and notebook
├── agent/                          # Optional pipeline assistant (python -m agent): runs src/ and shows results
│   ├── pipeline_tools.py           # Runs each pipeline step as a subprocess
│   ├── report.py                   # Formats metrics, tuned params and top features as tables
│   ├── llm_tools.py                # Tools and instructions for the chat backend
│   ├── code_tools.py               # Read-only access to the project's source files for the chat
│   ├── guardrails.py               # Keeps chat requests within the project scope
│   ├── ollama_agent.py             # Chat backend: local model through Ollama (free)
│   └── __main__.py                 # python -m agent [chat] | run | results | ask
├── Dockerfile, docker-compose.yml  # Containers for the pipeline, the assistant and Jupyter
├── .env.example                    # Template for the assistant's settings (copy to .env)
├── src/
│   ├── ingest.py                   # Import the CSV into SQLite, fetch and validate readings
│   ├── features.py                 # Cleaning and feature engineering
│   ├── prepare_data.py             # Stratified train/test split -> data/prepared/<feature_set>/
│   ├── config.yaml                 # Preparation, model, tuning, path and evaluation settings
│   ├── config.py                   # Config loading/validation and shared CLI options
│   ├── model_factory.py            # Builds pipelines and hyperparameter searches
│   ├── artifacts.py                # Prepared-data loading, model save/load
│   ├── train.py                    # Tune, train and save models
│   ├── evaluate.py                 # Test-set metrics and feature importance
│   ├── plots.py                    # Comparison charts
│   └── tables.py                   # Terminal tables (used by the pipeline assistant)
├── saved_model/<feature_set>/      # Trained models (.joblib), training_summary.json, config_used.yaml
├── reports/<feature_set>/          # metrics.csv/json, feature_importance.csv, plots, model_plots/
├── scripts/                        # Standalone helper scripts (not part of the pipeline)
│   ├── visualize_models.py         # Per-model plots: LR coefficients, RF tree + Gini importance, HGB learning curve
│   └── draw_architecture.py        # Renders docs/architecture.png
└── run.sh                          # Runs the pipeline end to end
```

## 4. How to run the EDA notebook

Use **Python 3.12**, the version used for the saved notebook. Install it from
[python.org](https://www.python.org/downloads/) if needed, then run the commands from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m notebook eda.ipynb
```

On Bash:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m notebook eda.ipynb
```

Run the notebook cells in order. The notebook reads `data/proj_machine_readings.csv`. On Windows,
if PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` in the
commands after the activation step.

## 5. How to run the pipeline

After installing the dependencies from section 4, run from the repository root in the VS Code terminal.

```powershell
python -m src.prepare_data
```

The ingestion step imports `data/proj_machine_readings.csv` into an in-memory SQLite table and fetches
the readings in CSV order. Preparation validates and splits those readings, then writes `train.csv` and
`test.csv` under `data/prepared/sensor/`. The default stratified split uses seed 42 and produces 80,000 training rows
and 20,000 test rows while preserving the maintenance rate in both splits. The transformer learns the
temperature median from the training rows and applies the same preparation to both splits. Each output
includes `maintenance_required` as its final column. The `seed`, `data` and `preparation` settings
in [src/config.yaml](src/config.yaml) can be overridden with `--set`. For example,
`python -m src.prepare_data --set preparation.test_size=0.25` creates a 75/25 split.
Use the same configuration throughout a run to keep the prepared data, models and reports aligned.

### Train and evaluate the models

```powershell
python -m src.train       # tune + train every enabled model, save to saved_model/sensor/
python -m src.evaluate    # score them on the test set, write reports/sensor/
```

From an activated Bash environment, `bash run.sh` runs all three stages in order.
To view the saved results without retraining, run `python -m agent results`.

## 6. Docker

Install and start [Docker Desktop](https://www.docker.com/products/docker-desktop/) and run the
commands from the repository root.

### Run the pipeline

```powershell
docker compose up --build evaluate
```

Compose runs preparation, training and evaluation in order. Outputs are written to
`data/prepared/sensor/`, `saved_model/sensor/` and `reports/sensor/` on the host.

To run the same pipeline as a single container in PowerShell, build and run the image directly.

```powershell
docker build -t egt309 .
docker run --rm -v "${PWD}/saved_model:/app/saved_model" -v "${PWD}/reports:/app/reports" egt309
```

### Start the notebook development environment

```powershell
docker compose --profile dev up --build notebook
```

Open the token-bearing URL printed in the logs at `http://127.0.0.1:8888`, then select
`eda.ipynb`. The repository is mounted in the container, so notebook edits are saved on the
host. Press Ctrl+C to stop the notebook server.

## 7. Optional pipeline assistant with Ollama

Ollama is needed for `chat` and `ask`. The notebook, training pipeline, `agent run` and
`agent results` work with the Python dependencies alone.

1. Download Ollama for your operating system from the
   [official download page](https://ollama.com/download). On Windows, run
   `OllamaSetup.exe` and open a new terminal. On macOS, install and open the Ollama app.
   On Linux, follow the [official installation instructions](https://docs.ollama.com/linux).
2. Check the CLI and download the default model. [Qwen3 4B](https://ollama.com/library/qwen3:4b)
   supports tool calling and requires about 2.5 GB for the download.

   ```text
   ollama --version
   ollama pull qwen3:4b
   ollama list
   ```

   If Ollama cannot connect to its server, open the Ollama app or start `ollama serve` in
   a separate terminal, then retry the download. Keep Ollama running while using chat.
3. From the repository root, with the Python environment from section 4 active, try a
   question about the included results or start an interactive session.

   ```text
   python -m agent ask "Which model has the best recall? Use the saved sensor results."
   python -m agent chat
   ```

   The demo answer should identify Logistic Regression with recall of about 91.75%. Type
   `exit` to leave the chat. Local chat uses `http://localhost:11434` by default.

To run the assistant in Docker, keep Ollama running on the host with the model downloaded.

```text
docker compose run --rm --build agent ask "Which model has the best recall? Use the saved sensor results."
docker compose run --rm agent chat
```

Compose connects to `http://host.docker.internal:11434` by default. If the container cannot
reach Ollama, check that the host server is running and reachable from Docker, or run chat
directly on the host using the commands above.

The defaults work without an `.env` file. To choose another tool-capable model, download it
first, then pass `--model MODEL_NAME` to `chat` or `ask`, or copy `.env.example` to
`.env` and change `OLLAMA_MODEL`. Leave `OLLAMA_HOST` unset to use the appropriate host
for a local or Docker run.

## 8. Summary of key EDA findings

Full details, statistics and charts are in [eda.ipynb](eda.ipynb).

### Data quality

| Issue | Evidence | Handling |
|-------|----------|----------|
| **Timestamps are day-first** (`D/M/YYYY H:MM`) | First component reaches 31, second only 3; month-first parsing fails on 50,400 rows | Parse with explicit format `%d/%m/%Y %H:%M` |
| **6,703 (6.7%) negative `vibration` values** | Magnitudes match the positive values (KS test p ≈ 0.58); the anomaly label treats < -80 the same as > 80 | Sign error → use `abs(vibration)`; no rows dropped |
| **14,000 (14%) missing `temperature`** | The tests found no association with the target, machine or other columns after Bonferroni correction, consistent with missing completely at random (MCAR) | Record missingness with `temperature_missing` and fill gaps using the training median |
| **Outliers** in temperature / vibration | High-side outliers are 100% maintenance cases | Kept because high readings carry maintenance information in this dataset |
| `downtime_risk` | Equals `anomaly_flag` (ρ = 1.00) except 12 rows with 0.88–0.99 | Redundant – dropped |
| `failure_type` | Non-Normal only when `machine_status = 2`; 1,956 failures are labelled "Normal" | Post-failure information – dropped |
| Duplicates | None (every timestamp is unique; one reading per minute) | No action |

### Relationship with the target

1. **Class imbalance.** About 19.7% of readings need maintenance (≈ 4 : 1). Always predicting "no" gives
   about 80.3% accuracy and zero recall.
2. **Target leakage:** the target is exactly
   `anomaly_flag == 1 OR machine_status == 2 OR predicted_remaining_life < 20` (0 exceptions in 100,000 rows).
3. **`anomaly_flag` closely follows a threshold rule.** The rule `temperature > 90 °C OR |vibration| > 80 mm/s`
   has five discrepancies near the boundaries among the 86,000 rows with observed temperatures. Every
   anomaly has a `predicted_remaining_life` below 50 hours.
4. **Sensors:** `temperature` is the strongest sensor (rank-biserial r ≈ 0.34), then `vibration` (r ≈ 0.12), both
   with sharp step effects at 90 °C and 80 mm/s. **`humidity`, `pressure` and `energy_consumption` show no
   relationship** with the target (|r| < 0.01, mutual information ≈ 0) and are uniformly distributed.
5. **Weak temporal and machine effects.** The EDA found no significant difference in maintenance rates across
   hours, weekdays, dates or machines (chi-square p > 0.05). Within-machine lag-1 autocorrelation was close to zero.
6. **About 45% of positives meet only the failure-state condition** (`machine_status = 2`). Their sensor
   averages resemble those of normal operation, which makes these cases hard to identify without also
   flagging many negatives.

## 9. Feature engineering (implemented in the pipeline)

The default `sensor` set contains eight inputs. It keeps the five measured channels (`temperature`,
`vibration`, `humidity`, `pressure`, `energy_consumption`) and adds three indicators. Keeping all five
channels gives every model the same inputs and lets the importance analysis check whether the three weak
sensors contribute once the models also see temperature and vibration.

| Feature | Definition | Justification |
|---------|------------|---------------|
| `vibration` | `abs(vibration)` | Treats sign reversals consistently and preserves high-magnitude readings |
| `temperature` | Missing values filled with the training median | Keeps incomplete rows and limits the influence of extreme readings. In the notebook's masked-value experiment, the median matched the mean and per-machine median and beat KNN (RMSE 10.04 vs 10.89 °C). Iterative imputation reached 9.83 °C using `predicted_remaining_life`, a target-leaking input |
| `temperature_missing` | 1 if temperature was missing before imputation | Distinguishes a filled value from a measurement. The median can hide a high-temperature event when the original measurement is missing |
| `temp_above_90` | 1 if temperature > 90 | Maintenance rate jumps from ~12–17% to 100% above 90 °C |
| `vibration_above_80` | 1 if \|vibration\| > 80 | Maintenance rate jumps from ~16–19% to 100% above 80 mm/s |

The default set excludes `anomaly_flag`, `downtime_risk`, `machine_status`, `failure_type` and
`predicted_remaining_life` because they contain label rules or post-failure information. It also excludes
`timestamp` and `machine_id` because the EDA found no clear association with the target. The optional
`all` set adds the derived columns, including one-hot encoded `failure_type`, for a leakage comparison.

## 10. Choice of models and tuning

The three classifiers test whether tree-based interactions improve on a linear model that already has
access to the temperature and vibration flags. All three use the same input features, stratified split
and stratified five-fold cross-validation. Each uses `class_weight: balanced` so the minority maintenance
class has more influence during fitting.

| Model | Why it fits this problem |
|-------|--------------------------|
| **Logistic Regression** | Provides a baseline with interpretable coefficients. The two sensor flags give it a step change at each EDA threshold. `StandardScaler` puts the features on comparable scales for regularisation. |
| **Random Forest** | Can learn additional cutoffs and interactions from temperature and vibration magnitude. Averaging 200 trees reduces the variance of a single tree. A depth limit and minimum leaf size help control overfitting to weak sensor channels. |
| **Histogram Gradient Boosting** | Tests whether sequential trees can improve on the linear and bagged models. Histogram bins make finding numeric splits more efficient on the 80,000 training rows. Learning rate, leaf size and early stopping control how closely the model fits the training data. |

### Hyperparameter tuning

Each candidate is evaluated on five stratified folds of the training split. `RandomizedSearchCV` tries
up to 10 configurations per model to limit the number of tree fits. It covers all five Logistic
Regression candidates and samples 10 of the 48 Random Forest and 10 of the 54 boosting candidates.
Use `--set tuning.method=grid` for an exhaustive search over the configured search spaces.

The search ranks candidates by mean **average precision (AP)**, which rewards ranking maintenance
cases highly across score cutoffs. This suits the minority class and lets all candidates be compared
before applying a decision threshold. Each winning configuration is refitted on the full training split.
See [src/config.yaml](src/config.yaml) for all candidate values.

| Model | Selected hyperparameters | Mean CV AP |
|-------|--------------------------|-----------:|
| Logistic Regression | `C=0.001` | 0.6155 |
| Random Forest | `max_depth=6`, `min_samples_leaf=1`, `max_features=0.5` | 0.6143 |
| Histogram Gradient Boosting | `learning_rate=0.03`, `max_leaf_nodes=31`, `min_samples_leaf=100`, `l2_regularization=0.0` | 0.6128 |

Scores and settings are recorded in [training_summary.json](saved_model/sensor/training_summary.json).

## 11. Evaluation metrics and results

### Why these metrics

- **Recall** measures the share of maintenance cases the model flags. It is the primary metric because
  a missed case can delay an inspection and lead to unscheduled downtime.
- **Precision** measures how many alerts correspond to maintenance cases. **F1** summarises the balance
  between precision and recall, and the **confusion matrix** gives the actual numbers of alerts and missed cases.
- **Average precision** summarises the precision–recall curve across cutoffs. The reports store it under
  `pr_auc` and compute it with scikit-learn's `average_precision_score`. The no-skill reference is the test
  positive rate of about 19.7%. **ROC-AUC** provides a second summary of ranking quality, and **accuracy**
  gives context against the 80.3% achieved by always predicting no maintenance.

### Why use a 0.35 score cutoff

The evaluation flags readings whose predicted class-1 score is at least 0.35. The shared cutoff reflects a
preference for catching more maintenance cases. On the same sensor test split, moving Logistic
Regression from 0.50 to 0.35 raised recall from 39.98% to 91.75% and reduced precision from 100% to 21.00%.
The project uses 0.35 as a demonstration cutoff. Selecting an operational cutoff would require separate
validation against an acceptable alert workload or agreed costs for missed cases and false alerts.

To compare another cutoff using the saved models, prepare the default split first as in section 5. This
command saves the comparison under `reports/threshold_050/sensor/`.

```powershell
python -m src.evaluate --set evaluation.threshold=0.50 --set output.report_dir=reports/threshold_050
```

### Test-set results (threshold = 0.35, sensor feature set)

The test split contains 20,000 readings, including 3,939 maintenance cases. TP and FP are true and false
alerts, while FN and TN are missed cases and correctly unflagged readings. [Saved metrics](reports/sensor/metrics.json)

| Model | Recall | Precision | F1 | AP | ROC-AUC | Accuracy | TP / FP / FN / TN |
|-------|-------:|----------:|----:|---:|--------:|---------:|------------------:|
| Logistic Regression | **0.9175** | 0.2100 | 0.3418 | 0.6094 | 0.7189 | 0.3039 | 3,614 / 13,596 / 325 / 2,465 |
| Random Forest | 0.8977 | 0.2127 | 0.3439 | **0.6109** | **0.7228** | 0.3252 | 3,536 / 13,092 / 403 / 2,969 |
| Histogram Gradient Boosting | 0.7763 | **0.2408** | **0.3676** | 0.6068 | 0.7160 | **0.4739** | 3,058 / 9,641 / 881 / 6,420 |

- **Logistic Regression is the project's recall-first choice at 0.35.** It flags 17,210 readings (86.05%),
  including 13,596 false alerts. It catches 78 more maintenance cases than Random Forest and adds 504 false alerts.
- **Random Forest has the highest test AP and ROC-AUC.** Test AP ranges from 0.6068 to 0.6109 across the three models,
  so the observed differences in this ranking metric are small.
- **Histogram Gradient Boosting has the highest precision, F1 and accuracy at 0.35.** It raises 3,955 fewer
  false alerts than Logistic Regression and misses 556 additional maintenance cases.

### Why we prioritised recall over precision

We prioritised recall because the aim is to identify as many machines that need maintenance as possible.
We consider a missed case more harmful than a false alert: a missed case can lead to a breakdown and
unscheduled downtime, while a false alert usually costs an extra inspection.

The trade-off is lower precision. At the 0.35 cutoff, Logistic Regression catches 3,614 of the 3,939
maintenance cases and misses 325, but only about one in five of its alerts is correct. We accepted these
extra false alerts in order to miss fewer maintenance cases.

### Feature importance (permutation on average precision)

For each model, evaluation shuffles one feature at a time and measures the resulting drop in AP. The
reported means come from five repeats on a stratified sample of 5,000 test readings. [Saved feature importance](reports/sensor/feature_importance.csv)

| Model | Top 3 features |
|-------|----------------|
| Logistic Regression | `temp_above_90` (0.297), `vibration_above_80` (0.126), `temperature_missing` (0.024) |
| Random Forest | `temperature` (0.107), `temp_above_90` (0.065), `vibration` (0.027) |
| Histogram Gradient Boosting | `temp_above_90` (0.351), `vibration_above_80` (0.085), `temperature_missing` (0.018) |

Temperature and vibration, as numeric values or threshold flags, account for the largest drops in AP.
Random Forest relies most on the numeric temperature, while the other two rely most on the temperature flag.
A reading and its threshold flag carry overlapping information, so the size of a drop depends on what
other inputs the model can use. `humidity`, `pressure` and `energy_consumption` each have an absolute
mean importance below 0.004 for all three models.

### Limits of the evaluation

The random row split holds test rows out of model fitting and tuning. The initial EDA used the full
dataset and informed feature design. The task predicts the label on the current reading, so these
results give no measure of warning lead time. A later-period or whole-machine holdout would be needed
to measure performance on future readings or unseen machines.

### Plots

- Compare alert counts at the operating cutoff in the [confusion matrices](reports/sensor/confusion_matrices.png).
- Compare precision and recall across cutoffs against the no-skill reference in the [precision–recall curves](reports/sensor/precision_recall_curves.png).
- Compare how much model scores depend on each input in the [permutation importance charts](reports/sensor/feature_importance.png).
- After preparing the default split and fitting all three models, run `python scripts/visualize_models.py` to
  regenerate the [model-specific plots](reports/sensor/model_plots/).
- Run `python scripts/draw_architecture.py` to generate the system architecture diagram at
  `docs/architecture.png`.
