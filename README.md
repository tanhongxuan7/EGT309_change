# EGT309 Project – Predictive Maintenance (`maintenance_required`)

The project compares Logistic Regression, Random Forest and Histogram Gradient Boosting on the
same sensor-based maintenance task. Models are tuned using average precision and compared at a
shared score cutoff of 0.35. Logistic Regression has the highest recall at that cutoff. See the
[model and tuning rationale](#9-choice-of-models-and-tuning) and [test results](#10-evaluation-metrics-and-results).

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
| `agent/*.py` | Written with AI assistance (Claude Code) – declare in the GenAI Use Declaration | Optional pipeline assistant: runs the pipeline and shows the results; not part of `src/` |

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
├── ProjectData/                    # Assignment brief, guidelines, declaration template and source CSV copy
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

Use **Python 3.12**, the version used for this project. Run the commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter notebook eda.ipynb
```

On Bash:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook eda.ipynb
```

Run the notebook cells in order. The notebook reads `data/proj_machine_readings.csv`.

## 5. How to run the pipeline

After installing the dependencies from section 4, run from the repository root in the VS Code terminal.

```powershell
python -m src.prepare_data
```

This reads `data/proj_machine_readings.csv` and writes `train.csv` and `test.csv` under
`data/prepared/sensor/`. The default stratified split uses seed 42 and produces 80,000 training rows
and 20,000 test rows while preserving the maintenance rate in both splits. The transformer learns the
temperature median from the training rows and applies the same preparation to both splits. Each output
includes `maintenance_required` as its final column. The `seed`, `data` and `preparation` settings
in [src/config.yaml](src/config.yaml) can be overridden with `--set`:

```powershell
python -m src.prepare_data --set preparation.test_size=0.25 --set seed=7
python -m src.prepare_data --set preparation.temperature_threshold=85   # creates temp_above_85
```

If you change the input data, split settings or a feature threshold, regenerate the prepared data and
retrain before evaluating. `src.evaluate` checks that the test data contains every feature required
by the saved model. For a separate experiment, use the same `--set data.prepared_dir=...` across all
three stages and the same `--set output.model_dir=...` for training and evaluation. Set
`--set output.report_dir=...` during evaluation to keep its reports in their own directory.

`--feature-set all` writes to `data/prepared/all/` and includes derived columns that leak the target.
Use it only for comparison.

### Train and evaluate the models

```powershell
python -m src.train       # tune + train every enabled model, save to saved_model/sensor/
python -m src.evaluate    # score them on the test set, write reports/sensor/
```

On Git Bash or Linux, run all three steps with `bash run.sh` or `bash run.sh all` for the comparison
feature set.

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

To add a model, add an entry under `models:` with the import path of a scikit-learn-compatible classifier
that implements `predict_proba`, such as `sklearn.tree.DecisionTreeClassifier`. Both scripts
validate the config before running and stop with a short error message on unknown keys, invalid
values or missing input files. Run `python -m src.train --help` for every option.

The prepared CSVs contain temperatures imputed with a single median from the training split, so the
cross-validation folds share that median. Logistic Regression's scaler is fitted separately within
each fold as part of its model pipeline.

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
| 1 | `prepare` | `python -m src.prepare_data` – ingest, split, clean and engineer features | `data/prepared/<feature_set>/` |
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

## 8. Feature engineering (implemented in the pipeline)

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

## 9. Choice of models and tuning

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

## 10. Evaluation metrics and results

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
- Run `python scripts/draw_architecture.py` to regenerate the [system architecture diagram](docs/architecture.png).
  The [Mermaid diagram](docs/architecture.mmd) shows the same pipeline stages.
