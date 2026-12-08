# Model Evaluation and Visualization — Uber/Lyft Pickup Delays

**CIS 5300 · Group 3 · Model Evaluation component**  
**Project:** Predicting Uber and Lyft Pickup Delays in New York City Using Spark ML  
**Group members:** Nancy Lam, Brian Bao, Diondre Wright

## Purpose and scope

This tutorial reproduces the **model evaluation tables and visualizations** from the saved results produced by the team's Spark ML modeling work. It compares five classification algorithms and tuning methods, analyzes fitting times and permutation feature importance, and displays the full-dataset Logistic Regression test results.

**Important:** This evaluation notebook **does not train the models again** and does not require downloading the entire cleaned dataset. The modeling lead generated the saved results; this notebook uses `pandas` and `matplotlib` to evaluate and visualize the supplied summary files. The original models were built using Spark ML.

The project's binary target is **pickup wait over 600 seconds (10 minutes)**, calculated from request and pickup timestamps. This threshold is a project-defined definition of *extended wait*, not proof that a driver missed a promised ETA.

## Files required

| File | Description |
|---|---|
| `03_Model_Evaluation_Uber_Lyft_2.ipynb` | Executable evaluation notebook, with Markdown directions, tables, and charts |
| `results.zip` | Modeling lead's results; keep its internal directory structure unchanged |

The ZIP contains:

```text
results/
├── sample-0.02pct/
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   └── run_summary.json
├── sample-1pct/
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   └── run_summary.json
└── full-logistic/
    └── full_test.json
```

**Source of result files:** The team's modeling lead. If the ZIP is not stored in the repository, the team must provide a working link or clear instructions for obtaining it; otherwise the tutorial is not independently reproducible. Do not invent a download URL.

**Original raw-data source:** [NYC Taxi and Limousine Commission trip record data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) (High Volume For-Hire Vehicle). The data engineering lead's notebook provides preprocessing steps. The large Parquet dataset should be linked via download instructions, not committed to GitHub.

## Prerequisites

- Access to **Databricks Free Edition** and a Unity Catalog Volume where you can upload a file.
- `03_Model_Evaluation_Uber_Lyft_2.ipynb` and the original `results.zip` downloaded locally.
- Python with `pandas` and `matplotlib` available. The notebook also imports Python standard-library `pathlib`, `io`, `json`, and `zipfile`, and uses `numpy` (through an import in the confusion-matrix cell).

**Execution environment:** The evaluation notebook was run in Databricks. The modeling ZIP reports Spark **3.5.6**, Python **3.11.13**, and `local[2]` for the separate *model training* environment. Data engineering was performed using Databricks serverless. Do not present those as one computer specification or equate `fit_seconds` with end-to-end pipeline execution time.

## Reproduce the evaluation in Databricks

### Step 1 — Import the notebook

1. Sign in to Databricks.
2. Go to **Workspace** and open your project folder.
3. Choose **Import** (location depends on the workspace interface).
4. Select `03_Model_Evaluation_Uber_Lyft_2.ipynb`.
5. Open the imported notebook and attach the available compute, if prompted.

### Step 2 — Upload the result archive

1. Open **Catalog** in the Databricks sidebar.
2. Navigate to a Volume you can write to (or create one if permitted).
3. Choose **Upload to this volume** and select `results.zip`.
4. Copy the exact path of the uploaded archive. **Do not unzip it.**

In the original working environment, the path was:

```text
/Volumes/workspace/default/cis5560/results.zip
```

This is an example; your catalog/schema/volume name may be different.

### Step 3 — Set the file path and verify the input

Under **1. Configure input file**, update:

```python
ZIP_PATH = "/Volumes/workspace/default/cis5560/results.zip"
```

Run the first code cell. It checks the ZIP path, prints the ZIP contents, and loads the model-comparison CSVs, feature-importance CSVs, and summary JSONs. Confirm that it ends with:

```text
Loaded model-comparison results for 5 algorithms × 2 tuning methods at each sample size.
```

If you see `File not found`, verify the ZIP's Volume path. If a CSV/JSON assertion fails, confirm that you uploaded the original ZIP with the file structure listed above.

### Step 4 — View model evaluation tables

Run the code beneath **2. Review model performance**. Verify the tables show **five algorithms × two tuning methods** for each of the **0.02%** and **1%** samples, plus a separate full-dataset September 2026 test summary.

Metrics include accuracy, precision, recall, F1-score, ROC-AUC, PR-AUC, and `fit_seconds`.

### Step 5 — Generate the performance chart

Run **3. Compare all five algorithms on the 1% sample**. The bar chart compares **F1-score and PR-AUC** across the five algorithms using the **CrossValidator** rows, so that each algorithm appears only once.

### Step 6 — Generate the fitting-time chart

Run **4. Compare CrossValidator and TrainValidationSplit fit times**. Confirm that the chart and accompanying table show `fit_seconds` for each algorithm under the two tuning approaches. These times measure **model fitting/tuning in the modeling lead's environment**, not ETL or Databricks execution.

### Step 7 — Generate the feature-importance chart

Run **5. Feature importance**. The chart compares permutation feature importance for both sample sizes. Its measure is the **drop in PR-AUC when a feature is shuffled**: larger positive drops show greater predictive dependence, not causal influence.

The *four features actually modeled* were `company`, `PULocationID`, `request_hour`, and `request_day_of_week`.

### Step 8 — Generate the final evaluation and confusion matrix

Run **6. Full-dataset logistic regression evaluation**. Confirm the notebook displays a summary table, the four-cell confusion matrix, and a heatmap for the **held-out September 2026 test period**. Read the safeguards in **7. Discussion and reporting safeguards** before reporting results.

## Expected results: interpretation checkpoints

The following are **reported results from the team's saved files**, not metrics recalculated from raw trip records.

| 1% sample, CrossValidator | F1-score | PR-AUC |
|---|---:|---:|
| Logistic Regression | 0.2806 | 0.2102 |
| Decision Tree | 0.1874 | 0.1102 |
| Random Forest | 0.2266 | 0.1716 |
| Gradient-Boosted Trees | 0.2304 | 0.1835 |
| Linear SVC | 0.2452 | 0.1618 |

On the full-dataset September 2026 holdout, Logistic Regression reported **accuracy 74.97%, precision 21.24%, recall 42.95%, F1 28.43%, ROC-AUC 0.6654, and PR-AUC 0.2135**. Extended waits accounted for approximately **11.57%** of test rides. Predicting *no extended wait* for every ride would therefore reach **88.43% accuracy**. Report precision, recall, F1, and PR-AUC alongside accuracy, as class imbalance makes accuracy alone misleading.

The 1% sample feature-importance ranking was **pickup location**, **request hour**, **company**, and **day of week**. Do not infer which provider has longer waits from a feature-importance chart alone.

## Constraints and honest reporting

- The `results.zip` contains aggregate scores and confusion counts, **not individual prediction scores**. Do not claim to have reconstructed full ROC/PR curves or per-borough prediction-error maps from these files.
- Sample results (0.02% and 1%) and the full-dataset Logistic Regression result come from different experiments. Label them separately.
- The modeling lead used historical training data, August 2026 model/threshold selection, and a held-out September 2026 final test. Do not claim September was used for training.
- The full-data evaluation is **Logistic Regression only**. The other four algorithms were evaluated on samples.
- Keep the notebook with its code, Markdown, and saved output figures for the tutorial requirement. If a fresh run is required, repeat steps 1–8.

## Suggested GitHub organization

```text
uber-lyft-pickup-delay-project/
├── README.md                         # Overall group project overview
├── notebooks/
│   ├── 01_Data_Engineering_Uber_Lyft.ipynb
│   ├── 02_Model_Training.ipynb       # Actual modeling lead filename may differ
│   └── 03_Model_Evaluation_Uber_Lyft_2.ipynb
├── results/
│   └── results.zip                   # Team-provided result archive, if permitted
├── docs/
│   └── README_Model_Evaluation.md    # This reproducible tutorial
├── presentation/
│   └── model-evaluation-slides.pptx
└── paper/
    └── model-evaluation-section.docx
```

The modeling notebook name above is only a *suggested slot*, not confirmation that a file with that name exists. Adjust filenames to match your teammates' actual deliverables.

**GitHub check:** The notebook must open, the ZIP must be available or linked, `ZIP_PATH` must be clearly explained, the charts must reproduce, and the group's full README should link to this tutorial and the TLC source URL.
