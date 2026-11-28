# Predicting Uber and Lyft Pickup Delays Using Apache Spark ML

CIS 5560 term project using Databricks Free Edition, PySpark, and Spark ML to classify extended passenger pickup waits.

## Project status

Data engineering and cleaned-data export are complete. Model training, tuning, comparisons, and final evaluation are pending.

Planned algorithms:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient-Boosted Trees
5. Linear SVC

## Data

Source: [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).

Use **High Volume For-Hire Vehicle Trip Records** for September 2025 through September 2026, inclusive.

- Monthly Parquet files: **13**
- Verified raw size: **6,635,373,789 bytes**
- Raw records: **272,844,412**
- Uber code: `HV0003`
- Lyft code: `HV0005`
- Geographic scope: pickups in NYC’s five boroughs

## Target definition

Passenger wait is `pickup_datetime - request_datetime`.

- `label = 1.0`: wait exceeds 600 seconds.
- `label = 0.0`: wait is 600 seconds or less.

The 10-minute threshold is a project definition, not an official TLC standard. This measures request-to-passenger-pickup time, rather than driver arrival time.

## Cleaning and verification

| Action | Records excluded |
|---|---:|
| Remove negative waits | 3,435,617 |
| Exclude outside-NYC and Newark Airport pickups | 13,387 |
| Remove excess exact-row copies | 17 |
| **Final retained records** | **269,395,391** |

Checks covered file inventory and size, monthly schemas, timestamp coverage, company codes, pickup-zone lookup validity, feature values, labels, and exact-row matches.

No missing request or pickup timestamps were found. Zero waits and all positive waits were retained. Extreme positive waits remain a data-quality limitation.

## Features

Candidate model inputs:

`company`, `PULocationID`, `pickup_borough`, `request_hour`, `request_day_of_week`, `request_month`, `is_weekend`, `shared_requested`, `wav_requested`.

Treat location IDs as categories. Day numbering is Sunday=1 through Saturday=7.

Audit columns include timestamps, request date, source filename, pickup-zone name, and wait measurements. These are excluded from the feature vector. Pickup geography is used as a proxy for requested pickup geography; the dataset does not establish whether those locations always coincide.

## Reproduce the data preparation

1. Download the 13 monthly High Volume FHV Parquet files and the TLC Taxi Zone Lookup CSV.
2. Import `01_Data_Engineering_Uber_Lyft.ipynb` into Databricks Free Edition.
3. Run the setup cells to create the `workspace.cis5560` schema and required volumes.
4. Upload monthly files to `/Volumes/workspace/cis5560/tlc_raw/`.
5. Upload `taxi_zone_lookup.csv` to `/Volumes/workspace/cis5560/tlc_reference/`.
6. Execute the remaining notebook sections in order and review the assertions.

The table and export writes intentionally fail if their destinations already exist. For a fresh full rerun, use new output names and paths.

## Cleaned export

- Records: **269,395,391**
- Parquet part files: **284**
- Combined size: **5,255,565,780 bytes**
- Export writing time: **29.82 seconds**, excluding other pipeline work

Load within the originating workspace, with appropriate volume access:

```python
df = spark.read.parquet(
    "/Volumes/workspace/cis5560/tlc_clean/uber_lyft_pickup_delays_v1"
)
```

For another workspace, transfer the complete export folder and update the path. Large data files are stored outside GitHub.

## Modeling plan

Use consistent data splits across models and preserve an untouched test set. Fit learned preprocessing on training data. Apply CrossValidation and TrainValidationSplit within development data.

Compare suitable classification metrics and computing time, accounting for the minority delay class. Report feature importance or coefficients where supported, with appropriate interpretation.

## Deliverables

- Data engineering notebook with verification outputs
- Modeling and tuning notebooks
- Model comparison results
- Reproducible tutorial
- 4–5 page term paper
- Final presentation
