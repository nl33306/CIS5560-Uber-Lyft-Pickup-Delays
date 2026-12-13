"""Fit and evaluate the selected Logistic Regression model on every ride."""

import argparse
import json
import platform
from datetime import date
from pathlib import Path
from time import perf_counter

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, Window, functions as F

FEATURES = ["company", "PULocationID", "request_hour", "request_day_of_week"]
AUGUST = date(2026, 8, 1)
SEPTEMBER = date(2026, 9, 1)
REGULARIZATION = 0.001


# Shared helpers from the original sampled-model script, included here
# so the full-data experiment can run independently of other project files.
def count_if(condition):
    return F.count(F.when(condition, 1))


def make_pipeline(classifier):
    indexed = [f"{name}_index" for name in FEATURES]
    encoded = [f"{name}_encoded" for name in FEATURES]
    # All four inputs are categories. Fit encoders separately inside each fold.
    return Pipeline(stages=[
        StringIndexer(inputCols=FEATURES, outputCols=indexed, handleInvalid="keep"),
        OneHotEncoder(inputCols=indexed, outputCols=encoded),
        VectorAssembler(inputCols=encoded, outputCol="features"),
        classifier,
    ])


def auc(metric, column="score"):
    return BinaryClassificationEvaluator(rawPredictionCol=column, metricName=metric)


def group_rides(spark, path):
    data = spark.read.parquet(path).select("request_date", "wait_seconds", "label", *FEATURES)
    day = F.col("request_date")
    wait = F.col("wait_seconds")
    period = F.when(day < F.lit(AUGUST), "train").when(
        day < F.lit(SEPTEMBER), "selection"
    ).otherwise("test")
    bad = day.isNull() | wait.isNull() | (wait < 0)
    bad = bad | ~F.col("label").eqNullSafe((wait > 600).cast("double"))
    for feature in FEATURES:
        bad = bad | F.col(feature).isNull()

    # The four predictors are categories. Rides in the same split with the
    # same predictors and label contribute to the model through their count.
    return data.withColumn("split", period).groupBy("split", *FEATURES, "label").agg(
        F.count("*").alias("rides"),
        count_if(bad).alias("bad_rows"),
        F.min(day).alias("first_request_date"),
        F.max(day).alias("last_request_date"),
    ).cache()


def weighted_count(condition):
    return F.sum(F.when(condition, F.col("rides")).otherwise(0))


def summarize(groups):
    rows = groups.groupBy("split").agg(
        F.sum("rides").alias("rides"),
        weighted_count(F.col("label") == 1).alias("delayed_rides"),
        F.sum("bad_rows").alias("bad_rows"),
        F.count("*").alias("feature_label_groups"),
        F.min("first_request_date").alias("first_request_date"),
        F.max("last_request_date").alias("last_request_date"),
    ).collect()
    summary = {row["split"]: row.asDict() for row in rows}
    for split in ("train", "selection", "test"):
        row = summary.get(split)
        if not row or not 0 < row["delayed_rides"] < row["rides"]:
            raise ValueError(f"Both classes are required in the {split} period.")
        if row["bad_rows"]:
            raise ValueError(f"The {split} period has {row['bad_rows']:,} invalid rides.")
    return summary


def scored(model, data):
    return model.transform(data).select(
        "label", "rides", vector_to_array("rawPrediction")[1].alias("score")
    )


def choose_threshold(scores, delays):
    # Count each possible score cutoff on August only. At a cutoff, every
    # ride with a score at least that high is flagged.
    by_score = scores.groupBy("score").agg(
        F.sum("rides").alias("alerts"),
        weighted_count(F.col("label") == 1).alias("true_alerts"),
    )
    running = Window.orderBy(F.col("score").desc()).rowsBetween(
        Window.unboundedPreceding, Window.currentRow
    )
    cutoffs = by_score.withColumn("f1", (
        2 * F.sum("true_alerts").over(running) / (F.lit(delays) + F.sum("alerts").over(running))
    ))
    return cutoffs.orderBy(F.desc("f1"), F.desc("score")).select("score", "f1").first()


def evaluate(scores, threshold):
    actual = F.col("label") == 1
    alerted = F.col("score") >= threshold
    tp, fp, tn, fn = scores.agg(
        weighted_count(actual & alerted), weighted_count(~actual & alerted),
        weighted_count(~actual & ~alerted), weighted_count(actual & ~alerted),
    ).first()
    total = tp + fp + tn + fn
    return {
        "accuracy": (tp + tn) / total,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "roc_auc": auc("areaUnderROC").setWeightCol("rides").setNumBins(0).evaluate(scores),
        "pr_auc": auc("areaUnderPR").setWeightCol("rides").setNumBins(0).evaluate(scores),
        "always_predict_no_delay_accuracy": (tn + fp) / total,
        "true_positives": tp, "false_positives": fp, "true_negatives": tn, "false_negatives": fn,
    }


def run_full_test(spark, args):
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    print("Scanning and auditing every ride in the input Parquet files", flush=True)
    started = perf_counter()
    groups = group_rides(spark, args.path)
    try:
        splits = summarize(groups)
        total = sum(row["rides"] for row in splits.values())
        if args.expected_rows is not None and total != args.expected_rows:
            raise ValueError(f"Expected {args.expected_rows:,} rides but read {total:,}.")
        scan_seconds = perf_counter() - started
        print(f"Audited {total:,} rides. Fitting full-data Logistic Regression.", flush=True)
        train = groups.where(F.col("split") == "train")
        pipeline = make_pipeline(LogisticRegression(
            maxIter=40, regParam=REGULARIZATION, weightCol="rides"
        ))
        started = perf_counter()
        model = pipeline.fit(train)
        fit_seconds = perf_counter() - started
        print("Choosing the alert cutoff on all August rides", flush=True)
        selection = groups.where(F.col("split") == "selection")
        threshold, selection_f1 = choose_threshold(
            scored(model, selection), splits["selection"]["delayed_rides"]
        )
        print("Scoring all September test rides", flush=True)
        test = groups.where(F.col("split") == "test")
        scores = scored(model, test).cache()
        try:
            metrics = evaluate(scores, threshold)
        finally:
            scores.unpersist()
        checked_test_rows = sum(metrics[k] for k in (
            "true_positives", "false_positives", "true_negatives", "false_negatives"
        ))
        if checked_test_rows != splits["test"]["rides"]:
            raise ValueError("The confusion matrix does not account for every test ride.")
        report = {
            "model": "Logistic Regression",
            "regParam": REGULARIZATION,
            "sample_fraction": 1.0,
            "weighting": "Grouped rides with identical features and labels within each split, weighted by ride count.",
            "input_path": args.path,
            "features": FEATURES,
            "spark_version": spark.version,
            "spark_master": spark.sparkContext.master,
            "python_version": platform.python_version(),
            "total_rides": total,
            "splits": splits,
            "scan_and_group_seconds": scan_seconds,
            "fit_seconds": fit_seconds,
            "alert_score_threshold": threshold,
            "august_f1": selection_f1,
            "september_metrics": metrics,
        }
        path = output / "full_test.json"
        path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"Results written to {path.resolve()}", flush=True)
    finally:
        groups.unpersist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="HDFS or local Parquet folder")
    parser.add_argument("--output-dir", default="results-full")
    parser.add_argument("--expected-rows", type=int)
    args = parser.parse_args()
    spark = SparkSession.builder.appName("Pickup Delays Full Data Test").getOrCreate()
    try:
        spark.sparkContext.setLogLevel("WARN")
        run_full_test(spark, args)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
