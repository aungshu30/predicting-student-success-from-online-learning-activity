"""
scalability-globalDT.py  (adapted from the Chapter 7 code, scalability-globalDT.py)

Runs the full distributed job once and writes its runtime to a CSV file:
  read the click log -> aggregate per student -> join the 7 tables -> train the MLlib Decision Tree

Usage:
  python code/scalability-globalDT.py <cores> <percentage> <output_csv> [max_depth] [driver_memory]
Example:
  python code/scalability-globalDT.py 4 100 results/speedup.csv 10 4g

Output line: cores,percentage,runtime_total,runtime_fit,rows
  runtime_total = whole job (reading + aggregation + joins + training)
  runtime_fit   = training only (like the textbook global script)
"""
import os
import sys
import time

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import build_features, FEATURES, LABEL  # noqa: E402


def main(argv):
    cores = int(argv[0])
    percentage = int(argv[1])
    filename = argv[2]
    max_depth = int(argv[3]) if len(argv) > 3 else 10
    memory = argv[4] if len(argv) > 4 else "4g"

    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_dir, "data")
    vle_file = "studentVle.csv" if percentage == 100 else f"studentVle-{percentage}.csv"

    from pyspark.sql import SparkSession
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.classification import DecisionTreeClassifier

    spark = (
        SparkSession.builder.master(f"local[{cores}]")
        .appName(f"Global DT with {cores} cores, {percentage}% data")
        .config("spark.driver.memory", memory)
        .config("spark.sql.shuffle.partitions", str(cores * 4))
        .config("spark.default.parallelism", str(cores))
        .config("spark.sql.files.maxPartitionBytes", "32m")  # more input splits, so all cores get work
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    start = time.time()

    df = build_features(spark, data_dir, vle_file).repartition(cores).cache()
    rows = df.count()  # forces reading + aggregation + joins

    fit_start = time.time()
    assembler = VectorAssembler(inputCols=FEATURES, outputCol="features")
    dt = DecisionTreeClassifier(labelCol=LABEL, featuresCol="features",
                                maxDepth=max_depth, seed=42)
    Pipeline(stages=[assembler, dt]).fit(df)
    end = time.time()

    total, fit = end - start, end - fit_start
    print(f"cores={cores} pct={percentage} rows={rows} total={total:.2f}s fit={fit:.2f}s")

    with open(filename, "a") as f:
        print(f"{cores},{percentage},{total},{fit},{rows}", file=f)

    spark.stop()


if __name__ == "__main__":
    main(sys.argv[1:])
