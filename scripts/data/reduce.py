"""Reduce the CIC-IoT 2023 dataset to a smaller and equitative dataset.
(Requires Java 17+)
"""

import glob
import sys
import argparse
import shutil
from pathlib import Path
from typing import List, Optional

from .data import LABEL_MAPPING
from ..configs.utils import ensure_dir, get_logger

log = get_logger()
BENIGN = "BenignTraffic"


def get_spark(master: str = "local[*]", driver_memory: str = "4g", shuffle_partitions: int = 64):
    from pyspark.sql import SparkSession

    return (SparkSession.builder.appName("reduce-dataset").master(master)
            .config("spark.driver.memory", driver_memory)
            .config("spark.sql.files.maxPartitionBytes", "256MB")
            .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
            .config("spark.ui.showConsoleProgress", "false")
            .getOrCreate())


def sample_per_label(df, label_col: str, samples_per_type: int, benign_samples: int, seed: int):
    """Keep ''min(n, cap)'' uniformly random rows of every attack type; benign is kept whole by default."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    label = F.col(label_col)

    def capped(frame, cap: int):
        w = Window.partitionBy(label_col).orderBy(F.rand(seed))
        return frame.withColumn("_rank", F.row_number().over(w)).filter(F.col("_rank") <= cap).drop("_rank")

    attacks = capped(df.filter(label != BENIGN), samples_per_type)
    benign = df.filter(label == BENIGN)
    benign = capped(benign, benign_samples)
    return attacks.unionByName(benign)


def reduce_dataset(input_glob: str, output: Path, samples_per_type: int = 37000, benign_samples: int = 1098195,
                   seed: int = 42, label_col: str = "label", infer_schema: bool = False, master: str = "local[*]", 
                   driver_memory: str = "4g", shuffle_partitions: int = 64) -> dict:
    """Run the reduction and write ''output''. Returns ''{label: rows kept}''."""
    from pyspark.sql import functions as F

    output = Path(output).resolve()
    ensure_dir(output.parent)
    tmp = output.with_name(output.name + ".spark_tmp")
    shutil.rmtree(tmp, ignore_errors=True)

    spark = get_spark(master, driver_memory, shuffle_partitions)
    try:
        df = spark.read.option("header", True).option("inferSchema", infer_schema).csv(input_glob)
        if label_col not in df.columns: raise KeyError(f"Column {label_col!r} not found; columns are {df.columns[:8]}...")

        label = F.col(label_col)
        counts = {r[label_col]: r["n"] for r in df.groupBy(label_col).agg(F.count("*").alias("n")).collect()}
        unknown = sorted(str(k) for k in counts if k not in LABEL_MAPPING)
        if unknown: log.warning("Rows with labels outside LABEL_MAPPING are dropped: %s", unknown)
        missing = sorted(set(LABEL_MAPPING) - set(counts))
        if missing: log.warning("Labels absent from the input: %s", missing)
        log.info("Input: %d rows, %d labels", sum(counts.values()), len(counts))

        reduced = sample_per_label(df.filter(label.isin(list(LABEL_MAPPING))), label_col, samples_per_type, benign_samples, seed)
        reduced.coalesce(1).write.csv(tmp.as_uri(), header=True, mode="overwrite")

        parts = sorted(tmp.glob("part-*.csv"))
        if len(parts) != 1: raise RuntimeError(f"Expected one part file in {tmp}, found {len(parts)}")
        output.unlink(missing_ok=True)
        shutil.move(str(parts[0]), str(output))
        shutil.rmtree(tmp, ignore_errors=True)

        kept_rows = (spark.read.option("header", True).csv(output.as_uri()).groupBy(label_col).agg(F.count("*").alias("n")).collect())
        return {r[label_col]: r["n"] for r in kept_rows}
    finally:
        spark.stop()


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="Path/glob of the raw CIC-IoT 2023 CSVs, e.g. 'CICIoT2023/*.csv'")
    p.add_argument("--output", default="datasets/EquitativeDataset.csv")
    p.add_argument("--samples-per-type", type=int, default=37000)
    p.add_argument("--benign-samples", type=int, default=1098195, help="Default: keep approx. 1M benign flows")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--label-col", default="label")
    p.add_argument("--infer-schema", action="store_true", help="Let Spark infer column types (extra full pass)")
    p.add_argument("--master", default="local[*]")
    p.add_argument("--driver-memory", default="4g", help="Spark driver memory (in local mode: all of it)")
    p.add_argument("--shuffle-partitions", type=int, default=64)
    a = p.parse_args(argv)

    if not glob.glob(a.input):
        log.warning("Input dataset not found: %s\n"
                    "Please download the CIC-IoT 2023 dataset from the official website: https://www.unb.ca/cic/datasets/iotdataset-2023.html\n"
                    "Extract the CSV files and provide their path using --input.", a.input)
        sys.exit(1)

    kept = reduce_dataset(a.input, Path(a.output), a.samples_per_type, a.benign_samples, a.seed, a.label_col,
                          a.infer_schema, a.master, a.driver_memory, a.shuffle_partitions)
    per_cat: dict = {}
    for lab, n in kept.items(): per_cat[LABEL_MAPPING[lab]] = per_cat.get(LABEL_MAPPING[lab], 0) + n
    order = lambda d: dict(sorted(d.items(), key=lambda kv: -kv[1]))
    log.info("Wrote %s with %d rows", a.output, sum(kept.values()))
    log.info("Per category: %s", order(per_cat))
    log.info("Per type: %s", order(kept))


if __name__ == "__main__":
    main()