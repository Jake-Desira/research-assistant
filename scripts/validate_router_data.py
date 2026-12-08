import json

import pyarrow as pa
import pyarrow.parquet as pq

from research_assistant.config import load_config


def main():
    config = load_config("config/config.yaml")
    processed = config["PROCESSED"]

    pin = json.loads((processed / "27_snapshot.json").read_text(encoding="utf-8"))
    if (pin["kaggle_version"], pin["md5"]) != (
        config["KAGGLE_VERSION"], config["SNAPSHOT_MD5"]
    ):
        raise SystemExit("Cached snapshot does not match the configuration.")

    parquet = pq.ParquetFile(processed / "27_arxiv_team.parquet")
    text_columns = ["id", "title", "abstract", "categories"]
    columns = [*text_columns, "v1"]
    schema = parquet.schema_arrow

    missing = set(columns) - set(schema.names)
    if missing:
        raise SystemExit(f"Missing columns: {', '.join(sorted(missing))}")

    for name in text_columns:
        dtype = schema.field(name).type
        if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
            raise SystemExit(f"{name} must be a text column. Found {dtype}.")

    if not pa.types.is_timestamp(schema.field("v1").type):
        raise SystemExit("v1 must be a timestamp column.")

    seen_ids = set()
    for batch in parquet.iter_batches(columns=columns):
        for name in columns:
            if batch.column(name).null_count:
                raise SystemExit(f"{name} contains missing values.")

        ids = batch.column("id").to_pylist()
        unique_ids = set(ids)
        if len(unique_ids) != len(ids) or seen_ids.intersection(unique_ids):
            raise SystemExit("The router data contains duplicate paper IDs.")
        seen_ids.update(unique_ids)

    if not seen_ids:
        raise SystemExit("The router data is empty.")

    print(f"Data validation passed for {len(seen_ids):,} papers.")


if __name__ == "__main__":
    main()