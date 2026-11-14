import os
from pathlib import Path

import pandas as pd
import yaml




def load_config(config_path="config/config.yaml"):
    """Read settings and convert dates and paths for Python."""
    config_path = Path(config_path).resolve()

    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # Restore the date types used by the original notebook.
    for name in (
        "SAMPLE_START",
        "TRAIN_END",
        "VALID_END",
        "TEST_END",
        "INDEX_START",
    ):
        config[name] = pd.Timestamp(config[name])

    for name in ("GOLD_MONTH", "DEV_MONTH"):
        config[name] = pd.Period(config[name], freq="M")

    # Allow the same data-directory override as the notebook.
    data_dir = Path(
        os.environ.get("DATASETS_TASKS_DATA", config["DATA_DIR"])
    )

    if not data_dir.is_absolute():
        data_dir = config_path.parent.parent / data_dir

    config["DATA_DIR"] = data_dir
    config["RAW"] = data_dir / "raw" / "arxiv"
    config["PROCESSED"] = data_dir / "processed"

    return config