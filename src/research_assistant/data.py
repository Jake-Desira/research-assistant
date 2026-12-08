import json
import zipfile
from pathlib import Path

import pandas as pd

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import hashlib
import time

V_FMT = "%a, %d %b %Y %H:%M:%S %Z"

ALIASES = {
    "eess.SY": "cs.SY",
    "math.IT": "cs.IT",
    "stat.TH": "math.ST",
    "cs.NA": "math.NA",
    "math-ph": "math.MP",
    "q-fin.EC": "econ.GN",
}

CENSUS_COLS = [
    "id",
    "categories",
    "n_versions",
    "v1",
    "vlast",
    "update_date",
    "license",
    "has_doi",
    "has_jref",
    "n_authors",
]

TEAM_COLS = [
    "id",
    "title",
    "abstract",
    "categories",
    "surnames",
    "forenames",
    "versions",
    "update_date",
    "license",
    "has_doi",
    "has_jref",
]

def build_caches(config):
    '''One streaming pass over the 5.6 GB file: a census of every paper (no text) and the team sample with text.'''
    processed = config["PROCESSED"]
    processed.mkdir(parents=True, exist_ok=True)

    census_path = processed / "27_arxiv_census.parquet"
    team_path = processed / "27_arxiv_team.parquet"
    pin_path = processed / "27_snapshot.json"

    t0, md5, n, newest = time.time(), hashlib.md5(), 0, ""
    team_set, first_year = set(config["TEAM_CATS"]), config["SAMPLE_START"].year
    cen, tm, w_cen, w_tm = [], [], None, None
    with open_snapshot(config) as fh:
        for line in fh:
            md5.update(line)
            n += 1
            r = json.loads(line)
            vs, cats, ap = r["versions"], r["categories"], r.get("authors_parsed") or []
            newest = max(newest, r["update_date"])
            cen.append((r["id"], cats, len(vs), vs[0]["created"], vs[-1]["created"], r["update_date"], r.get("license"),
                        bool(r.get("doi")), bool(r.get("journal-ref")), len(ap)))
            if team_set.intersection(cats.split()) and int(vs[0]["created"].split()[3]) >= first_year:
                # governance on load: submitter, comments, report-no and the raw author string are never kept;
                # parsed surnames and forenames are kept for the knowledge base only and are never printed
                tm.append((r["id"], " ".join(r["title"].split()), " ".join(r["abstract"].split()), cats,
                           "|".join(a[0] for a in ap), "|".join(a[1] for a in ap), [v["created"] for v in vs],
                           r["update_date"], r.get("license"), bool(r.get("doi")), bool(r.get("journal-ref"))))
            if len(cen) >= 200_000:
                w_cen = _flush(cen, CENSUS_COLS, w_cen, census_path, config)
            if len(tm) >= 50_000:
                w_tm = _flush(tm, TEAM_COLS, w_tm, team_path, config)
    w_cen = _flush(cen, CENSUS_COLS, w_cen, census_path, config)
    w_tm = _flush(tm, TEAM_COLS, w_tm, team_path, config)
    w_cen.close()
    w_tm.close()
    json.dump({"kaggle_version": config["KAGGLE_VERSION"], "md5": md5.hexdigest(), "lines": n, "newest_update_date": newest,
               "built": time.strftime("%Y-%m-%d"), "seconds": round(time.time() - t0)}, open(pin_path, "w"), indent=1)
    print(f"streamed {n:,} records in {time.time()-t0:.0f}s")

def _flush(rows, cols, writer, path, config):
    '''Write one chunk of records to a Parquet file; returns the open writer.'''
    df = pd.DataFrame.from_records(rows, columns=cols)
    rows.clear()
    def to_ts(s):
        return pd.to_datetime(s, format=V_FMT, utc=True).dt.tz_localize(None).astype("datetime64[s]")

    for c in ("v1", "vlast"):
        if c in df:
            df[c] = to_ts(df[c])
    df["update_date"] = pd.to_datetime(df.update_date).astype("datetime64[s]")
    if "versions" in df:                    # team table: version timestamps as a list column, plus v1 for filtering
        lens = df.versions.map(len).to_numpy()
        flat = to_ts(pd.Series(np.concatenate(df.versions.to_numpy()))).to_numpy()
        starts = np.r_[0, lens.cumsum()]
        df = df.drop(columns="versions").assign(v1=flat[starts[:-1]])
        table = pa.Table.from_pandas(df, preserve_index=False)
        table = table.append_column("versions", pa.ListArray.from_arrays(pa.array(starts.astype("int32")), pa.array(flat)))
        table = table.filter(pa.array((df.v1 >= config["SAMPLE_START"]).to_numpy()))
    else:
        table = pa.Table.from_pandas(df, preserve_index=False)
    writer = writer or pq.ParquetWriter(path, table.schema, compression="zstd")
    writer.write_table(table)
    return writer

def get_raw(filename: str, config) -> Path:
    '''Find the raw file locally, otherwise download the pinned version.'''
    local = config["RAW"] / filename
    if local.exists():
        return local
    import kagglehub
    return Path(kagglehub.dataset_download(f"{config["KAGGLE_HANDLE"]}/versions/{config["KAGGLE_VERSION"]}", path=filename))


def open_snapshot(config):
    '''The snapshot as a stream of JSON lines. A zip saved from the Kaggle page is read member-wise, never extracted.'''
    zipped = config["RAW"] / "arxiv.zip"
    if zipped.exists():
        return zipfile.ZipFile(zipped).open(config["SNAPSHOT_FILE"])
    return open(get_raw(config["SNAPSHOT_FILE"], config), "rb")


def load_cached_data(config):
    """Load snapshot information and the team's cached metadata."""
    processed = config["PROCESSED"]

    pin_path = processed / "27_snapshot.json"
    team_path = processed / "27_arxiv_team.parquet"

    with pin_path.open(encoding="utf-8") as file:
        pin = json.load(file)

    # Match Section 1: leave title and abstract on disk for now.
    columns = [
        name
        for name in TEAM_COLS + ["v1"]
        if name not in ("title", "abstract")
    ]

    team = pd.read_parquet(team_path, columns=columns)

    return team, pin

def prepare_router_data(team, config):
    """Prepare the notebook's labels, seeded sample and forward splits."""
    team = team.copy()

    categories = team["categories"].str.split()

    team["labels"] = categories.map(
        lambda values: sorted({ALIASES.get(c, c) for c in values})
    )
    team["primary"] = categories.str[0].map(
        lambda category: ALIASES.get(category, category)
    )

    def period_of(dates):
        return np.select(
            [
                dates < config["TRAIN_END"],
                dates < config["VALID_END"],
                dates < config["TEST_END"],
            ],
            ["train", "valid", "test"],
            default="stream",
        )

    train_rows = np.flatnonzero(
        period_of(team["v1"].to_numpy()) == "train"
    )

    # Choose labels using the entire training year, before sampling.
    label_counts = pd.Series([
        category
        for labels in team["labels"].iloc[train_rows]
        for category in labels
    ]).value_counts()

    labels = label_counts.index[:config["N_LABELS"]].tolist()

    rng = np.random.default_rng(config["SEED"])
    sampled_rows = rng.choice(
        train_rows,
        config["N_TRAIN"],
        replace=False,
    )

    keep_mask = np.ones(len(team), dtype=bool)
    keep_mask[np.setdiff1d(train_rows, sampled_rows)] = False

    team = team[keep_mask].reset_index(drop=True)
    period = period_of(team["v1"].to_numpy())

    splits = {
        name: np.flatnonzero(period == name)
        for name in ("train", "valid", "test", "stream")
    }

    targets = np.array([
        [category in set(paper_labels) for category in labels]
        for paper_labels in team["labels"]
    ], dtype=np.int8)

    return {
        "team": team,
        "labels": labels,
        "targets": targets,
        "keep_mask": keep_mask,
        "splits": splits,
    }

def text_column(column, mask, config, batch=20_000):
    '''Stream one text column from the Parquet cache, yielding the rows in `mask`: the text is never held whole.'''
    team_path = config["PROCESSED"] / "27_arxiv_team.parquet"
    at = 0
    for b in pq.ParquetFile(team_path).iter_batches(batch_size=batch, columns=[column]):
        values = b.column(0).to_pylist()
        m = mask[at:at + len(values)]
        at += len(values)
        yield from (v for v, k in zip(values, m) if k)


def load_data(config):
    """Build missing caches, then load the team's metadata."""
    processed = config["PROCESSED"]

    cache_files = [
        processed / "27_arxiv_census.parquet",
        processed / "27_arxiv_team.parquet",
        processed / "27_snapshot.json",
    ]

    if not all(path.exists() for path in cache_files):
        build_caches(config)

    return load_cached_data(config)