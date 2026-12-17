"""Writing pipeline artifacts to disk, safely.

Where it sits: every stage that saves an artifact calls this module. Data prep saves the
raw subset and clean sales with `write_parquet`, and forecasting saves its forecast the
same way and its fitted models with `write_bytes`. Optimization saves its flows with
`write_parquet` and the network and plan summary, as JSON, with `write_bytes`, and
emissions saves its estimate the same way. The trade-off step saves its table with
`write_parquet` and its chart, a PNG, with `write_bytes`. In: a DataFrame or bytes, and
a target path from `config.ArtifactPaths`. Out: a file at that path.

Why Parquet and not CSV: Parquet stores each column's type, so dates come back as dates
and strings as strings, with no parsing rules for the reader to repeat. It is columnar
and compressed, so files are small and a reader can load just the columns it needs.

Why atomic writes: the API and later stages read these files while the pipeline may be
rewriting them. Writing in place would let a reader, or a rerun after a crash, see a
half-written file. Instead we write a temporary file next to the target and rename it
into place. The rename is atomic, so the path always holds either the old complete file
or the new complete file, and rerunning a stage is always safe. This covers the process
dying mid-write, the common failure. It skips fsync, so it promises nothing across a
power cut. Rerunning the stage rebuilds the file.
"""

import os
import uuid
from pathlib import Path

import pandas as pd


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    # index=False: the row index carries no meaning here, so storing it would only
    # add a column every reader has to drop. Building the file in memory first is fine
    # at this project's sizes: the largest Parquet file, clean sales, is 85 KB.
    write_bytes(df.to_parquet(index=False), path)


def write_bytes(data: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Same directory as the target: os.replace is only atomic within one filesystem.
    # A unique name, so two runs writing at once never share a temp file. The dot prefix
    # and .tmp suffix mark it as scratch if a hard kill leaves one behind. Not
    # tempfile.mkstemp: its files are owner-only, and the rename would keep that mode,
    # so a server running as another user could not read the artifact.
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
