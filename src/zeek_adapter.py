from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_zeek_json_log(
    path: str | Path,
) -> pd.DataFrame:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Zeek log not found: {path}"
        )

    records = []

    with path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as handle:
        for line in handle:
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    return pd.DataFrame(records)


def zeek_to_model_features(
    zeek_df: pd.DataFrame,
) -> pd.DataFrame:
    if zeek_df.empty:
        return pd.DataFrame()

    result = pd.DataFrame(
        index=zeek_df.index
    )

    mappings = {
        "id.orig_h": "src_ip",
        "id.resp_h": "dst_ip",
        "id.orig_p": "src_port",
        "id.resp_p": "dst_port",
        "proto": "protocol",
        "service": "service",
        "duration": "dur",
        "orig_bytes": "sbytes",
        "resp_bytes": "dbytes",
        "orig_pkts": "spkts",
        "resp_pkts": "dpkts",
        "conn_state": "state",
    }

    for zeek_column, model_column in mappings.items():
        if zeek_column in zeek_df.columns:
            result[model_column] = zeek_df[
                zeek_column
            ]

    numeric_defaults = {
        "src_port": 0,
        "dst_port": 0,
        "dur": 0.0,
        "sbytes": 0.0,
        "dbytes": 0.0,
        "spkts": 0.0,
        "dpkts": 0.0,
    }

    for column, default in numeric_defaults.items():
        if column not in result.columns:
            result[column] = default

        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        ).fillna(default)

    if "service" not in result.columns:
        result["service"] = "__MISSING__"

    if "state" not in result.columns:
        result["state"] = "__MISSING__"

    if "protocol" not in result.columns:
        result["protocol"] = "__MISSING__"

    result["smeansz"] = (
        result["sbytes"]
        / result["spkts"].replace(0, np.nan)
    ).fillna(0.0)

    result["dmeansz"] = (
        result["dbytes"]
        / result["dpkts"].replace(0, np.nan)
    ).fillna(0.0)

    result["res_bdy_len"] = 0.0

    return result
