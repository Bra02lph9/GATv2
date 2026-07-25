from __future__ import annotations

import re
import warnings
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


LOG_CANDIDATES = {
    "dur",
    "sbytes",
    "dbytes",
    "spkts",
    "dpkts",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sintpkt",
    "dintpkt",
    "sjit",
    "djit",
    "tcprtt",
    "synack",
    "ackdat",
    "smean",
    "dmean",
    "smeansz",
    "dmeansz",
    "res_bdy_len",
}


class FlowPreprocessor:
    def __init__(
        self,
        numeric_cols: Iterable[str],
        categorical_cols: Iterable[str],
        max_categories: int,
    ) -> None:
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.max_categories = int(max_categories)

        self.scaler = StandardScaler()

        self.category_maps: dict[str, dict[str, int]] = {}
        self.log_columns: list[str] = []

        self.numeric_medians: pd.Series | None = None

        self.unknown_token = "__UNKNOWN__"
        self.missing_token = "__MISSING__"
        self.rare_token = "__RARE__"

    def __setstate__(self, state: dict[str, Any]) -> None:
        """
        Restore objects saved with an older FlowPreprocessor version.

        Joblib bypasses __init__ while unpickling, so legacy objects may
        not contain recently added attributes.
        """
        self.__dict__.update(state)

        if not hasattr(self, "unknown_token"):
            self.unknown_token = "__UNKNOWN__"

        if not hasattr(self, "missing_token"):
            self.missing_token = "__MISSING__"

        if not hasattr(self, "rare_token"):
            self.rare_token = "__RARE__"

        if not hasattr(self, "category_maps"):
            self.category_maps = {}

        if not hasattr(self, "log_columns"):
            self.log_columns = []

        if not hasattr(self, "numeric_medians"):
            self.numeric_medians = None

        if not hasattr(self, "numeric_cols"):
            self.numeric_cols = []

        if not hasattr(self, "categorical_cols"):
            self.categorical_cols = []

        if not hasattr(self, "max_categories"):
            self.max_categories = 50

    def _ensure_columns(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        result = df.copy()

        missing_numeric = [
            column
            for column in self.numeric_cols
            if column not in result.columns
        ]

        missing_categorical = [
            column
            for column in self.categorical_cols
            if column not in result.columns
        ]

        for column in missing_numeric:
            result[column] = np.nan

        for column in missing_categorical:
            result[column] = self.missing_token

        missing_columns = (
            missing_numeric
            + missing_categorical
        )

        if missing_columns:
            warnings.warn(
                "Missing model features were added with neutral values: "
                + ", ".join(missing_columns),
                RuntimeWarning,
                stacklevel=2,
            )

        return result

    def _numeric_frame(
        self,
        df: pd.DataFrame,
        fit: bool = False,
    ) -> pd.DataFrame:
        df = self._ensure_columns(df)

        numeric_frame = pd.DataFrame(
            index=df.index
        )

        for column in self.numeric_cols:
            values = pd.to_numeric(
                df[column],
                errors="coerce",
            )

            values = values.replace(
                [np.inf, -np.inf],
                np.nan,
            )

            if column in LOG_CANDIDATES:
                values = (
                    np.sign(values)
                    * np.log1p(np.abs(values))
                )

            numeric_frame[column] = values

        if fit:
            self.numeric_medians = (
                numeric_frame
                .median(numeric_only=True)
                .fillna(0.0)
            )

            self.log_columns = [
                column
                for column in self.numeric_cols
                if column in LOG_CANDIDATES
            ]

        if self.numeric_medians is None:
            raise RuntimeError(
                "The preprocessor has not been fitted."
            )

        medians = self.numeric_medians.reindex(
            self.numeric_cols
        ).fillna(0.0)

        numeric_frame = numeric_frame.fillna(
            medians
        )

        return numeric_frame[
            self.numeric_cols
        ]

    def fit(
        self,
        df: pd.DataFrame,
    ) -> "FlowPreprocessor":
        df = self._ensure_columns(df)

        numeric = self._numeric_frame(
            df,
            fit=True,
        )

        self.scaler.fit(numeric)

        self.category_maps = {}

        for column in self.categorical_cols:
            values = (
                df[column]
                .fillna(self.missing_token)
                .astype(str)
                .str.strip()
            )

            values = values.replace(
                "",
                self.missing_token,
            )

            top_categories = (
                values
                .value_counts()
                .head(self.max_categories)
                .index
                .tolist()
            )

            vocabulary = [
                self.unknown_token,
                self.missing_token,
                self.rare_token,
            ]

            vocabulary.extend(
                value
                for value in top_categories
                if value not in vocabulary
            )

            self.category_maps[column] = {
                value: index
                for index, value in enumerate(
                    vocabulary
                )
            }

        return self

    def transform_numeric(
        self,
        df: pd.DataFrame,
    ) -> np.ndarray:
        numeric = self._numeric_frame(
            df,
            fit=False,
        )

        transformed = self.scaler.transform(
            numeric
        )

        transformed = np.nan_to_num(
            transformed,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        return transformed.astype(
            np.float32
        )

    def transform_categorical(
        self,
        df: pd.DataFrame,
    ) -> np.ndarray:
        df = self._ensure_columns(df)

        encoded_columns: list[np.ndarray] = []

        for column in self.categorical_cols:
            if column not in self.category_maps:
                raise RuntimeError(
                    "Missing category mapping for "
                    f"column '{column}'."
                )

            mapping = self.category_maps[column]

            unknown_token = self._find_special_token(
                mapping,
                preferred=self.unknown_token,
                keyword="UNKNOWN",
            )

            missing_token = self._find_special_token(
                mapping,
                preferred=self.missing_token,
                keyword="MISSING",
            )

            rare_token = self._find_special_token(
                mapping,
                preferred=self.rare_token,
                keyword="RARE",
            )

            values = (
                df[column]
                .fillna(missing_token)
                .astype(str)
                .str.strip()
            )

            values = values.replace(
                "",
                missing_token,
            )

            special_tokens = {
                unknown_token,
                missing_token,
                rare_token,
            }

            known_categories = (
                set(mapping)
                - special_tokens
            )

            missing_mask = (
                values == missing_token
            )

            known_mask = values.isin(
                known_categories
            )

            transformed_values = values.copy()

            transformed_values = transformed_values.where(
                known_mask | missing_mask,
                rare_token,
            )

            unknown_index = mapping.get(
                unknown_token,
                0,
            )

            rare_index = mapping.get(
                rare_token,
                unknown_index,
            )

            missing_index = mapping.get(
                missing_token,
                unknown_index,
            )

            encoded = transformed_values.map(
                mapping
            )

            encoded = encoded.fillna(
                rare_index
            )

            encoded.loc[missing_mask] = (
                missing_index
            )

            encoded = encoded.astype(
                np.int64
            )

            encoded_columns.append(
                encoded.to_numpy()
            )

        if not encoded_columns:
            return np.empty(
                (len(df), 0),
                dtype=np.int64,
            )

        return np.column_stack(
            encoded_columns
        ).astype(
            np.int64
        )

    @staticmethod
    def _find_special_token(
        mapping: dict[str, int],
        preferred: str,
        keyword: str,
    ) -> str:
        if preferred in mapping:
            return preferred

        for key in mapping:
            if keyword in str(key).upper():
                return key

        return preferred

    @property
    def category_sizes(
        self,
    ) -> list[int]:
        sizes = []

        for column in self.categorical_cols:
            if column not in self.category_maps:
                raise RuntimeError(
                    "Missing category mapping for "
                    f"column '{column}'."
                )

            sizes.append(
                len(self.category_maps[column])
            )

        return sizes


def normalize_column_name(
    name: str,
) -> str:
    normalized = (
        str(name)
        .strip()
        .lower()
    )

    normalized = re.sub(
        r"[^a-z0-9]+",
        "_",
        normalized,
    ).strip("_")

    aliases = {
        "srcip": "src_ip",
        "src_ip": "src_ip",
        "dstip": "dst_ip",
        "dst_ip": "dst_ip",
        "sport": "src_port",
        "srcport": "src_port",
        "src_port": "src_port",
        "dsport": "dst_port",
        "dstport": "dst_port",
        "dst_port": "dst_port",
        "proto": "protocol",
        "protocol": "protocol",
    }

    return aliases.get(
        normalized,
        normalized,
    )


def clean_inference_flows(
    df: pd.DataFrame,
) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input data must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Input DataFrame is empty."
        )

    result = df.copy()

    result.columns = [
        normalize_column_name(column)
        for column in result.columns
    ]

    if result.columns.duplicated().any():
        duplicated = (
            result.columns[
                result.columns.duplicated()
            ]
            .unique()
            .tolist()
        )

        raise ValueError(
            "Duplicate columns detected after "
            f"normalization: {duplicated}"
        )

    required_columns = {
        "src_ip",
        "dst_ip",
    }

    missing_columns = (
        required_columns
        - set(result.columns)
    )

    if missing_columns:
        raise ValueError(
            "Input CSV is missing required columns: "
            + ", ".join(
                sorted(missing_columns)
            )
        )

    result["src_ip"] = (
        result["src_ip"]
        .astype(str)
        .str.strip()
    )

    result["dst_ip"] = (
        result["dst_ip"]
        .astype(str)
        .str.strip()
    )

    invalid_values = {
        "",
        "nan",
        "none",
        "null",
        "na",
        "n/a",
    }

    valid_mask = (
        ~result["src_ip"]
        .str.lower()
        .isin(invalid_values)
        &
        ~result["dst_ip"]
        .str.lower()
        .isin(invalid_values)
    )

    dropped_rows = int(
        (~valid_mask).sum()
    )

    if dropped_rows:
        warnings.warn(
            f"Dropped {dropped_rows} rows "
            "with invalid IP values.",
            RuntimeWarning,
            stacklevel=2,
        )

    result = result.loc[
        valid_mask
    ].reset_index(
        drop=True
    )

    if result.empty:
        raise ValueError(
            "No valid network flows remain "
            "after IP validation."
        )

    return result
