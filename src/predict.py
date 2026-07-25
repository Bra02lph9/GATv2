from __future__ import annotations

import __main__
import os
import pathlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import sys

import joblib
import numpy as np
import pandas as pd
import torch

from .graph_builder import build_graph_window
from .model import GATv2FlowClassifier
from .preprocessing import FlowPreprocessor, clean_inference_flows


@dataclass
class DeploymentArtifacts:
    checkpoint: dict[str, Any]
    preprocessor: FlowPreprocessor
    message_scaler: Any
    node_scaler: Any
    model: GATv2FlowClassifier
    device: torch.device


def _config_value(
    config: dict[str, Any],
    name: str,
    default: Any,
) -> Any:
    if isinstance(config, dict):
        return config.get(name, default)

    return default


def _resolve_device(device: str | None = None) -> torch.device:
    if device is None or device == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    requested_device = torch.device(device)

    if requested_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but no compatible GPU is available. "
            "Use --device cpu or install a CUDA-compatible PyTorch version."
        )

    return requested_device


def _load_torch_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    original_posix_path = pathlib.PosixPath

    try:
        if os.name == "nt":
            pathlib.PosixPath = pathlib.WindowsPath

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )

    except pathlib.UnsupportedOperation as error:
        raise RuntimeError(
            "The checkpoint contains Linux PosixPath objects that could "
            "not be converted on Windows."
        ) from error

    except Exception as error:
        raise RuntimeError(
            f"Unable to load the checkpoint: {checkpoint_path}\n"
            f"Original error: {error}"
        ) from error

    finally:
        pathlib.PosixPath = original_posix_path

    if not isinstance(checkpoint, dict):
        raise TypeError(
            "The checkpoint must be a dictionary, but received "
            f"{type(checkpoint).__name__}."
        )

    return checkpoint


def _register_legacy_pickle_classes() -> None:
    main_module = sys.modules.get("__main__")

    if main_module is not None:
        setattr(
            main_module,
            "FlowPreprocessor",
            FlowPreprocessor,
        )

    setattr(
        __main__,
        "FlowPreprocessor",
        FlowPreprocessor,
    )
    mp_main_module = sys.modules.get("__mp_main__")

    if mp_main_module is not None:
        setattr(
            mp_main_module,
            "FlowPreprocessor",
            FlowPreprocessor,
        )


def _load_joblib_artifact(
    path: Path,
    artifact_name: str,
) -> Any:
    original_posix_path = pathlib.PosixPath

    _register_legacy_pickle_classes()

    try:
        if os.name == "nt":
            pathlib.PosixPath = pathlib.WindowsPath

        artifact = joblib.load(path)

    except AttributeError as error:
        raise RuntimeError(
            f"Unable to load {artifact_name}: {path}\n"
            "The artifact references a class saved in the Kaggle "
            "`__main__` namespace.\n"
            f"Original error: {error}"
        ) from error

    except Exception as error:
        raise RuntimeError(
            f"Unable to load {artifact_name}: {path}\n"
            f"Original error: {error}"
        ) from error

    finally:
        pathlib.PosixPath = original_posix_path

    return artifact


def _validate_checkpoint(checkpoint: dict[str, Any]) -> None:
    required_keys = {
        "model_state_dict",
        "node_input_dim",
        "message_edge_dim",
        "numeric_dim",
        "category_sizes",
    }

    missing_keys = required_keys - set(checkpoint)

    if missing_keys:
        raise KeyError(
            "The model checkpoint is incomplete. Missing keys: "
            f"{sorted(missing_keys)}"
        )


def load_artifacts(
    artifact_dir: str | Path,
    device: str | None = None,
) -> DeploymentArtifacts:
    artifact_dir = Path(artifact_dir).expanduser().resolve()

    required_files = {
        "checkpoint": artifact_dir / "gatv2_flow_classifier.pt",
        "preprocessor": artifact_dir / "flow_preprocessor.joblib",
        "message_scaler": artifact_dir / "message_edge_scaler.joblib",
        "node_scaler": artifact_dir / "node_scaler.joblib",
    }

    missing_files = [
        path.name
        for path in required_files.values()
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Missing deployment artifacts in "
            f"{artifact_dir}:\n- "
            + "\n- ".join(missing_files)
            + "\nCopy all required files from the Kaggle output folder."
        )

    resolved_device = _resolve_device(device)

    print(f"Loading artifacts from: {artifact_dir}")
    print(f"Inference device: {resolved_device}")

    checkpoint = _load_torch_checkpoint(
        required_files["checkpoint"],
        resolved_device,
    )

    _validate_checkpoint(checkpoint)

    _register_legacy_pickle_classes()

    preprocessor = _load_joblib_artifact(
        required_files["preprocessor"],
        "flow preprocessor",
    )

    legacy_preprocessor_defaults = {
        "unknown_token": "__UNKNOWN__",
        "missing_token": "__MISSING__",
        "rare_token": "__RARE__",
    }

    for attribute_name, default_value in legacy_preprocessor_defaults.items():
        if not hasattr(preprocessor, attribute_name):
            setattr(
                preprocessor,
                attribute_name,
                default_value,
            )

            print(
                "Legacy preprocessor attribute restored: "
                f"{attribute_name}={default_value}"
            )

    message_scaler = _load_joblib_artifact(
        required_files["message_scaler"],
        "message-edge scaler",
    )

    node_scaler = _load_joblib_artifact(
        required_files["node_scaler"],
        "node scaler",
    )

    config = checkpoint.get("config", {})

    model = GATv2FlowClassifier(
        node_input_dim=int(checkpoint["node_input_dim"]),
        message_edge_dim=int(checkpoint["message_edge_dim"]),
        numeric_dim=int(checkpoint["numeric_dim"]),
        category_sizes=[
            int(value)
            for value in checkpoint["category_sizes"]
        ],
        hidden_dim=int(
            _config_value(
                config,
                "hidden_dim",
                96,
            )
        ),
        heads=int(
            _config_value(
                config,
                "heads",
                4,
            )
        ),
        category_embedding_dim=int(
            _config_value(
                config,
                "categorical_embedding_dim",
                12,
            )
        ),
        dropout=float(
            _config_value(
                config,
                "dropout",
                0.25,
            )
        ),
    )

    try:
        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

    except RuntimeError as error:
        raise RuntimeError(
            "The saved weights do not match the architecture defined "
            "in src/model.py. Make sure model.py contains exactly the "
            "same GATv2FlowClassifier architecture used during training.\n"
            f"Original error: {error}"
        ) from error

    model.to(resolved_device)
    model.eval()

    print("Artifacts loaded successfully.")
    print(
        "Decision threshold:",
        float(checkpoint.get("threshold", 0.5)),
    )

    return DeploymentArtifacts(
        checkpoint=checkpoint,
        preprocessor=preprocessor,
        message_scaler=message_scaler,
        node_scaler=node_scaler,
        model=model,
        device=resolved_device,
    )


def _validate_batch_size(batch_size: int) -> None:
    if batch_size <= 0:
        raise ValueError(
            f"batch_size must be greater than zero, received {batch_size}."
        )


def _validate_transformed_features(
    numeric: np.ndarray,
    categorical: np.ndarray,
    flow_count: int,
    checkpoint: dict[str, Any],
) -> None:
    if numeric.ndim != 2:
        raise ValueError(
            f"Numeric features must be two-dimensional, received {numeric.shape}."
        )

    if categorical.ndim != 2:
        raise ValueError(
            "Categorical features must be two-dimensional, "
            f"received {categorical.shape}."
        )

    if numeric.shape[0] != flow_count:
        raise ValueError(
            "Numeric feature row count does not match the number of flows."
        )

    if categorical.shape[0] != flow_count:
        raise ValueError(
            "Categorical feature row count does not match the number of flows."
        )

    expected_numeric_dim = int(checkpoint["numeric_dim"])

    if numeric.shape[1] != expected_numeric_dim:
        raise ValueError(
            "Numeric feature dimension mismatch.\n"
            f"Expected: {expected_numeric_dim}\n"
            f"Received: {numeric.shape[1]}\n"
            "Make sure the flow_preprocessor.joblib file belongs to "
            "the same model checkpoint."
        )

    expected_category_count = len(checkpoint["category_sizes"])

    if categorical.shape[1] != expected_category_count:
        raise ValueError(
            "Categorical feature dimension mismatch.\n"
            f"Expected: {expected_category_count}\n"
            f"Received: {categorical.shape[1]}"
        )

    if not np.isfinite(numeric).all():
        raise ValueError(
            "Numeric features contain NaN or infinite values after preprocessing."
        )


def _assign_severity(
    probabilities: np.ndarray,
    threshold: float,
) -> np.ndarray:
    severity = np.full(
        probabilities.shape,
        "none",
        dtype=object,
    )

    attack_mask = probabilities >= threshold

    severity[
        attack_mask
        & (probabilities < 0.85)
    ] = "medium"

    severity[
        probabilities >= 0.85
    ] = "high"

    severity[
        probabilities >= 0.97
    ] = "critical"

    return severity


@torch.inference_mode()
def predict_flows(
    input_df: pd.DataFrame,
    artifacts: DeploymentArtifacts,
    batch_size: int = 65_536,
    threshold: float | None = None,
) -> pd.DataFrame:
    _validate_batch_size(batch_size)

    if input_df.empty:
        raise ValueError(
            "The input DataFrame is empty. At least one network flow is required."
        )

    flows = clean_inference_flows(input_df)

    if flows.empty:
        raise ValueError(
            "No valid network flows remain after cleaning."
        )

    required_identity_columns = {
        "src_ip",
        "dst_ip",
    }

    missing_identity_columns = (
        required_identity_columns - set(flows.columns)
    )

    if missing_identity_columns:
        raise KeyError(
            "Missing mandatory network identity columns: "
            f"{sorted(missing_identity_columns)}"
        )

    print(f"Valid network flows: {len(flows):,}")

    graph = build_graph_window(
        flows,
        artifacts.checkpoint,
        artifacts.message_scaler,
        artifacts.node_scaler,
    )

    numeric = artifacts.preprocessor.transform_numeric(
        flows
    )

    categorical = artifacts.preprocessor.transform_categorical(
        flows
    )

    numeric = np.asarray(
        numeric,
        dtype=np.float32,
    )

    categorical = np.asarray(
        categorical,
        dtype=np.int64,
    )

    _validate_transformed_features(
        numeric,
        categorical,
        len(flows),
        artifacts.checkpoint,
    )

    device = artifacts.device

    node_x = graph.node_features.to(
        device=device,
        dtype=torch.float32,
        non_blocking=True,
    )

    message_edge_index = graph.message_edge_index.to(
        device=device,
        dtype=torch.long,
        non_blocking=True,
    )

    message_edge_attr = graph.message_edge_attr.to(
        device=device,
        dtype=torch.float32,
        non_blocking=True,
    )

    flow_edge_index = graph.flow_edge_index.to(
        device=device,
        dtype=torch.long,
        non_blocking=True,
    )

    numeric_tensor = torch.from_numpy(
        numeric
    ).to(
        device=device,
        dtype=torch.float32,
        non_blocking=True,
    )

    categorical_tensor = torch.from_numpy(
        categorical
    ).to(
        device=device,
        dtype=torch.long,
        non_blocking=True,
    )

    if flow_edge_index.shape[1] != len(flows):
        raise ValueError(
            "The graph flow-edge count does not match the number of input flows."
        )

    z = artifacts.model.encode(
        node_x,
        message_edge_index,
        message_edge_attr,
    )

    probability_batches: list[np.ndarray] = []
    edge_count = int(flow_edge_index.shape[1])

    for start in range(0, edge_count, batch_size):
        end = min(
            start + batch_size,
            edge_count,
        )

        logits = artifacts.model.decode(
            z,
            flow_edge_index[:, start:end],
            numeric_tensor[start:end],
            categorical_tensor[start:end],
        )

        batch_probabilities = (
            torch.sigmoid(logits)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        probability_batches.append(
            batch_probabilities
        )

    if not probability_batches:
        raise RuntimeError(
            "The prediction loop produced no probabilities."
        )

    attack_probability = np.concatenate(
        probability_batches,
        axis=0,
    )

    if len(attack_probability) != len(flows):
        raise RuntimeError(
            "Prediction count does not match the number of flows."
        )

    checkpoint_threshold = float(
        artifacts.checkpoint.get(
            "threshold",
            0.5,
        )
    )

    selected_threshold = (
        checkpoint_threshold
        if threshold is None
        else float(threshold)
    )

    if not 0.0 <= selected_threshold <= 1.0:
        raise ValueError(
            "The decision threshold must be between 0 and 1, "
            f"received {selected_threshold}."
        )

    predictions = (
        attack_probability >= selected_threshold
    ).astype(np.int8)

    output = flows.copy()

    output["attack_probability"] = attack_probability
    output["prediction"] = predictions
    output["decision"] = np.where(
        predictions == 1,
        "Attack",
        "Normal",
    )

    output["threshold"] = selected_threshold

    output["severity"] = _assign_severity(
        attack_probability,
        selected_threshold,
    )

    attack_count = int(predictions.sum())

    print(
        f"Predictions completed: {len(output):,} flows, "
        f"{attack_count:,} alerts, "
        f"threshold={selected_threshold:.4f}"
    )

    return output


def run_file_prediction(
    input_path: str | Path,
    output_path: str | Path,
    artifact_dir: str | Path,
    batch_size: int = 65_536,
    threshold: float | None = None,
    device: str | None = None,
) -> pd.DataFrame:
    input_path = Path(
        input_path
    ).expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}"
        )

    if not input_path.is_file():
        raise ValueError(
            f"The input path is not a file: {input_path}"
        )

    try:
        flows = pd.read_csv(
            input_path,
            low_memory=False,
        )

    except UnicodeDecodeError:
        flows = pd.read_csv(
            input_path,
            low_memory=False,
            encoding="cp1252",
        )

    except pd.errors.EmptyDataError as error:
        raise ValueError(
            f"The input CSV is empty: {input_path}"
        ) from error

    artifacts = load_artifacts(
        artifact_dir,
        device=device,
    )

    predictions = predict_flows(
        flows,
        artifacts,
        batch_size=batch_size,
        threshold=threshold,
    )

    output_path = Path(
        output_path
    ).expanduser().resolve()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions.to_csv(
        output_path,
        index=False,
    )

    print(f"Predictions saved to: {output_path}")

    return predictions
