from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler


@dataclass
class GraphWindow:
    node_features: torch.Tensor
    message_edge_index: torch.Tensor
    message_edge_attr: torch.Tensor
    flow_edge_index: torch.Tensor
    ip_to_id: dict[str, int]


def safe_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.zeros(len(df), dtype=np.float64), index=df.index)
    return (
        pd.to_numeric(df[column], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )


def _infer_graph_columns(checkpoint: dict) -> list[str]:
    config = checkpoint.get("config", {})
    configured = config.get("graph_numeric_columns", [])
    if configured:
        return list(configured)

    bases: list[str] = []
    for feature in checkpoint.get("message_feature_columns", []):
        if feature == "flow_count_log":
            continue
        for suffix in ("_mean", "_std"):
            if feature.endswith(suffix):
                base = feature[: -len(suffix)]
                if base not in bases:
                    bases.append(base)
    return bases


def build_graph_window(
    flows: pd.DataFrame,
    checkpoint: dict,
    message_scaler: StandardScaler,
    node_scaler: StandardScaler,
) -> GraphWindow:
    if flows.empty:
        raise ValueError("The inference window contains no valid flows.")

    all_ips = pd.Index(
        pd.unique(pd.concat([flows["src_ip"], flows["dst_ip"]], ignore_index=True))
    )
    ip_to_id = {ip: index for index, ip in enumerate(all_ips)}
    node_count = len(ip_to_id)

    src_ids = flows["src_ip"].map(ip_to_id).to_numpy(np.int64)
    dst_ids = flows["dst_ip"].map(ip_to_id).to_numpy(np.int64)
    flow_edge_index = np.vstack([src_ids, dst_ids])

    graph_columns = _infer_graph_columns(checkpoint)
    aggregate_source = flows[["src_ip", "dst_ip"]].copy()
    for column in graph_columns:
        values = safe_numeric(flows, column)
        aggregate_source[column] = np.sign(values) * np.log1p(np.abs(values))

    if graph_columns:
        spec = {column: ["mean", "std"] for column in graph_columns}
        graph_edges = aggregate_source.groupby(
            ["src_ip", "dst_ip"], sort=False
        ).agg(spec)
        graph_edges.columns = [f"{column}_{stat}" for column, stat in graph_edges.columns]
    else:
        graph_edges = aggregate_source[["src_ip", "dst_ip"]].drop_duplicates()
        graph_edges = graph_edges.set_index(["src_ip", "dst_ip"])

    counts = aggregate_source.groupby(["src_ip", "dst_ip"], sort=False).size()
    graph_edges["flow_count_log"] = np.log1p(counts.astype(np.float32))
    graph_edges = graph_edges.fillna(0.0).reset_index()

    expected_message_columns = list(checkpoint["message_feature_columns"])
    for column in expected_message_columns:
        if column not in graph_edges.columns:
            graph_edges[column] = 0.0
    message_matrix = graph_edges[expected_message_columns]
    message_attr = message_scaler.transform(message_matrix).astype(np.float32)

    message_src = graph_edges["src_ip"].map(ip_to_id).to_numpy(np.int64)
    message_dst = graph_edges["dst_ip"].map(ip_to_id).to_numpy(np.int64)
    message_edge_index = np.vstack([message_src, message_dst])

    out_degree = np.bincount(src_ids, minlength=node_count).astype(np.float64)
    in_degree = np.bincount(dst_ids, minlength=node_count).astype(np.float64)
    total_degree = out_degree + in_degree
    node_parts = [
        np.log1p(out_degree),
        np.log1p(in_degree),
        np.log1p(total_degree),
        out_degree / np.maximum(total_degree, 1.0),
        in_degree / np.maximum(total_degree, 1.0),
    ]

    for column in graph_columns:
        values = safe_numeric(flows, column).to_numpy(np.float64)
        values = np.sign(values) * np.log1p(np.abs(values))
        src_count = np.bincount(src_ids, minlength=node_count)
        dst_count = np.bincount(dst_ids, minlength=node_count)
        src_mean = np.bincount(src_ids, weights=values, minlength=node_count) / np.maximum(src_count, 1)
        dst_mean = np.bincount(dst_ids, weights=values, minlength=node_count) / np.maximum(dst_count, 1)
        node_parts.extend([src_mean, dst_mean])

    node_matrix = np.column_stack(node_parts).astype(np.float32)
    expected_node_dim = int(checkpoint["node_input_dim"])
    if node_matrix.shape[1] != expected_node_dim:
        raise ValueError(
            f"Node feature dimension mismatch: built {node_matrix.shape[1]}, "
            f"model expects {expected_node_dim}. Check the checkpoint/configuration."
        )
    node_matrix = node_scaler.transform(node_matrix).astype(np.float32)
    node_matrix = np.nan_to_num(node_matrix)

    return GraphWindow(
        node_features=torch.from_numpy(node_matrix),
        message_edge_index=torch.from_numpy(message_edge_index).long(),
        message_edge_attr=torch.from_numpy(message_attr),
        flow_edge_index=torch.from_numpy(flow_edge_index).long(),
        ip_to_id=ip_to_id,
    )
