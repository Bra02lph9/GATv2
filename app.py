from __future__ import annotations

from pathlib import Path
from typing import Optional

import __main__
import sys

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import torch

from src.preprocessing import FlowPreprocessor

from src.predict import load_artifacts, predict_flows


__main__.FlowPreprocessor = FlowPreprocessor
sys.modules["__main__"].FlowPreprocessor = FlowPreprocessor

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
OUTPUT_DIR = PROJECT_DIR / "outputs"
TRAINING_GRAPH_PATH = ARTIFACT_DIR / "network_3d.html"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


st.set_page_config(
    page_title="Cyber GAT Intrusion Detector",
    page_icon="🛡️",
    layout="wide",
)


REQUIRED_ARTIFACTS = [
    "gatv2_flow_classifier.pt",
    "flow_preprocessor.joblib",
    "message_edge_scaler.joblib",
    "node_scaler.joblib",
]


@st.cache_resource
def get_artifacts(device_name: str):
    return load_artifacts(
        artifact_dir=ARTIFACT_DIR,
        device=device_name,
    )


def check_artifacts() -> list[str]:
    return [
        filename
        for filename in REQUIRED_ARTIFACTS
        if not (ARTIFACT_DIR / filename).exists()
    ]


def read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    try:
        return pd.read_csv(
            uploaded_file,
            low_memory=False,
        )

    except UnicodeDecodeError:
        uploaded_file.seek(0)

        return pd.read_csv(
            uploaded_file,
            encoding="cp1252",
            low_memory=False,
        )


def aggregate_connections(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "src_ip",
        "dst_ip",
        "attack_probability",
        "prediction",
    }

    missing = required - set(predictions.columns)

    if missing:
        raise ValueError(
            "Missing graph columns: "
            + ", ".join(sorted(missing))
        )

    aggregations = {
        "flow_count": (
            "attack_probability",
            "size",
        ),
        "max_probability": (
            "attack_probability",
            "max",
        ),
        "mean_probability": (
            "attack_probability",
            "mean",
        ),
        "attack_count": (
            "prediction",
            "sum",
        ),
    }

    if "severity" in predictions.columns:
        aggregations["severity"] = (
            "severity",
            lambda values: (
                "critical"
                if "critical" in set(values)
                else "high"
                if "high" in set(values)
                else "medium"
                if "medium" in set(values)
                else "none"
            ),
        )

    grouped = (
        predictions
        .groupby(
            ["src_ip", "dst_ip"],
            as_index=False,
        )
        .agg(**aggregations)
    )

    grouped["edge_prediction"] = (
        grouped["attack_count"] > 0
    ).astype(np.int8)

    return grouped


def sample_graph_edges(
    edges: pd.DataFrame,
    max_edges: int,
    seed: int = 42,
) -> pd.DataFrame:
    if len(edges) <= max_edges:
        return edges.copy()

    attacks = edges[
        edges["edge_prediction"] == 1
    ]

    normal = edges[
        edges["edge_prediction"] == 0
    ]

    attack_target = min(
        len(attacks),
        max_edges // 2,
    )

    normal_target = min(
        len(normal),
        max_edges - attack_target,
    )

    parts = []

    if attack_target > 0:
        parts.append(
            attacks.nlargest(
                attack_target,
                "max_probability",
            )
        )

    if normal_target > 0:
        parts.append(
            normal.sample(
                n=normal_target,
                random_state=seed,
            )
        )

    sampled = pd.concat(
        parts,
        ignore_index=True,
    )

    if len(sampled) < max_edges:
        remaining = edges.drop(
            index=sampled.index,
            errors="ignore",
        )

        extra_count = min(
            max_edges - len(sampled),
            len(remaining),
        )

        if extra_count > 0:
            sampled = pd.concat(
                [
                    sampled,
                    remaining.sample(
                        n=extra_count,
                        random_state=seed,
                    ),
                ],
                ignore_index=True,
            )

    return sampled


def build_dynamic_3d_graph(
    predictions: pd.DataFrame,
    max_edges: int = 500,
    seed: int = 42,
) -> go.Figure:
    aggregated = aggregate_connections(
        predictions
    )

    sampled = sample_graph_edges(
        aggregated,
        max_edges=max_edges,
        seed=seed,
    )

    graph = nx.DiGraph()

    for row in sampled.itertuples(index=False):
        graph.add_edge(
            str(row.src_ip),
            str(row.dst_ip),
            flow_count=int(row.flow_count),
            max_probability=float(row.max_probability),
            mean_probability=float(row.mean_probability),
            attack_count=int(row.attack_count),
            prediction=int(row.edge_prediction),
            severity=getattr(row, "severity", "none"),
        )

    if graph.number_of_nodes() == 0:
        raise ValueError(
            "The dynamic graph contains no nodes."
        )

    positions = nx.spring_layout(
        graph,
        dim=3,
        seed=seed,
        iterations=100,
        weight="flow_count",
    )

    normal_x: list[Optional[float]] = []
    normal_y: list[Optional[float]] = []
    normal_z: list[Optional[float]] = []

    attack_x: list[Optional[float]] = []
    attack_y: list[Optional[float]] = []
    attack_z: list[Optional[float]] = []

    attack_edge_mid_x = []
    attack_edge_mid_y = []
    attack_edge_mid_z = []
    attack_edge_text = []

    normal_edge_mid_x = []
    normal_edge_mid_y = []
    normal_edge_mid_z = []
    normal_edge_text = []

    for src, dst, attributes in graph.edges(
        data=True
    ):
        x0, y0, z0 = positions[src]
        x1, y1, z1 = positions[dst]

        midpoint_x = (x0 + x1) / 2
        midpoint_y = (y0 + y1) / 2
        midpoint_z = (z0 + z1) / 2

        hover_text = (
            f"Source: {src}<br>"
            f"Destination: {dst}<br>"
            f"Flows: {attributes['flow_count']}<br>"
            f"Attack flows: {attributes['attack_count']}<br>"
            f"Maximum probability: "
            f"{attributes['max_probability']:.4f}<br>"
            f"Mean probability: "
            f"{attributes['mean_probability']:.4f}<br>"
            f"Severity: {attributes['severity']}"
        )

        if attributes["prediction"] == 1:
            attack_x.extend(
                [x0, x1, None]
            )
            attack_y.extend(
                [y0, y1, None]
            )
            attack_z.extend(
                [z0, z1, None]
            )

            attack_edge_mid_x.append(
                midpoint_x
            )
            attack_edge_mid_y.append(
                midpoint_y
            )
            attack_edge_mid_z.append(
                midpoint_z
            )
            attack_edge_text.append(
                hover_text
            )

        else:
            normal_x.extend(
                [x0, x1, None]
            )
            normal_y.extend(
                [y0, y1, None]
            )
            normal_z.extend(
                [z0, z1, None]
            )

            normal_edge_mid_x.append(
                midpoint_x
            )
            normal_edge_mid_y.append(
                midpoint_y
            )
            normal_edge_mid_z.append(
                midpoint_z
            )
            normal_edge_text.append(
                hover_text
            )

    node_x = []
    node_y = []
    node_z = []
    node_text = []
    node_degree = []
    node_risk = []

    for node in graph.nodes():
        x0, y0, z0 = positions[node]

        incident_probabilities = [
            attributes["max_probability"]
            for _, _, attributes
            in graph.in_edges(
                node,
                data=True,
            )
        ]

        incident_probabilities.extend(
            attributes["max_probability"]
            for _, _, attributes
            in graph.out_edges(
                node,
                data=True,
            )
        )

        maximum_risk = (
            max(incident_probabilities)
            if incident_probabilities
            else 0.0
        )

        degree = graph.degree(node)

        node_x.append(x0)
        node_y.append(y0)
        node_z.append(z0)
        node_degree.append(degree)
        node_risk.append(maximum_risk)

        node_text.append(
            f"IP: {node}<br>"
            f"Degree: {degree}<br>"
            f"In-degree: {graph.in_degree(node)}<br>"
            f"Out-degree: {graph.out_degree(node)}<br>"
            f"Maximum incident risk: "
            f"{maximum_risk:.4f}"
        )

    traces = []

    if normal_x:
        traces.append(
            go.Scatter3d(
                x=normal_x,
                y=normal_y,
                z=normal_z,
                mode="lines",
                line=dict(
                    width=2,
                    color="rgba(120, 140, 170, 0.35)",
                ),
                hoverinfo="none",
                name="Normal connections",
            )
        )

    if attack_x:
        traces.append(
            go.Scatter3d(
                x=attack_x,
                y=attack_y,
                z=attack_z,
                mode="lines",
                line=dict(
                    width=5,
                    color="rgba(230, 40, 40, 0.85)",
                ),
                hoverinfo="none",
                name="Detected attacks",
            )
        )

    if normal_edge_mid_x:
        traces.append(
            go.Scatter3d(
                x=normal_edge_mid_x,
                y=normal_edge_mid_y,
                z=normal_edge_mid_z,
                mode="markers",
                marker=dict(
                    size=3,
                    color="rgba(120, 140, 170, 0.25)",
                ),
                text=normal_edge_text,
                hovertemplate="%{text}<extra></extra>",
                name="Normal flow details",
                showlegend=False,
            )
        )

    if attack_edge_mid_x:
        traces.append(
            go.Scatter3d(
                x=attack_edge_mid_x,
                y=attack_edge_mid_y,
                z=attack_edge_mid_z,
                mode="markers",
                marker=dict(
                    size=5,
                    color="rgba(230, 40, 40, 0.75)",
                    symbol="diamond",
                ),
                text=attack_edge_text,
                hovertemplate="%{text}<extra></extra>",
                name="Attack details",
                showlegend=False,
            )
        )

    traces.append(
        go.Scatter3d(
            x=node_x,
            y=node_y,
            z=node_z,
            mode="markers",
            marker=dict(
                size=np.clip(
                    np.asarray(node_degree) + 4,
                    5,
                    18,
                ),
                color=node_risk,
                colorscale="Turbo",
                cmin=0,
                cmax=1,
                opacity=0.95,
                colorbar=dict(
                    title="Maximum<br>attack risk",
                ),
                line=dict(
                    width=1,
                    color="white",
                ),
            ),
            text=node_text,
            hovertemplate="%{text}<extra></extra>",
            name="IP nodes",
        )
    )

    figure = go.Figure(
        data=traces
    )

    attack_edges = int(
        sampled["edge_prediction"].sum()
    )

    figure.update_layout(
        title=(
            "Dynamic 3D graph of new network flows"
            f"<br><sup>"
            f"{graph.number_of_nodes()} IP nodes, "
            f"{graph.number_of_edges()} aggregated connections, "
            f"{attack_edges} suspicious connections"
            f"</sup>"
        ),
        scene=dict(
            xaxis=dict(
                title="X",
                showgrid=False,
                showticklabels=False,
                zeroline=False,
            ),
            yaxis=dict(
                title="Y",
                showgrid=False,
                showticklabels=False,
                zeroline=False,
            ),
            zaxis=dict(
                title="Z",
                showgrid=False,
                showticklabels=False,
                zeroline=False,
            ),
            bgcolor="rgba(0,0,0,0)",
        ),
        height=760,
        margin=dict(
            l=0,
            r=0,
            b=0,
            t=90,
        ),
        legend=dict(
            x=0.01,
            y=0.99,
        ),
    )

    return figure


def save_dynamic_graph(
    figure: go.Figure,
) -> Path:
    output_path = (
        OUTPUT_DIR
        / "latest_network_graph_3d.html"
    )

    figure.write_html(
        output_path,
        include_plotlyjs="cdn",
        full_html=True,
    )

    return output_path


def display_training_graph() -> None:
    if not TRAINING_GRAPH_PATH.exists():
        st.warning(
            "Training graph not found at "
            f"`{TRAINING_GRAPH_PATH}`."
        )
        return

    html_content = (
        TRAINING_GRAPH_PATH
        .read_text(
            encoding="utf-8",
            errors="replace",
        )
    )

    components.html(
        html_content,
        height=800,
        scrolling=True,
    )


missing_artifacts = check_artifacts()

if missing_artifacts:
    st.error(
        "Missing required model artifacts:\n\n"
        + "\n".join(
            f"- {filename}"
            for filename in missing_artifacts
        )
    )
    st.stop()


st.title("🛡️ Cyber GAT Intrusion Detection System")

st.caption(
    "GATv2-based network-flow classification and "
    "interactive graph analysis."
)


with st.sidebar:
    st.header("Detection configuration")

    available_devices = ["cpu"]

    if torch.cuda.is_available():
        available_devices.insert(
            0,
            "cuda",
        )

    selected_device = st.selectbox(
        "Inference device",
        options=available_devices,
    )

    use_saved_threshold = st.checkbox(
        "Use trained threshold",
        value=True,
    )

    manual_threshold = st.slider(
        "Manual decision threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.60,
        step=0.01,
        disabled=use_saved_threshold,
    )

    batch_size = st.selectbox(
        "Inference batch size",
        options=[
            1_024,
            4_096,
            16_384,
            65_536,
        ],
        index=3,
    )

    max_graph_edges = st.slider(
        "Maximum graph connections",
        min_value=50,
        max_value=2_000,
        value=500,
        step=50,
    )


tab_detection, tab_training_graph, tab_about = st.tabs(
    [
        "Live detection",
        "Training graph",
        "About the model",
    ]
)


with tab_training_graph:
    st.header("Training network graph")

    st.info(
        "This is the static 3D network graph generated "
        "during model training."
    )

    display_training_graph()


with tab_about:
    st.header("Model architecture")

    st.markdown(
        """
        ```text
        Network-flow CSV
                ↓
        Cleaning and preprocessing
                ↓
        IP graph construction
                ↓
        GATv2 node encoder
                ↓
        Flow edge decoder
                ↓
        Normal / Attack probability
        ```
        """
    )

    st.write(
        "The static training graph and the dynamic inference "
        "graph are displayed separately because the original "
        "HTML graph does not contain a reusable graph data object."
    )


with tab_detection:
    uploaded_file = st.file_uploader(
        "Upload a recent network-flow CSV",
        type=["csv"],
    )

    if uploaded_file is None:
        st.info(
            "Upload a CSV containing at least "
            "`src_ip` and `dst_ip`."
        )

    else:
        try:
            input_df = read_uploaded_csv(
                uploaded_file
            )

        except Exception as error:
            st.exception(error)
            st.stop()

        st.subheader("Input overview")

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Flows",
            f"{len(input_df):,}",
        )

        metric2.metric(
            "Columns",
            f"{len(input_df.columns):,}",
        )

        unique_ip_count = 0

        if {
            "src_ip",
            "dst_ip",
        }.issubset(input_df.columns):
            unique_ip_count = len(
                pd.unique(
                    pd.concat(
                        [
                            input_df["src_ip"],
                            input_df["dst_ip"],
                        ],
                        ignore_index=True,
                    )
                )
            )

        metric3.metric(
            "Unique IPs",
            f"{unique_ip_count:,}",
        )

        with st.expander(
            "Preview input data",
            expanded=False,
        ):
            st.dataframe(
                input_df.head(200),
                use_container_width=True,
            )

        run_button = st.button(
            "Run GATv2 detection",
            type="primary",
            use_container_width=True,
        )

        if run_button:
            threshold = (
                None
                if use_saved_threshold
                else manual_threshold
            )

            try:
                with st.spinner(
                    "Building the IP graph and running GATv2 inference..."
                ):
                    artifacts = get_artifacts(
                        selected_device
                    )

                    predictions = predict_flows(
                        input_df=input_df,
                        artifacts=artifacts,
                        batch_size=batch_size,
                        threshold=threshold,
                    )

                    dynamic_figure = (
                        build_dynamic_3d_graph(
                            predictions,
                            max_edges=max_graph_edges,
                        )
                    )

                    dynamic_graph_path = (
                        save_dynamic_graph(
                            dynamic_figure
                        )
                    )

            except Exception as error:
                st.exception(error)
                st.stop()

            attacks = predictions[
                predictions["prediction"] == 1
            ].copy()

            st.success(
                "Detection completed successfully."
            )

            total_flows = len(predictions)
            alert_count = len(attacks)

            alert_rate = (
                100 * alert_count
                / max(total_flows, 1)
            )

            critical_count = int(
                predictions["severity"]
                .eq("critical")
                .sum()
            )

            maximum_probability = float(
                predictions[
                    "attack_probability"
                ].max()
            )

            result1, result2, result3, result4 = (
                st.columns(4)
            )

            result1.metric(
                "Analysed flows",
                f"{total_flows:,}",
            )

            result2.metric(
                "Detected attacks",
                f"{alert_count:,}",
            )

            result3.metric(
                "Alert rate",
                f"{alert_rate:.2f}%",
            )

            result4.metric(
                "Maximum probability",
                f"{maximum_probability:.4f}",
            )

            if critical_count:
                st.error(
                    f"{critical_count:,} critical "
                    "network alerts detected."
                )

            st.subheader(
                "Dynamic graph of the new flows"
            )

            st.caption(
                "Red edges represent connections containing "
                "at least one detected attack. Node colors "
                "represent the highest incident attack probability."
            )

            st.plotly_chart(
                dynamic_figure,
                use_container_width=True,
            )

            st.caption(
                "Dynamic graph saved to: "
                f"`{dynamic_graph_path}`"
            )

            result_tabs = st.tabs(
                [
                    "Alerts",
                    "All predictions",
                    "Severity",
                    "Downloads",
                ]
            )

            with result_tabs[0]:
                if attacks.empty:
                    st.info(
                        "No attack was detected."
                    )

                else:
                    alert_columns = [
                        column
                        for column in [
                            "src_ip",
                            "dst_ip",
                            "src_port",
                            "dst_port",
                            "protocol",
                            "service",
                            "state",
                            "attack_probability",
                            "severity",
                        ]
                        if column in attacks.columns
                    ]

                    st.dataframe(
                        attacks[
                            alert_columns
                        ].sort_values(
                            "attack_probability",
                            ascending=False,
                        ),
                        use_container_width=True,
                    )

            with result_tabs[1]:
                st.dataframe(
                    predictions.sort_values(
                        "attack_probability",
                        ascending=False,
                    ),
                    use_container_width=True,
                )

            with result_tabs[2]:
                severity_counts = (
                    predictions["severity"]
                    .value_counts()
                    .rename_axis("severity")
                    .reset_index(name="count")
                )

                severity_figure = go.Figure(
                    data=[
                        go.Bar(
                            x=severity_counts[
                                "severity"
                            ],
                            y=severity_counts[
                                "count"
                            ],
                        )
                    ]
                )

                severity_figure.update_layout(
                    title="Prediction severity distribution",
                    xaxis_title="Severity",
                    yaxis_title="Flow count",
                )

                st.plotly_chart(
                    severity_figure,
                    use_container_width=True,
                )

            with result_tabs[3]:
                prediction_csv = (
                    predictions
                    .to_csv(index=False)
                    .encode("utf-8")
                )

                st.download_button(
                    "Download predictions CSV",
                    data=prediction_csv,
                    file_name=(
                        "gatv2_predictions.csv"
                    ),
                    mime="text/csv",
                    use_container_width=True,
                )

                dynamic_html = (
                    dynamic_figure
                    .to_html(
                        include_plotlyjs="cdn",
                        full_html=True,
                    )
                    .encode("utf-8")
                )

                st.download_button(
                    "Download dynamic 3D graph",
                    data=dynamic_html,
                    file_name=(
                        "latest_network_graph_3d.html"
                    ),
                    mime="text/html",
                    use_container_width=True,
                )

                if TRAINING_GRAPH_PATH.exists():
                    training_html_bytes = (
                        TRAINING_GRAPH_PATH
                        .read_bytes()
                    )

                    st.download_button(
                        "Download training 3D graph",
                        data=training_html_bytes,
                        file_name="network_3d.html",
                        mime="text/html",
                        use_container_width=True,
                    )
