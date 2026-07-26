# Cyber GAT Deployment

Ready-to-run inference project for the GATv2 model trained by `gat-cbs-professional.ipynb`.

> **Project Status**
>
> ✅ Offline inference pipeline completed.
>
> ⏳ Remaining tasks before full real-time deployment:
> - Connect the application to **Zeek** to automatically capture live network flows.
> - Apply a small modification to `app.py` to continuously process incoming flows instead of static CSV files.
>
> Once these two steps are completed, the system will operate as a **real-time intrusion detection system (IDS)**.
## 1. Copy the trained artifacts

From Kaggle, copy these files into `artifacts/`(already exict):

- `gatv2_flow_classifier.pt`
- `flow_preprocessor.joblib`
- `message_edge_scaler.joblib`
- `node_scaler.joblib`

Expected structure:

```text
cyber_gat_deployment/
├── artifacts/
│   ├── gatv2_flow_classifier.pt
│   ├── flow_preprocessor.joblib
│   ├── message_edge_scaler.joblib
│   └── node_scaler.joblib
├── data/
│   └── new_network_flows.csv
├── outputs/
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── graph_builder.py
│   └── predict.py
├── requirements.txt
├──run_detection.py
└── realtime_detection
```

## 2. Create the environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For an NVIDIA GPU, install the PyTorch build matching your CUDA environment before installing the remaining requirements when necessary.

## 3. Prepare one inference window

Replace `data/new_network_flows.csv` with a recent window of flows, for example five minutes of Zeek/Argus/NetFlow-derived traffic.

Required identity columns:

- `src_ip`
- `dst_ip`

The program automatically inserts missing model features with neutral values, but reliable real-world inference requires reproducing as many UNSW-NB15 features as possible with the same definitions and units.

## 4. Run the Application

Launch the Streamlit interface:

```bash
streamlit run app.py
```

After launching, the application will automatically open in your default web browser (typically at `http://localhost:8501`).

Using the interface, you can:

- Upload a network flow CSV file.
- Run GATv2-based intrusion detection.
- Visualize predictions and attack probabilities in real time.
- Inspect flow-level classification results.
- Download the prediction results as a CSV file if needed.

---

## 5. Detection Results

The Streamlit interface displays the detection results interactively, including:

- **Attack Probability**
- **Prediction** (`0` = Normal, `1` = Attack)
- **Decision**
- **Threshold**
- **Severity Level**

Optionally, the results can also be exported as:

```
outputs/predictions.csv
```

for further analysis or archival.

---

## Important Deployment Notes

- Run the model on a **window containing multiple network flows**, not on a single isolated flow. The GAT model relies on graph context to make accurate predictions.
- Previously unseen IP addresses are fully supported because the graph structure and node indices are rebuilt for every inference window.
- The saved decision threshold was obtained during model validation and may require recalibration for deployment in different network environments.
- Begin deployment in **monitoring mode** before enabling any automated response or traffic blocking.
- High performance on the UNSW-NB15 dataset does not necessarily guarantee equivalent performance on another organization's network because of **domain shift**.
- The current version performs **offline detection** through the Streamlit interface. Full real-time detection will be available after integrating **Zeek** and applying the remaining modifications to `app.py`.
