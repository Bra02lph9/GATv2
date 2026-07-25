# Cyber GAT Deployment

Ready-to-run inference project for the GATv2 model trained by `gat-cbs-professional.ipynb`.
(reel time exucution ,in progress usin ZEEK)
## 1. Copy the trained artifacts

From Kaggle, copy these files into `artifacts/`:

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
└── run_detection.py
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

## 4. Run detection

```bash
python run_detection.py
```

Explicit command:

```bash
python run_detection.py \
  --input data/new_network_flows.csv \
  --output outputs/predictions.csv \
  --artifacts artifacts
```

Force CPU:

```bash
python run_detection.py --device cpu
```

Override the saved threshold:

```bash
python run_detection.py --threshold 0.70
```

## 5. Output

`outputs/predictions.csv` contains the original flow fields plus:

- `attack_probability`
- `prediction` (`0` normal, `1` attack)
- `decision`
- `threshold`
- `severity`

## Important deployment notes

- Run the model on a **window of several flows**, not one isolated row. The GAT needs network context.
- New IP addresses are supported because the graph and node indices are rebuilt for every inference window.
- The saved threshold comes from validation data and may require recalibration on local traffic.
- Start in monitoring mode. Do not automatically block traffic until false positives and false negatives have been reviewed.
- A high score on UNSW-NB15 does not guarantee equal performance on another organization’s traffic because of domain shift.
