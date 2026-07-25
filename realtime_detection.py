from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from src.predict import load_artifacts, predict_flows
from src.zeek_adapter import (
    read_zeek_json_log,
    zeek_to_model_features,
)


PROJECT_DIR = Path(__file__).resolve().parent

ARTIFACT_DIR = PROJECT_DIR / "artifacts"
OUTPUT_DIR = PROJECT_DIR / "outputs"

ZEEK_CONN_LOG = Path(
    "/opt/zeek/logs/current/conn.log"
)

POLL_SECONDS = 15
WINDOW_SIZE = 5_000

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def main() -> None:
    artifacts = load_artifacts(
        ARTIFACT_DIR,
        device=None,
    )

    last_processed_count = 0

    while True:
        try:
            zeek_df = read_zeek_json_log(
                ZEEK_CONN_LOG
            )

            if len(zeek_df) <= last_processed_count:
                print("No new network flows.")
                time.sleep(POLL_SECONDS)
                continue

            recent_zeek = zeek_df.iloc[
                max(0, len(zeek_df) - WINDOW_SIZE):
            ].copy()

            model_flows = zeek_to_model_features(
                recent_zeek
            )

            if model_flows.empty:
                print("No valid flows.")
                time.sleep(POLL_SECONDS)
                continue

            predictions = predict_flows(
                input_df=model_flows,
                artifacts=artifacts,
                batch_size=16_384,
            )

            alerts = predictions[
                predictions["prediction"] == 1
            ]

            predictions.to_csv(
                OUTPUT_DIR / "realtime_predictions.csv",
                index=False,
            )

            alerts.to_csv(
                OUTPUT_DIR / "realtime_alerts.csv",
                index=False,
            )

            print(
                f"Flows={len(predictions):,} | "
                f"Alerts={len(alerts):,}"
            )

            last_processed_count = len(zeek_df)

        except KeyboardInterrupt:
            print("Realtime detection stopped.")
            break

        except Exception as error:
            print(f"Realtime error: {error}")

        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
