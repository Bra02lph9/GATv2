from __future__ import annotations

import argparse
from pathlib import Path

from src.predict import run_file_prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect attacks in a CSV window of network flows using the trained GATv2 model."
    )
    parser.add_argument(
        "--input",
        default="data/new_network_flows.csv",
        help="CSV containing one recent window of network flows.",
    )
    parser.add_argument(
        "--output",
        default="outputs/predictions.csv",
        help="Destination CSV for predictions.",
    )
    parser.add_argument(
        "--artifacts",
        default="artifacts",
        help="Directory containing the four Kaggle model artifacts.",
    )
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional decision threshold. Default: threshold saved in checkpoint.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None,
        help="Inference device. Default: CUDA when available, otherwise CPU.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictions = run_file_prediction(
        input_path=args.input,
        output_path=args.output,
        artifact_dir=args.artifacts,
        batch_size=args.batch_size,
        threshold=args.threshold,
        device=args.device,
    )

    attacks = predictions[predictions["prediction"] == 1]
    print("=" * 72)
    print("GATv2 network-flow detection completed")
    print("=" * 72)
    print(f"Input flows : {len(predictions):,}")
    print(f"Alerts      : {len(attacks):,}")
    print(f"Alert rate  : {len(attacks) / max(len(predictions), 1):.2%}")
    print(f"Output      : {Path(args.output).resolve()}")

    if not attacks.empty:
        columns = [
            c for c in [
                "src_ip", "dst_ip", "src_port", "dst_port", "protocol",
                "service", "attack_probability", "severity",
            ] if c in attacks.columns
        ]
        print("\nTop alerts:")
        print(
            attacks.sort_values("attack_probability", ascending=False)
            .head(10)[columns]
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
