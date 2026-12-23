"""Generate the forecast file of a DER dataset.

The forecaster trains only on hours before the held-out test block (see
``marl_der_env.splits``). Requires the ``forecast`` extra (torch, matplotlib, tqdm):

    uv run --extra forecast python scripts/data/run_forecast_generation.py \
        --env-config data/datasets/10_prosumers_diverse/env_config \
        --output data/datasets/10_prosumers_diverse/forecasts.npz
"""

import argparse
import json
from pathlib import Path

from marl_der_env.config import load_config
from marl_der_env.splits import development_end_date

try:
    from marl_der_env.forecasting import train_forecaster
except ImportError as err:  # torch / matplotlib / tqdm missing
    raise SystemExit(
        f"{err}\nThis script needs the 'forecast' extra: "
        "run it with `uv run --extra forecast ...` or `pip install 'marl-der-env[forecast]'`."
    ) from err


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--env-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-width", type=int, default=24)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.15,
        help="Test fraction of the split; must match the one used for evaluation.",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env_config = load_config(str(args.env_config))
    development_end = development_end_date(env_config, args.test_fraction)
    print(f"Training on hours up to {development_end}.")
    metadata = train_forecaster(
        env_config,
        args.output,
        development_end,
        learning_curve_path=None,  # Disable learning curve plotting
        device=args.device,
        n_folds=args.folds,
        window_width=args.window_width,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    print(json.dumps({k: v for k, v in metadata.items() if k != "metrics"}, indent=2))


if __name__ == "__main__":
    main()
