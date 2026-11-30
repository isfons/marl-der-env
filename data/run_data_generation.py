"""Regenerate the 10_prosumers_diverse datasets from the current API data.

Run from the repository root:
``python data/run_data_generation.py [--end-date latest|YYYY-MM-DD] [--refresh]``
"""

import argparse
from pathlib import Path

from generator.datasets import run_data_generation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--end-date",
    default=None,
    help="Overrides the config end_date; 'latest' uses the most recent hour every "
    "API source has published.",
)
parser.add_argument(
    "--refresh",
    action="store_true",
    help="Delete the cached API downloads and download everything again.",
)
args = parser.parse_args()

run_data_generation(
    Path.cwd() / "data" / "datasets" / "10_prosumers_diverse" / "env_config",
    "10_prosumers_diverse",
    end_date=args.end_date,
    refresh=args.refresh,
)
