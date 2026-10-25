"""Command-line interface: ``python -m churn <command>``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from churn.config import Settings
from churn.data.dataset import load_dataset
from churn.exceptions import ChurnError
from churn.visualization.eda import generate_eda_report


def _run_eda(args: argparse.Namespace, settings: Settings) -> None:
    frame = load_dataset(args.data)
    created = generate_eda_report(frame, args.output / "figures", args.output)
    print(f"Loaded {len(frame)} customers from {args.data}")
    for path in created:
        print(f"  created {path}")


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="churn", description="Telco customer churn prediction and segmentation."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    eda = commands.add_parser("eda", help="generate exploratory data analysis charts")
    eda.add_argument("--data", type=Path, default=settings.paths.raw_data, help="input CSV file")
    eda.add_argument(
        "--output",
        type=Path,
        default=settings.paths.reports_dir,
        help="reports directory (figures are saved in its 'figures' subdirectory)",
    )
    eda.set_defaults(handler=_run_eda)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI. Returns the process exit code (0 = success)."""
    settings = Settings()
    args = build_parser(settings).parse_args(argv)
    try:
        args.handler(args, settings)
    except ChurnError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
