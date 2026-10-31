"""Command-line interface: ``python -m churn <command>``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from churn.config import Settings
from churn.data.dataset import load_dataset
from churn.data.split import stratified_split
from churn.evaluation.cross_validation import compare_models, results_table
from churn.exceptions import ChurnError
from churn.io.files import write_json
from churn.models import available_models, create_model
from churn.visualization.eda import generate_eda_report


def _run_eda(args: argparse.Namespace, settings: Settings) -> None:
    frame = load_dataset(args.data)
    created = generate_eda_report(frame, args.output / "figures", args.output)
    print(f"Loaded {len(frame)} customers from {args.data}")
    for path in created:
        print(f"  created {path}")


def _run_compare(args: argparse.Namespace, settings: Settings) -> None:
    frame = load_dataset(args.data)
    split = stratified_split(
        frame, test_size=settings.test_size, random_state=settings.random_state
    )
    models = [create_model(name, random_state=settings.random_state) for name in args.models]
    print(
        f"Cross-validating {len(models)} models on {len(split.X_train)} training rows "
        f"({settings.cv_folds} folds; the test set is not used)..."
    )
    results = compare_models(
        models,
        split.X_train,
        split.y_train,
        folds=settings.cv_folds,
        random_state=settings.random_state,
    )
    print(results_table(results).to_string())
    report = {
        "folds": settings.cv_folds,
        "training_rows": len(split.X_train),
        "results": [result.to_dict() for result in results],
    }
    path = write_json(report, args.output / "cv_comparison.json")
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

    compare = commands.add_parser(
        "compare", help="compare models with cross-validation on the training set"
    )
    compare.add_argument(
        "--data", type=Path, default=settings.paths.raw_data, help="input CSV file"
    )
    compare.add_argument(
        "--output", type=Path, default=settings.paths.reports_dir, help="reports directory"
    )
    compare.add_argument(
        "--models",
        nargs="+",
        choices=available_models(),
        default=list(available_models()),
        help="models to compare (default: all)",
    )
    compare.set_defaults(handler=_run_compare)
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
