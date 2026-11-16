"""Command-line interface: ``python -m churn <command>``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from churn.config import Settings
from churn.data.dataset import load_dataset
from churn.data.split import stratified_split
from churn.evaluation.cross_validation import compare_models, results_table
from churn.exceptions import ChurnError, ModelPersistenceError
from churn.io.files import write_json
from churn.models import available_models, create_model
from churn.models.base import BaseChurnModel
from churn.visualization.eda import generate_eda_report
from churn.workflows import TUNABLE_MODELS, run_evaluation, run_training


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


def _run_train(args: argparse.Namespace, settings: Settings) -> None:
    frame = load_dataset(args.data)
    print(
        f"Tuning {len(args.models)} models with {settings.cv_folds}-fold cross-validation "
        "on the training set (the test set is not used)..."
    )
    result = run_training(frame, settings, models=args.models)
    for tuned in result.tuning:
        print(
            f"  {tuned.model:<20} ROC-AUC {tuned.cv_mean:.4f} ± {tuned.cv_std:.4f}  {tuned.params}"
        )
    model = result.model
    check = result.feature_check
    print(f"Selected: {model.name} (one-standard-error rule), threshold {model.threshold:.4f}")
    print(
        f"TotalCharges check: ROC-AUC without {check['without_mean']:.4f}, "
        f"with {check['with_mean']:.4f} (difference {check['difference']:+.4f})"
    )
    print(f"  created {model.save(args.model)}")
    print(f"  created {write_json(result.summary(), args.output / 'training_summary.json')}")


def _run_evaluate(args: argparse.Namespace, settings: Settings) -> None:
    if not args.model.is_file():
        raise ModelPersistenceError(
            f"Model file not found: {args.model}. Run 'python -m churn train' first."
        )
    model = BaseChurnModel.load(args.model)
    frame = load_dataset(args.data)
    report = run_evaluation(model, frame, settings, args.output / "figures")
    data = report.data
    metrics = data["evaluation"]["metrics"]
    low, high = data["evaluation"]["roc_auc_95ci"]
    print(
        f"Test set: {data['test_rows']} customers; "
        f"model {model.name}, threshold {model.threshold:.4f}"
    )
    print(f"  ROC-AUC {metrics['roc_auc']:.4f} (95% CI {low:.4f}-{high:.4f})")
    for name in ("pr_auc", "recall", "precision", "f1", "accuracy", "brier"):
        print(f"  {name:<9} {metrics[name]:.4f}")
    print("Acceptance criteria:")
    for check in data["acceptance"]:
        status = "PASS" if check["passed"] else "FAIL"
        print(f"  [{status}] {check['criterion']}: {check['actual']} ({check['required']})")
    for path in report.figures:
        print(f"  created {path}")
    print(f"  created {write_json(data, args.output / 'evaluation.json')}")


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

    train = commands.add_parser(
        "train", help="tune models, choose one, tune its threshold and save it"
    )
    train.add_argument("--data", type=Path, default=settings.paths.raw_data, help="input CSV file")
    train.add_argument(
        "--model", type=Path, default=settings.paths.model_file, help="where to save the model"
    )
    train.add_argument(
        "--output", type=Path, default=settings.paths.reports_dir, help="reports directory"
    )
    train.add_argument(
        "--models",
        nargs="+",
        choices=TUNABLE_MODELS,
        default=list(TUNABLE_MODELS),
        help="models to tune (default: all)",
    )
    train.set_defaults(handler=_run_train)

    evaluate = commands.add_parser(
        "evaluate", help="evaluate the trained model on the test set (once, at the end)"
    )
    evaluate.add_argument(
        "--data", type=Path, default=settings.paths.raw_data, help="input CSV file"
    )
    evaluate.add_argument(
        "--model", type=Path, default=settings.paths.model_file, help="trained model file"
    )
    evaluate.add_argument(
        "--output",
        type=Path,
        default=settings.paths.reports_dir,
        help="reports directory (figures are saved in its 'figures' subdirectory)",
    )
    evaluate.set_defaults(handler=_run_evaluate)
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
