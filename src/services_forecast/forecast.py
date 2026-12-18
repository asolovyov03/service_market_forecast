"""Оценка и сравнение моделей."""

import argparse
import sys
from pathlib import Path

from mlflow.exceptions import MlflowException

from .pipeline import evaluate
from .quality import compare_evaluations
from .tracking import configure_tracking, finished_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("eval", help="оценить модуль вместе с сезонным baseline")
    evaluation.add_argument("candidate")
    evaluation.add_argument("--baseline-id", help="использовать уже оценённый baseline")
    compare = commands.add_parser("compare")
    compare.add_argument("eval_ids", nargs="+")
    evaluation.add_argument("monthly", type=Path, nargs="?", default=Path("eval/monthly.csv"))
    evaluation.add_argument("--history-drivers", type=Path)
    evaluation.add_argument("--scenario", type=Path)
    args = parser.parse_args()
    try:
        configure_tracking()
        if args.command == "compare":
            print(compare_evaluations(args.eval_ids).to_csv(index=False), end="")
        elif args.command == "eval":
            run_id = evaluate(
                args.candidate,
                args.monthly,
                history_drivers=args.history_drivers,
                scenario_csv=args.scenario,
                baseline_id=args.baseline_id,
            )
            baseline = finished_run(run_id, "eval").data.tags.get("baseline_id")
            if baseline:
                print(compare_evaluations([baseline, run_id]).to_string(index=False), file=sys.stderr)
            print(run_id)
    except (ValueError, KeyError, OSError, AssertionError, MlflowException) as exc:
        sys.exit(f"{args.command}: {exc}")


if __name__ == "__main__":
    main()
