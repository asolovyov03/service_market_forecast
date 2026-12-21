"""Оценка, ручной выбор, выпуск и воспроизведение прогноза рынка услуг."""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from mlflow.exceptions import MlflowException

from .pipeline import assumption_inputs, evaluate, refit
from .plan_fact import plan_fact
from .quality import compare_evaluations, validate
from .release import RELEASES, publish, verify_bundle
from .replay import verify_replay
from .tracking import configure_tracking, finished_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("eval", help="оценить модуль вместе с сезонным baseline")
    evaluation.add_argument("candidate")
    evaluation.add_argument("--baseline-id", help="использовать уже оценённый baseline")
    compare = commands.add_parser("compare")
    compare.add_argument("eval_ids", nargs="+")
    gate = commands.add_parser("validate")
    gate.add_argument("eval_id")
    gate.add_argument("--prepare-assumptions", action="store_true", help="подготовить ввод для Airflow")
    publishing = commands.add_parser("publish")
    publishing.add_argument("refit_id")
    release = commands.add_parser("release", help="проверить, переобучить и опубликовать")
    training = commands.add_parser("refit")
    for sub in (release, training):
        sub.add_argument("eval_id")
    for sub in (release, training, gate):
        sub.add_argument("--date", type=date.fromisoformat, default=date.today())
        sub.add_argument("--published-drivers", type=Path, help="факты драйверов, доступные к дате выпуска")
        sub.add_argument("--history-drivers", type=Path)
    for sub in (evaluation, release, training, gate, publishing):
        sub.add_argument("monthly", type=Path, nargs="?", default=Path("eval/monthly.csv"))
    evaluation.add_argument("--history-drivers", type=Path)
    for sub in (evaluation, release, training):
        sub.add_argument("--scenario", type=Path)
    replay = commands.add_parser("replay")
    replay.add_argument("release_id")
    replay.add_argument("--scenario", type=Path)
    commands.add_parser("verify").add_argument("release_id")
    report = commands.add_parser("plan-fact", help="разложить отклонение от выбранного выпуска")
    report.add_argument("release_id")
    report.add_argument("month", help="отчётный месяц YYYY-MM")
    report.add_argument("monthly", type=Path, help="срез с фактическим оборотом")
    report.add_argument("--driver-actuals", type=Path, help="факты драйверов с начала горизонта")
    args = parser.parse_args()
    try:
        configure_tracking()
        if args.command == "plan-fact":
            result = plan_fact(args.release_id, args.month, args.monthly, args.driver_actuals)
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        elif args.command == "compare":
            print(compare_evaluations(args.eval_ids).to_csv(index=False), end="")
        elif args.command == "replay":
            finished_run(args.release_id, "release")
            print(verify_replay(args.release_id, args.scenario).to_csv(index=False), end="")
        elif args.command == "verify":
            verify_bundle(RELEASES / args.release_id, args.release_id)
            print(args.release_id)
        elif args.command == "validate":
            result = validate(args.eval_id, args.monthly)
            if args.prepare_assumptions:
                name = finished_run(args.eval_id, "eval").data.tags["candidate"]
                result["inputs"] = assumption_inputs(
                    name, args.monthly, args.date, args.history_drivers, args.published_drivers
                )
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        elif args.command == "publish":
            print(publish(args.refit_id, args.monthly))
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
        else:
            run_id = refit(
                args.eval_id,
                args.monthly,
                args.date,
                history_drivers=args.history_drivers,
                scenario_csv=args.scenario,
                published_drivers=args.published_drivers,
            )
            print(publish(run_id, args.monthly) if args.command == "release" else run_id)
    except (ValueError, KeyError, OSError, AssertionError, MlflowException) as exc:
        sys.exit(f"{args.command}: {exc}")


if __name__ == "__main__":
    main()
