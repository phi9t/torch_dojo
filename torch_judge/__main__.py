"""Find workouts and check saved answers in a Torch Dojo checkout."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import traceback

from torch_judge.engine import _STAGE_RANK, evaluate, question_path


def _workout_directory(parser: argparse.ArgumentParser) -> Path:
    for parent in (Path.cwd(), *Path.cwd().parents):
        directory = parent / "dojo"
        if directory.is_dir() and (parent / "pyproject.toml").is_file():
            return directory
    parser.error("run this command inside a Torch Dojo checkout")


def _title(question: Path) -> str:
    number, slug = question.stem.split("_", 1)
    prefix = f"# {number} · "
    with question.open(encoding="utf-8") as source:
        for line in source:
            if line.startswith(prefix):
                return line.removeprefix(prefix).strip()
            if line.strip() and not line.lstrip().startswith("#"):
                break
    return slug.replace("_", " ")


def _matches(question: Path, title: str, terms: list[str]) -> bool:
    number, slug = question.stem.split("_", 1)
    words = f"{slug} {title}".casefold()
    for term in terms:
        if term.isdecimal():
            if term.lstrip("0") != number.lstrip("0"):
                return False
        elif term.casefold() not in words:
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m torch_judge", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="find workouts by number, filename, or title")
    listing.add_argument("terms", nargs="*", help="match every search term (case-insensitive)")
    checking = commands.add_parser("check", help="run the verifiers for a workout")
    checking.add_argument("number", type=int, help="workout number, e.g. 42")
    checking.add_argument("--stage", choices=_STAGE_RANK, help="check through this stage")
    checking.add_argument("--reference", action="store_true",
                          help="check the reference (all stages by default) instead of the saved answer")
    args = parser.parse_args()
    directory = _workout_directory(parser)
    pairs = sorted(directory.glob("[0-9][0-9][0-9][0-9]_*_eval.py"))

    if args.command == "list":
        matched = False
        for evaluation in pairs:
            question = question_path(evaluation)
            if not question.is_file():
                parser.error(f"missing question script {os.path.relpath(question)} for {evaluation.name}")
            title = _title(question)
            if _matches(question, title, args.terms):
                print(f"{os.path.relpath(question)}  {title}")
                matched = True
        if not matched:
            print("No matching workouts.", file=sys.stderr)
        return 0 if matched else 1

    matches = [path for path in pairs if path.name.startswith(f"{args.number:04d}_")]
    if not matches:
        parser.error(f"no workout numbered {args.number}; try the list command")
    if len(matches) > 1:
        parser.error(f"multiple workouts numbered {args.number}: " + ", ".join(path.name for path in matches))
    evaluation = matches[0]
    question = question_path(evaluation)
    if args.reference:
        # Run the canonical eval entry point with its own argv. Make the
        # checkout importable even before editable install.
        env = os.environ.copy()
        paths = [str(directory.parent)]
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(paths)
        command = [sys.executable, str(evaluation)]
        if args.stage:
            command.extend(["--stage", args.stage])
        return subprocess.run(command, env=env).returncode

    if not question.is_file():
        parser.error(f"missing question script {os.path.relpath(question)} for {evaluation.name}")
    print(f"Checking saved answer in {os.path.relpath(question)}")
    try:
        passed = evaluate(evaluation, None, candidate=True, stage=args.stage)
    except SyntaxError as error:
        sys.stderr.writelines(traceback.format_exception_only(type(error), error))
        return 1
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
