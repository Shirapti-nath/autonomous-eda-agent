"""CLI entry point: python main.py --dataset data.csv --target col [--open]"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous EDA Agent — analyse any CSV/JSON/Excel dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example:\n  python main.py --dataset sample_data/iris.csv --target species --open",
    )
    parser.add_argument("--dataset", required=True, help="Path to dataset (CSV, JSON, or Excel)")
    parser.add_argument("--target", default=None, help="Target column name (optional)")
    parser.add_argument(
        "--open", action="store_true", dest="open_report", help="Open REPORT.md when done"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Error: dataset not found at '{dataset_path}'", file=sys.stderr)
        sys.exit(1)

    print("=" * 60)
    print("  Autonomous EDA Agent")
    print("=" * 60)
    print(f"  Dataset : {dataset_path}")
    print(f"  Target  : {args.target or '(none)'}")
    print("=" * 60)

    # Import here so config side-effects (mkdir) run after CWD is set
    from agent import EDAAgent

    agent = EDAAgent(str(dataset_path), target_col=args.target)
    results = agent.run()

    report_path = results.get("report_path", "")
    if report_path:
        print(f"\nReport saved → {report_path}")

    if args.open_report and report_path:
        _open_file(report_path)


def _open_file(path: str) -> None:
    import platform
    system = platform.system()
    try:
        if system == "Darwin":
            subprocess.run(["open", path], check=True)
        elif system == "Windows":
            subprocess.run(["start", path], shell=True, check=True)
        else:
            subprocess.run(["xdg-open", path], check=True)
    except Exception as exc:
        print(f"Could not open report automatically: {exc}")


if __name__ == "__main__":
    main()
