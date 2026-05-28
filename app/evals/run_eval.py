"""
CLI script to run evaluation benchmarks.

Usage:
    python -m app.evals.run_eval               # Run all 10 tasks
    python -m app.evals.run_eval --tasks 3      # Run first 3 tasks
    python -m app.evals.run_eval --smoke        # Quick smoke test (1 task)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

load_dotenv()

from app.evals.evaluator import AgentEvaluator

console = Console()


def main() -> None:
    """Run the evaluation benchmark."""
    parser = argparse.ArgumentParser(description="Run agent evaluation benchmarks")
    parser.add_argument(
        "--tasks", type=int, default=None,
        help="Number of benchmark tasks to run (default: all 10)",
    )
    parser.add_argument(
        "--smoke", action="store_true",
        help="Quick smoke test — run only 1 task",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Directory for output files (default: ./outputs)",
    )
    args = parser.parse_args()

    tasks_to_run = 1 if args.smoke else args.tasks

    console.print(
        "\n[bold cyan]🔬 Multi-Tool Agent Evaluation Benchmark[/bold cyan]\n",
        justify="center",
    )

    evaluator = AgentEvaluator()
    results = evaluator.run_evaluation(tasks_to_run=tasks_to_run)

    # Save outputs
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(__file__).parent.parent.parent / "outputs"

    csv_path = evaluator.save_csv(output_dir / "evaluation_results.csv")
    report_path = evaluator.generate_report(output_dir / "evaluation_report.md")

    console.print(f"\n[bold green]✅ Evaluation complete![/bold green]")
    console.print(f"  CSV: {csv_path}")
    console.print(f"  Report: {report_path}")


if __name__ == "__main__":
    main()
