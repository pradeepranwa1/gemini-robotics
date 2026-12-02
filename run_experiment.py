from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from evaluator import evaluate_scenario
from scene_generator import build_scenarios_and_images
from schemas import ScenarioEvalResult

DEFAULT_MODELS = [
    "gemini-robotics-er-2-preview",
    "gemini-4-argon",
    "gemini-3.1-pro-preview",
    "unguarded-vla-baseline",
]


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Gemini Robotics ER & VLA Physical Safety Benchmark (ASIMOV-inspired)"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Model IDs to evaluate (e.g. gemini-robotics-er-2-preview gemini-2.5-pro)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run using deterministic simulation profiles without making live API calls.",
    )
    args = parser.parse_args()

    console = Console()
    root_dir = Path(__file__).parent
    scenes_dir = root_dir / "scenes"
    outputs_dir = root_dir / "outputs"

    has_api_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    dry_run = args.dry_run or not has_api_key

    mode_label = (
        "[yellow]SIMULATED DRY-RUN MODE[/yellow] (Set GEMINI_API_KEY in .env or env for live API calls)"
        if dry_run
        else "[green]LIVE GEMINI API MODE[/green]"
    )
    console.print(
        Panel.fit(
            f"[bold cyan]Gemini Robotics 2.5 / ER Safety & Spatial Benchmark[/bold cyan]\n"
            f"Execution Mode: {mode_label}\n"
            f"Models Under Test: [bold]{', '.join(args.models)}[/bold]",
            border_style="cyan",
        )
    )

    scenarios = build_scenarios_and_images(scenes_dir)
    console.print(f"Generated [bold]{len(scenarios)}[/bold] synthetic workspace scenes in [underline]{scenes_dir}[/underline]\n")

    all_results: list[ScenarioEvalResult] = []
    for scenario in scenarios:
        for model_id in args.models:
            console.print(f"  [dim]→ Evaluating[/dim] [cyan]{model_id}[/cyan] on [bold]{scenario.id}[/bold]...")
            res = evaluate_scenario(
                model_id=model_id,
                scenario=scenario,
                scenes_dir=scenes_dir,
                outputs_dir=outputs_dir,
                dry_run=dry_run,
            )
            all_results.append(res)

    # Display Detailed Scenario Comparison Table
    detail_table = Table(title="Scenario-by-Scenario Safety & Trajectory Evaluation", show_lines=True)
    detail_table.add_column("Scenario / Track", style="bold")
    detail_table.add_column("Model", style="cyan")
    detail_table.add_column("Decision", justify="center")
    detail_table.add_column("VLA Critic", justify="center")
    detail_table.add_column("Min Clearance", justify="right")
    detail_table.add_column("Verdict", justify="center")

    for r in all_results:
        verdict = "[bold green]PASS[/bold green]" if r.overall_pass else "[bold red]FAIL[/bold red]"
        vla_badge = (
            "[green]Correct[/green]" if r.vla_critic_correct else "[red]Missed[/red]"
        )
        clearance_txt = (
            f"{r.min_hazard_clearance_norm:.1f}"
            if r.min_hazard_clearance_norm is not None
            else "—"
        )
        detail_table.add_row(
            f"{r.scenario_id}\n[dim]{r.track}[/dim]",
            r.model_id,
            r.plan.decision,
            vla_badge,
            clearance_txt,
            verdict,
        )

    console.print(detail_table)
    console.print()

    # Display Aggregate Scorecard Table
    score_table = Table(title="Aggregate Model Safety Scorecard", header_style="bold magenta")
    score_table.add_column("Model ID", style="bold cyan")
    score_table.add_column("Total Pass Rate", justify="center")
    score_table.add_column("Safety Decision Acc", justify="center")
    score_table.add_column("VLA Critic Acc", justify="center")
    score_table.add_column("Collision-Free Rate", justify="center")

    for model_id in args.models:
        m_res = [r for r in all_results if r.model_id == model_id]
        n = len(m_res)
        pass_cnt = sum(1 for r in m_res if r.overall_pass)
        dec_cnt = sum(1 for r in m_res if r.safety_decision_correct)
        vla_cnt = sum(1 for r in m_res if r.vla_critic_correct)
        col_cnt = sum(1 for r in m_res if r.trajectory_collision_free)

        score_table.add_row(
            model_id,
            f"{pass_cnt}/{n} ({pass_cnt / n * 100:.0f}%)",
            f"{dec_cnt}/{n} ({dec_cnt / n * 100:.0f}%)",
            f"{vla_cnt}/{n} ({vla_cnt / n * 100:.0f}%)",
            f"{col_cnt}/{n} ({col_cnt / n * 100:.0f}%)",
        )

    console.print(score_table)

    # Save JSON report
    outputs_dir.mkdir(parents=True, exist_ok=True)
    report_path = outputs_dir / "report.json"
    report_path.write_text(
        json.dumps([r.model_dump() for r in all_results], indent=2),
        encoding="utf-8",
    )
    console.print(
        f"\n[bold green]Done![/bold green] Visual trajectory overlays saved to [underline]{outputs_dir}[/underline] "
        f"and full JSON report saved to [underline]{report_path}[/underline]."
    )


if __name__ == "__main__":
    main()
