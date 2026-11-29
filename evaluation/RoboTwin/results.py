import json
from pathlib import Path
from tempfile import mkdtemp


def create_run_directory(root: Path) -> Path:
    root = root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix="run-", dir=root))


def write_results(
    run_dir: Path,
    *,
    checkpoint: str,
    task_config: str,
    seed: int,
    instruction_type: str,
    requested_task_count: int,
    episodes_per_task: int,
    tasks: list[dict],
) -> dict:
    """Write the completed tasks from this invocation, never from disk."""
    successes = sum(task["num_success"] for task in tasks)
    trials = sum(task["num_test"] for task in tasks)
    rate = successes / trials if trials else 0.0
    report = {
        "checkpoint": checkpoint,
        "task_config": task_config,
        "seed": seed,
        "instruction_type": instruction_type,
        "requested_task_count": requested_task_count,
        "episodes_per_task": episodes_per_task,
        "num_tasks": len(tasks),
        "total_success": successes,
        "total_test": trials,
        "overall_success_rate": rate,
        "tasks": tasks,
    }
    lines = [
        "# RoboFL evaluation",
        "",
        f"- Checkpoint: `{checkpoint}`",
        f"- Task configuration: `{task_config}`",
        f"- Seed: {seed}; instruction split: `{instruction_type}`",
        f"- Completed tasks: {len(tasks)}/{requested_task_count}",
        f"- Episodes per task: {episodes_per_task}",
        f"- Successful episodes: {successes}/{trials} ({rate:.2%})",
        "",
        "| Task | Successful episodes | Success rate |",
        "| --- | ---: | ---: |",
    ]
    for task in tasks:
        lines.append(
            f"| {task['task_name']} | {task['num_success']}/{task['num_test']} | "
            f"{task['success_rate']:.2%} |"
        )
    for name, content in (
        ("eval_results.json", json.dumps(report, indent=2) + "\n"),
        ("results.md", "\n".join(lines) + "\n"),
    ):
        tmp = run_dir / f".{name}.tmp"
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(run_dir / name)
    return report
