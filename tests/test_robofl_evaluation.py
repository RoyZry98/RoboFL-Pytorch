import json
import runpy
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file


EVAL_DIR = Path(__file__).resolve().parents[1] / "evaluation" / "RoboTwin"


def test_evaluation_runs_never_reuse_results(tmp_path):
    results = runpy.run_path(str(EVAL_DIR / "results.py"))
    first, second = (results["create_run_directory"](tmp_path) for _ in range(2))
    for directory, checkpoint, config, count in (
        (first, "model-a", "demo_randomized", 1),
        (second, "model-b", "demo_clean", 0),
    ):
        tasks = [{"task_name": "example", "num_success": count, "num_test": 1, "success_rate": float(count)}]
        results["write_results"](
            directory, checkpoint=checkpoint, task_config=config, seed=0,
            instruction_type="unseen", requested_task_count=2, episodes_per_task=1, tasks=tasks,
        )

    assert first != second
    assert json.loads((first / "eval_results.json").read_text())["total_success"] == 1
    report = json.loads((second / "eval_results.json").read_text())
    assert (report["checkpoint"], report["task_config"], report["total_success"], report["total_test"]) == (
        "model-b", "demo_clean", 0, 1,
    )
    assert report["requested_task_count"] == 2 and report["num_tasks"] == 1
    assert "model-a" not in (second / "results.md").read_text()


@pytest.mark.parametrize("prefix", ["model.", ""])
def test_checkpoint_requires_adapter_and_action_weights(tmp_path, prefix):
    load_weights = runpy.run_path(str(EVAL_DIR / "checkpoint.py"))["load_checkpoint_weights"]
    policy = torch.nn.Module()
    policy.model = torch.nn.Module()
    policy.model.lora_router = torch.nn.Parameter(torch.zeros(2))
    policy.model.state_proj_router = torch.nn.Parameter(torch.zeros(2))
    policy.model.action_in_proj = torch.nn.Linear(2, 2)
    checkpoint = tmp_path / "weights.safetensors"
    state = {
        prefix + "lora_router": torch.ones(2),
        prefix + "state_proj_router": torch.ones(2),
        prefix + "action_in_proj.weight": torch.ones(2, 2),
    }
    original_bias = policy.model.action_in_proj.bias.detach().clone()
    save_file(state, str(checkpoint))
    load_weights(policy, checkpoint)
    torch.testing.assert_close(policy.model.lora_router, torch.ones(2))
    torch.testing.assert_close(policy.model.state_proj_router, torch.ones(2))
    torch.testing.assert_close(policy.model.action_in_proj.weight, torch.ones(2, 2))
    torch.testing.assert_close(policy.model.action_in_proj.bias, original_bias)

    for required in state:
        save_file({k: v for k, v in state.items() if k != required}, str(checkpoint))
        with pytest.raises(RuntimeError, match=required.removeprefix(prefix)):
            load_weights(policy, checkpoint)
