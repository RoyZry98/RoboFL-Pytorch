"""Exercise real eight-rank client groups without allocating a VLA model."""
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lerobot.scripts.lerobot_fl_robotwin import run_local_training
from lerobot.utils.grouped_client import (
    average_client_metrics, client_sampler, create_client_group,
    cycle_client_batches, validate_client_gpus, wrap_client_policy,
)


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(1, 1, bias=False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(1, 1, bias=False)})
        self.lora_A["default"].weight.requires_grad_(False)

    def forward(self, batch):
        x, y = batch
        loss = (self.lora_B["default"](self.lora_A["default"](x)) - y).square().mean()
        return loss, {}


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                            world_size=8, timeout=timedelta(seconds=90))
    group, client_id, group_rank = create_client_group()
    assert client_id == rank % 4 and group_rank == rank // 4
    assert average_client_metrics({"loss": rank}, group, torch.device("cpu")) == {"loss": client_id + 2.0}
    torch.manual_seed(10 + client_id)
    policy = TinyPolicy()
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
    x = torch.arange(17, dtype=torch.float32).reshape(-1, 1) / 17
    dataset = torch.utils.data.TensorDataset(x, x * 0.5)
    sampler = client_sampler(dataset, group_rank, 42)
    dl = torch.utils.data.DataLoader(dataset, batch_size=4, sampler=sampler)
    wrapped = wrap_client_policy(policy, group)
    cfg = SimpleNamespace(batch_size=8, policy=SimpleNamespace(type="tiny"),
                          optimizer=SimpleNamespace(grad_clip_norm=1.0))
    with patch("torch.cuda.reset_peak_memory_stats"), patch("torch.cuda.reset_accumulated_memory_stats"):
        result = run_local_training(wrapped, cycle_client_batches(dl), optimizer, cfg,
                                    {"local_steps": 3, "local_epochs": 1, "log_freq": 200})
    assert result["metrics"]["loss"] > 0
    assert "lora_A.default.weight" in result["model_state"]
    states = [None, None]
    dist.all_gather_object(states, result["model_state"], group=group)
    for key in states[0]:
        torch.testing.assert_close(states[0][key], states[1][key], rtol=0, atol=0)
    dist.destroy_process_group()


def test_eight_rank_grouped_client_training(tmp_path):
    mp.start_processes(_worker, args=(f"file://{tmp_path / 'gloo'}",), nprocs=8,
                       join=True, start_method="fork")


@pytest.mark.parametrize("args", [(0, 8, 4, 4, 32), (3, 8, 4, 4, 32),
                                 (2, 4, 4, 4, 32), (2, 8, 4, 4, 31)])
def test_invalid_grouped_configuration(args):
    with pytest.raises(ValueError):
        validate_client_gpus(*args)
