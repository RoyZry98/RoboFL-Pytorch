import torch

from lerobot.utils.robofl_utils import (
    foresight_consensus,
    path_consensus_expert_weights,
    smooth_and_impute_pcea_weights,
    three_path_consensus,
)


EPS = 1e-8


def test_fard_reliability_vanishes_for_uninformative_or_disagreeing_teachers():
    uniform = torch.full((1, 4), 0.25)
    _, agreement, specificity, reliability = foresight_consensus(uniform, uniform, EPS)
    torch.testing.assert_close(agreement, torch.ones_like(agreement))
    torch.testing.assert_close(specificity, torch.zeros_like(specificity), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(reliability, torch.zeros_like(reliability), atol=1e-6, rtol=0.0)

    q_und = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    q_gen = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    _, _, _, reliability = foresight_consensus(q_und, q_gen, EPS)
    assert reliability.item() < 1e-3


def test_fard_reliability_is_high_for_specific_agreement():
    distribution = torch.tensor([[0.97, 0.01, 0.01, 0.01]])
    teacher, agreement, specificity, reliability = foresight_consensus(distribution, distribution, EPS)
    torch.testing.assert_close(teacher, distribution)
    torch.testing.assert_close(agreement, torch.ones_like(agreement))
    assert specificity.item() > 0.85
    torch.testing.assert_close(reliability, specificity)


def test_pcea_uses_pure_hellinger_barycenter_without_fedavg_blending():
    peaked = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    scores = three_path_consensus(peaked, peaked, peaked, EPS).sum(dim=0)
    weights, agreement = path_consensus_expert_weights(scores, torch.tensor(1.0))
    assert agreement.item() > 0.99
    assert weights.argmax().item() == 0
    assert weights[0].item() > 0.99

    q_und = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    q_gen = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    q_act = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
    scores = three_path_consensus(q_und, q_gen, q_act, EPS).sum(dim=0)
    weights, agreement = path_consensus_expert_weights(scores, torch.tensor(1.0))
    assert agreement.item() > 0.0
    torch.testing.assert_close(weights, torch.tensor([1 / 3, 1 / 3, 1 / 3, 0.0]))
    assert not torch.allclose(weights, torch.full((4,), 0.25))


def test_pcea_hierarchical_smoothing_uses_global_path_consensus_not_uniform_weights():
    raw_a = torch.tensor([0.9, 0.1])
    raw_b = torch.tensor([0.7, 0.3])
    completed, missing, global_consensus = smooth_and_impute_pcea_weights(
        {
            "layer_a": raw_a,
            "layer_b": raw_b,
        },
        {"layer_a", "layer_b", "layer_c"},
        {"layer_a": 0.9, "layer_b": 0.5},
    )

    assert missing == ["layer_c"]
    expected_global = torch.tensor([(0.9 * 0.9 + 0.5 * 0.7) / 1.4, (0.9 * 0.1 + 0.5 * 0.3) / 1.4])
    torch.testing.assert_close(global_consensus, expected_global)
    torch.testing.assert_close(completed["layer_c"], expected_global)
    assert completed["layer_a"][0] < raw_a[0]
    assert completed["layer_a"][0] > expected_global[0]
    assert completed["layer_b"][0] > raw_b[0]
    assert completed["layer_b"][0] < expected_global[0]
    assert not torch.allclose(completed["layer_c"], torch.tensor([0.5, 0.5]))
