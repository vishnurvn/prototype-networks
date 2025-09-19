import torch

from metrics import PrototypeDistanceMetric


def test_prototype_distance_metric_similar():
    metric = PrototypeDistanceMetric(4, 1, condition="similar")
    support_embs = torch.zeros((16, 2))
    ref_embs = torch.zeros((4, 2))
    metric.update(support_embs, ref_embs, klasses=torch.tensor([1, 2, 3, 4]))
    out = metric.compute()
    assert float(out) == 0.0


def test_prototype_distance_metric_dissimilar():
    metric = PrototypeDistanceMetric(2, 1, condition="dissimilar")
    support_embs = torch.tensor(
        [[1, 0], [1, 0], [-1, 0], [-1, 0]], dtype=torch.float32
    )
    ref_embs = torch.tensor([[1, 0], [-1, 0]], dtype=torch.float32)
    metric.update(support_embs, ref_embs, klasses=torch.tensor([0, 1]))
    out = metric.compute()
    assert float(out) == 2.0
