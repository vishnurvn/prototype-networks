import torch

from losses import prototype_loss


def test_prototype_loss():
    dtype = torch.float32
    support = torch.tensor([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=dtype)
    query = torch.tensor([[1, 0], [0, 1]], dtype=dtype)
    klasses = torch.tensor([0, 1])
    n_support, n_query = 2, 1
    loss = prototype_loss(support, query, klasses, n_support, n_query)

    const = torch.tensor(2, dtype=dtype).sqrt()
    expected = torch.log(torch.exp(-const) + torch.exp(-const)) / 3
    assert loss == expected


def test_prototype_loss_same_support():
    dtype = torch.float32
    support = torch.tensor([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=dtype)
    query = torch.tensor([[1, 0], [0, 1]], dtype=dtype)
    klasses = torch.tensor([0, 0])
    n_support, n_query = 2, 1
    loss = prototype_loss(support, query, klasses, n_support, n_query)

    expected = (
        torch.tensor(2, dtype=dtype).sqrt() * 2
        + torch.tensor(0, dtype=dtype) * 2  # extra for no confusion
    ) / 3
    assert loss == expected
