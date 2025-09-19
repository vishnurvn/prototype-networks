import torch

from data_loaders import MNISTPrototypeDataset


def test_mnist_prototype_dataset():
    N_SUPPORT, N_QUERY = 4, 1
    ds = MNISTPrototypeDataset("data/emnist/train.csv", N_SUPPORT, N_QUERY)
    first_item = ds[0]
    assert len(first_item) == 3
    assert len(first_item[0]) == N_SUPPORT
    assert len(first_item[1]) == N_QUERY


def test_mnist_prototype_dataset_shuffle():
    N_SUPPORT, N_QUERY = 4, 1
    ds = MNISTPrototypeDataset("data/emnist/train.csv", N_SUPPORT, N_QUERY)
    first_item = ds[0]
    ds.shuffle_data()
    after_shuffle = ds[0]
    assert not torch.allclose(first_item[0][0], after_shuffle[0][0])
