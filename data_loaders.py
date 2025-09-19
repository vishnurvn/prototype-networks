from collections import defaultdict

import cv2
import pandas as pd
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset


def internal_transforms(np_1d_array: NDArray):
    np_array = np_1d_array.reshape(28, 28)
    np_array = cv2.rotate(np_array, cv2.ROTATE_90_CLOCKWISE)
    np_array = cv2.flip(np_array, 1)
    return torch.tensor(np_array).unsqueeze(0)


class MNISTPrototypeDataset(Dataset):
    def __init__(self, file_path, n_support, n_query, transforms=None) -> None:
        self._df = pd.read_csv(file_path, index_col=0)
        self.n_support = n_support
        self.n_query = n_query
        self.shuffle_data()
        self.transforms = transforms

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        samples, index = self.data[index]
        sample_tensors = []

        for item in samples:
            im_tensor = internal_transforms(item)
            if self.transforms is not None:
                im_tensor = self.transforms(im_tensor)
            sample_tensors.append(im_tensor)
        return (
            torch.stack(sample_tensors[0 : self.n_support], dim=0) / 255.0,
            torch.stack(sample_tensors[self.n_support :]) / 255.0,
            index,
        )

    def shuffle_data(self) -> None:
        self._df = self._df.sample(frac=1).reset_index(drop=True)
        labels = self._df["label"].values
        pixel_data = self._df.drop("label", axis=1).values
        class_map = defaultdict(list)
        data = []

        for label, pixel_values in zip(labels, pixel_data):
            items = class_map.get(label, [])
            if len(items) >= self.n_support + self.n_query:
                data.append((items, label))
                class_map[label].clear()
            class_map[label].append(pixel_values)
        self.data = data.copy()


def collate(batch):
    support_tensors = []
    query_tensors = []
    indices = []
    for support, query, index in batch:
        support_tensors.append(support)
        query_tensors.append(query)
        indices.append(index)
    return (
        torch.vstack(support_tensors),
        torch.vstack(query_tensors),
        torch.tensor(indices),
    )
