"""
sampler.py

Description: Contains implementations of sampling methods
"""

# Standard libraries
from typing import Callable

# Non-standard libraries
import pandas as pd
import torch
import torchvision


################################################################################
#                                   Classes                                    #
################################################################################
# NOTE: Modified from https://github.com/ufoym/imbalanced-dataset-sampler
class ImbalancedDatasetSampler(torch.utils.data.sampler.Sampler):
    """
    ImbalancedDatasetSampler class

    Note
    ----
    Used to sample equally from each class in an imbalanced dataset
    """

    def __init__(
        self,
        dataset,
        labels: list = None,
        indices: list = None,
        num_samples: int = None,
        callback_get_label: Callable = None,
    ):
        """
        Initialize the ImbalancedDatasetSampler.

        Parameters
        ----------
        dataset : torch.utils.data.Dataset
            The dataset to sample from.
        labels : list, optional
            List of labels for the dataset samples. If not provided, labels will be
            inferred from the dataset.
        indices : list, optional
            List of indices to sample from. If not provided, all indices in the
            dataset will be considered.
        num_samples : int, optional
            Number of samples to draw. If not provided, the number of samples will
            be equal to the number of indices.
        callback_get_label : Callable, optional
            A callback function to obtain the label of a given Dataset instance.

        Notes
        -----
        The sampler assigns weights inversely proportional to the class frequency
        to address class imbalance in the dataset.
        """
        # if indices is not provided, all elements in the dataset will be considered
        self.indices = list(range(len(dataset))) if indices is None else indices

        # define custom callback
        self.callback_get_label = callback_get_label

        # if num_samples is not provided, draw `len(indices)` samples in each iteration
        self.num_samples = len(self.indices) if num_samples is None else num_samples

        # distribution of classes in the dataset
        df = pd.DataFrame()
        df["label"] = self._get_labels(dataset) if labels is None else labels
        df.index = self.indices
        df = df.sort_index()

        label_to_count = df["label"].value_counts()

        weights = 1.0 / label_to_count[df["label"]]

        self.weights = torch.DoubleTensor(weights.to_list())

    def _get_labels(self, dataset):
        if self.callback_get_label:
            return self.callback_get_label(dataset)
        elif isinstance(dataset, torch.utils.data.TensorDataset):
            return dataset.tensors[1]
        elif isinstance(dataset, torchvision.datasets.MNIST):
            return dataset.train_labels.tolist()
        elif isinstance(dataset, torchvision.datasets.ImageFolder):
            return [x[1] for x in dataset.imgs]
        elif isinstance(dataset, torchvision.datasets.DatasetFolder):
            return dataset.samples[:][1]
        elif isinstance(dataset, torch.utils.data.Subset):
            return dataset.dataset.imgs[:][1]
        elif isinstance(dataset, torch.utils.data.Dataset):
            return dataset.get_labels()
        else:
            raise NotImplementedError

    def __iter__(self):
        return (self.indices[i] for i in torch.multinomial(self.weights, self.num_samples, replacement=True))

    def __len__(self):
        return self.num_samples


class InfiniteDatasetSampler(torch.utils.data.sampler.RandomSampler):
    """
    InfiniteDatasetSampler

    Note
    ----
    A simple wrapper around torch.utils.data.sampler.RandomSampler that specifies
    sampling with replacement.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, replacement=True)
