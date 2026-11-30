"""The architectures the constrained-inversion experiments can attack, selected by name."""
import torch.nn as nn

from .fully_connected import FullyConnected
from .residual import ResNet
from .tabm import EnsembleCrossEntropyLoss, TabM

# Each builder takes the dataset and a layer layout ending in the number of classes.
NETWORKS = {
    "fc": lambda dataset, layout: FullyConnected(dataset.num_features, layout),
    "resnet": lambda dataset, layout: ResNet(dataset.num_features, layout),
    "tabm": lambda dataset, layout: TabM(dataset.train_feature_index_map, layout[-1]),
}

# The loss a client trains an architecture with, where it is not plain cross-entropy.
CRITERIA = {
    "tabm": EnsembleCrossEntropyLoss,
}


def build_network(name, dataset, layout):
    """Instantiate the attacked architecture `name` for the encoding of `dataset`."""
    return NETWORKS[name](dataset, list(layout))


def training_criterion(name):
    """The loss the client trains `name` with."""
    return CRITERIA.get(name, nn.CrossEntropyLoss)()
