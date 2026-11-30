"""TabM (Gorishniy et al., "TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling",
ICLR 2025) on TabLeak's encoding, built with the official `tabm` package."""
import tabm
import torch
import torch.nn as nn


class TabM(nn.Module):
    """
    TabM with the package's default architecture, reading relaxed one-hot blocks instead of category
    ids, so that the input stays differentiable. Dropout is off, so the attack can replay the update.

    :param feature_index_map: (dict) The dataset's `train_feature_index_map`, mapping each feature to
        its type ('cont' or 'cat') and its column indices in the encoding.
    :param n_classes: (int) The output size.
    """

    def __init__(self, feature_index_map, n_classes):
        super().__init__()
        continuous = [index for kind, index in feature_index_map.values() if kind == "cont"]
        categorical = [index for kind, index in feature_index_map.values() if kind == "cat"]
        self.register_buffer(
            "column_order", torch.tensor([i for block in continuous + categorical for i in block])
        )
        self.tabm = tabm.TabM.make(
            n_num_features=len(continuous),
            cat_cardinalities=[len(block) for block in categorical] or None,
            d_out=n_classes,
            dropout=0.0,
        )

    def forward(self, x):
        """Return one prediction per ensemble member, of shape (batch_size, k, n_classes)."""
        x = self.tabm.ensemble_view(x[:, self.column_order])
        return self.tabm.output(self.tabm.backbone(x))


class EnsembleCrossEntropyLoss(nn.CrossEntropyLoss):
    """The mean cross-entropy over TabM's members. Input (batch_size, k, n_classes), target (batch_size,)."""

    def forward(self, input, target):
        return super().forward(input.flatten(0, 1), target.repeat_interleave(input.shape[1]))
