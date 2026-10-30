"""Classification head and the encoder + head wrapper."""

from torch import nn

from src.models.base import BaseEncoder
from src.models.registry import build_encoder


class ClassificationHead(nn.Module):
    """Pooled features -> class logits.

    The head is deliberately tiny and separate from the encoder: after
    training, only the encoder is reused by colorization and captioning.
    """

    def __init__(self, in_features, num_classes, dropout=0.3, hidden_dim=0):
        super().__init__()
        layers = [nn.Dropout(dropout)]
        if hidden_dim > 0:
            layers += [
                nn.Linear(in_features, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            ]
        else:
            layers.append(nn.Linear(in_features, num_classes))
        self.net = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


class Classifier(nn.Module):
    """encoder -> head. Works with *any* ``BaseEncoder``."""

    def __init__(self, encoder: BaseEncoder, head: ClassificationHead,
                 encoder_recipe: dict | None = None):
        super().__init__()
        self.encoder = encoder
        self.head = head
        # {"name": ..., "params": {...}} -> lets checkpoints be rebuilt later.
        self.encoder_recipe = encoder_recipe or {"name": None, "params": {}}

    def forward(self, x):
        return self.head(self.encoder(x))

    @property
    def gradcam_layer(self):
        return self.encoder.gradcam_layer


def build_classifier(encoder_name, encoder_params, num_classes,
                     head_dropout=0.3, head_hidden_dim=0) -> Classifier:
    encoder = build_encoder(encoder_name, **(encoder_params or {}))
    head = ClassificationHead(
        encoder.feature_dim, num_classes, head_dropout, head_hidden_dim
    )
    recipe = {"name": encoder_name, "params": dict(encoder_params or {})}
    return Classifier(encoder, head, recipe)
