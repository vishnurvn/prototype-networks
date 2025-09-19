import lightning as pl
import timm
import torch
import torch.linalg as la
import torch.nn as nn
from torchmetrics import MetricCollection

from losses import prototype_loss
from metrics import PrototypeDistanceMetric


class MNISTClassifier(pl.LightningModule):
    def __init__(
        self, n_support, n_query, learning_rate, embedding_size=64
    ) -> None:
        super().__init__()
        self.first_layer = nn.Conv2d(1, 3, kernel_size=1)
        self.backbone = timm.create_model(
            "resnetv2_18", pretrained=True, num_classes=embedding_size
        )
        self.model = nn.Sequential(self.first_layer, self.backbone)
        self.n_support = n_support
        self.n_query = n_query
        metric_collection = MetricCollection(
            {
                "similar": PrototypeDistanceMetric(
                    self.n_support, self.n_query, "similar"
                ),
                "dissimilar": PrototypeDistanceMetric(
                    self.n_support, self.n_query, "similar"
                ),
            }
        )
        self.train_metrics = metric_collection.clone(postfix="/train")
        self.val_metrics = metric_collection.clone(postfix="/val")
        self.test_metrics = metric_collection.clone(postfix="/test")
        self.lr = learning_rate

    def forward(self, x):
        out = self.model(x)
        norm = la.norm(out, dim=0)
        return out / norm

    def training_step(self, batch, _):
        support_batch, query_batch, labels = batch
        support_embeddings = self(support_batch)
        query_embeddings = self(query_batch)
        loss = prototype_loss(
            support_embeddings,
            query_embeddings,
            labels,
            self.n_support,
            self.n_query,
        )
        self.log("loss/train", loss, batch_size=4, prog_bar=True)
        metrics = self.train_metrics(
            support_embeddings, query_embeddings, labels
        )
        self.log_dict(
            metrics, on_epoch=True, prog_bar=False, batch_size=4, on_step=False
        )
        return loss

    def validation_step(self, batch, _):
        support_batch, query_batch, labels = batch
        support_embeddings = self(support_batch)
        query_embeddings = self(query_batch)
        loss = prototype_loss(
            support_embeddings,
            query_embeddings,
            labels,
            self.n_support,
            self.n_query,
        )
        self.log("loss/val", loss, batch_size=4, prog_bar=True)
        metrics = self.val_metrics(support_embeddings, query_embeddings, labels)
        self.log_dict(
            metrics, on_epoch=True, prog_bar=False, batch_size=4, on_step=False
        )

    def test_step(self, batch, _):
        support_batch, query_batch, labels = batch
        support_embeddings = self(support_batch)
        query_embeddings = self(query_batch)
        loss = prototype_loss(
            support_embeddings,
            query_embeddings,
            labels,
            self.n_support,
            self.n_query,
        )
        self.log("loss/test", loss, batch_size=4, prog_bar=True)
        metrics = self.test_metrics(
            support_embeddings, query_embeddings, labels
        )
        self.log_dict(
            metrics, on_epoch=True, prog_bar=False, batch_size=4, on_step=False
        )

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer
