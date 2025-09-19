import lightning as pl
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, random_split

from data_loaders import MNISTPrototypeDataset, collate
from models import MNISTClassifier


def train():
    N_SUPPORT = 4
    N_QUERY = 1
    TRAIN_SPLIT = 0.8
    LR = 1e-3
    BATCH_SIZE = 8

    pl.seed_everything(42)
    model = MNISTClassifier(N_SUPPORT, N_QUERY, LR)
    train_val_ds = MNISTPrototypeDataset(
        "data/emnist/train.csv", N_SUPPORT, N_QUERY
    )
    total_len = len(train_val_ds)
    train_split = int(TRAIN_SPLIT * total_len)
    val_split = total_len - train_split

    train_ds, val_ds = random_split(train_val_ds, [train_split, val_split])
    test_ds = MNISTPrototypeDataset("data/emnist/test.csv", N_SUPPORT, N_QUERY)

    train_loader = DataLoader(
        train_ds,
        collate_fn=collate,
        batch_size=BATCH_SIZE,
        num_workers=3,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds,
        collate_fn=collate,
        batch_size=BATCH_SIZE,
        num_workers=2,
        persistent_workers=True,
    )
    test_loader = DataLoader(
        test_ds,
        collate_fn=collate,
        batch_size=BATCH_SIZE,
        num_workers=1,
        persistent_workers=True,
    )

    logger = TensorBoardLogger("tb_logs", name="prototype")
    trainer = pl.Trainer(logger=logger, max_epochs=100)
    trainer.fit(
        model, train_dataloaders=train_loader, val_dataloaders=val_loader
    )
    trainer.test(model, dataloaders=test_loader)


if __name__ == "__main__":
    train()
