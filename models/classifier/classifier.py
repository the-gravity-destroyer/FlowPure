import wandb
from .resnet18 import ResNet18
from .densenet121 import DenseNet121
import torch
import torch.nn as nn
import lightning as pl
from torchmetrics.classification import MulticlassConfusionMatrix, MulticlassF1Score
import matplotlib.pyplot as plt
import seaborn as sns


class Classifier(pl.LightningModule):
    def __init__(self, config, num_classes, class_weights=None):
        super().__init__()
        self.save_hyperparameters(ignore=["class_weights"])
        self.config = config
        self.num_classes = num_classes

        if config['model']['type'] == 'densenet':
            self.model = DenseNet121(self.num_classes)
        elif config['model']['type'] == 'resnet':
            self.model = ResNet18(self.num_classes)

        self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        self.lr = config['training']['learning_rate']
        self.weight_decay = config['training']['weight_decay']

        self.conf_matrix = MulticlassConfusionMatrix(num_classes=self.num_classes)
        self.val_f1_macro = MulticlassF1Score(num_classes=self.num_classes, average="macro")
        self.test_f1_macro = MulticlassF1Score(num_classes=self.num_classes, average="macro")

        norm = config['model'].get('normalize')  
        if norm:
            self.register_buffer("mean", torch.tensor(norm["mean"]).view(1, -1, 1, 1))
            self.register_buffer("std",  torch.tensor(norm["std"]).view(1, -1, 1, 1))
        self.normalize = norm is not None


    def forward(self, x):
        if self.normalize:
            x = (x - self.mean) / self.std
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)

        _, preds = torch.max(logits, 1)
        acc = (preds == labels).float().mean()

        self.conf_matrix.update(preds, labels)
        self.val_f1_macro.update(preds, labels)

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_acc", acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_validation_epoch_end(self):
        self.log("val_f1_macro", self.val_f1_macro.compute(), prog_bar=True)
        self.val_f1_macro.reset()

        cm = self.conf_matrix.compute().cpu().numpy()
        fig, ax = plt.subplots(figsize=(10, 10))
        annot = self.num_classes <= 20
        sns.heatmap(cm, annot=annot, fmt=".2f", ax=ax, cmap="Blues", vmin=0, vmax=1)
        ax.set_xlabel('Predicted labels')
        ax.set_ylabel('True labels')
        self.logger.experiment.log({
            "Confusion Matrix": wandb.Image(fig),
            "global_step": self.current_epoch
        })
        plt.close(fig)
        self.conf_matrix.reset()

    def test_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)

        _, preds = torch.max(logits, 1)
        acc = (preds == labels).float().mean()
        self.test_f1_macro.update(preds, labels)

        self.log("test_loss", loss, on_step=False, on_epoch=True)
        self.log("test_acc", acc, on_step=False, on_epoch=True)
        return loss

    def on_test_epoch_end(self):
        self.log("test_f1_macro", self.test_f1_macro.compute())
        self.test_f1_macro.reset()

    def configure_optimizers(self):
        t = self.config['training']
        if t.get('optimizer', 'sgd') == 'sgd':
            opt = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.9,
                                nesterov=True, weight_decay=self.weight_decay)
        else:
            opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.trainer.max_epochs)
        return {"optimizer": opt, "lr_scheduler": sched}