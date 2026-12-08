import torch
import torch.nn as nn
from torchvision.models import densenet121

class DenseNet121(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        densenet = densenet121(weights=None)

        densenet.features.conv0 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        densenet.features.pool0 = nn.Identity()  

        self.features = densenet.features  
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(in_features=1024, out_features=num_classes, bias=True)

    def forward(self, x):
        out = self.features(x)
        out = nn.functional.relu(out, inplace=True)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out