import torch
import torch.nn as nn
import torchvision.models as models

class UncertaintyResNet(nn.Module):
    def __init__(self):
        super(UncertaintyResNet, self).__init__()
        
        self.model = models.resnet18(pretrained=True)
        
        # Add dropout before final layer
        num_features = self.model.fc.in_features
        
        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(num_features, 2)
        )

    def forward(self, x):
        return self.model(x)