import torch
import torch.nn as nn

class Discriminator(nn.Module):
    def __init__(self, text_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(784 + text_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, image, text):
        x = torch.cat((image, text), dim=1)
        return self.model(x)