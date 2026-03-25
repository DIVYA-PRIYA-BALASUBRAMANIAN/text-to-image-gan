import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, noise_dim, text_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(noise_dim + text_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 784),
            nn.Tanh()
        )

    def forward(self, noise, text):
        x = torch.cat((noise, text), dim=1)
        return self.model(x)