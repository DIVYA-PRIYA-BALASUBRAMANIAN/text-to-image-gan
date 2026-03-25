import torch
import matplotlib.pyplot as plt
from models.generator import Generator

noise_dim = 100
text_dim = 50

G = Generator(noise_dim, text_dim)

noise = torch.randn(1, noise_dim)
text = torch.randn(1, text_dim)

image = G(noise, text).detach().numpy().reshape(28, 28)

plt.imshow(image, cmap='gray')
plt.show()