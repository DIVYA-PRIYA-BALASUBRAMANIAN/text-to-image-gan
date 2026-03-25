import torch
from torch.utils.data import DataLoader
from models.generator import Generator
from models.discriminator import Discriminator
from utils.dataset import TextImageDataset

noise_dim = 100
text_dim = 50
batch_size = 16
epochs = 200

dataset = TextImageDataset("data/images", "data/captions.txt")
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

G = Generator(noise_dim, text_dim)
D = Discriminator(text_dim)

criterion = torch.nn.BCELoss()
optimizer_G = torch.optim.Adam(G.parameters(), lr=0.0002)
optimizer_D = torch.optim.Adam(D.parameters(), lr=0.0002)

for epoch in range(epochs):
    for real_images, captions in loader:

        batch_size = real_images.size(0)

        real_labels = torch.ones(batch_size, 1)
        fake_labels = torch.zeros(batch_size, 1)

        # Train Discriminator
        noise = torch.randn(batch_size, noise_dim)
        fake_images = G(noise, captions)

        real_loss = criterion(D(real_images, captions), real_labels)
        fake_loss = criterion(D(fake_images.detach(), captions), fake_labels)

        D_loss = real_loss + fake_loss

        optimizer_D.zero_grad()
        D_loss.backward()
        optimizer_D.step()

        # Train Generator
        fake_loss = criterion(D(fake_images, captions), real_labels)

        optimizer_G.zero_grad()
        fake_loss.backward()
        optimizer_G.step()

    print(f"Epoch {epoch+1} done")

torch.save(G.state_dict(), "generator.pth")
print("✅ Model saved!")