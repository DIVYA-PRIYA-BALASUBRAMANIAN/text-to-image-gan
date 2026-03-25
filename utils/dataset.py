import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms

class TextImageDataset(Dataset):
    def __init__(self, image_dir, caption_file):
        self.image_dir = image_dir

        self.transform = transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.Grayscale(),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

        self.data = []
        with open(caption_file, 'r') as f:
            for line in f:
                img, caption = line.strip().split(',')
                self.data.append((img, caption))

    def encode_caption(self, caption):
        vec = torch.zeros(50)
        words = caption.lower().split()

        for i, word in enumerate(words[:50]):
            vec[i] = (ord(word[0]) % 10) / 10   # better encoding

        return vec

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name, caption = self.data[idx]

        img_path = os.path.join(self.image_dir, img_name)
        image = Image.open(img_path).convert("L")
        image = self.transform(image)

        caption_vec = self.encode_caption(caption)

        return image.view(-1), caption_vec