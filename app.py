from flask import Flask, render_template, request
import torch
import matplotlib.pyplot as plt
import os

from models.generator import Generator

app = Flask(__name__)

noise_dim = 100
text_dim = 50

G = Generator(noise_dim, text_dim)

if os.path.exists("generator.pth"):
    G.load_state_dict(torch.load("generator.pth", map_location="cpu"))

G.eval()


def text_to_tensor(text):
    vec = torch.zeros(1, text_dim)
    words = text.lower().split()

    for i, word in enumerate(words[:text_dim]):
        vec[0][i] = (ord(word[0]) % 10) / 10

    return vec


@app.route("/", methods=["GET", "POST"])
def index():
    image_path = None

    if request.method == "POST":
        text = request.form["text"]

        noise = torch.randn(1, noise_dim)
        text_vec = text_to_tensor(text)

        with torch.no_grad():
            image = G(noise, text_vec).numpy().reshape(28, 28)

        image = (image + 1) / 2

        plt.imshow(image, cmap='gray', interpolation='nearest')
        plt.axis('off')

        image_path = "static/output.png"
        plt.savefig(image_path)
        plt.close()

    return render_template("index.html", image=image_path)


if __name__ == "__main__":
    app.run(debug=True)