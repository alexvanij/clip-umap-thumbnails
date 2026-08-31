"""
CLIP-UMAP visual clustering of video thumbnails.

Encodes a folder of thumbnail images with OpenAI's CLIP (ViT-B/32),
reduces the embeddings to 2D with UMAP, and produces:
  1. an interactive scatter plot (Plotly) for exploration
  2. a high-resolution image-scatter mosaic (Matplotlib) for publication

Used in my PhD dissertation (Ch. 8) to map visual clusters of Thai
political media thumbnails and identify recurring aesthetic/identity
patterns across outlets.
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import open_clip
import plotly.express as px
import torch
import umap
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
IMAGE_DIR = "thumbnails"  # folder containing your .jpg thumbnails
OUTPUT_PNG = "clip_umap_mosaic.png"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_images(image_dir: str) -> list[str]:
    images = glob.glob(os.path.join(image_dir, "*.jpg"))
    if not images:
        raise FileNotFoundError(f"No .jpg files found in '{image_dir}'")
    return images


def embed_images(images: list[str]) -> np.ndarray:
    """Encode each image with CLIP ViT-B/32 and return an (N, D) array."""
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai"
    )
    model.to(DEVICE)
    model.eval()

    embeddings = []
    for img_path in tqdm(images, desc="Embedding images"):
        img = Image.open(img_path).convert("RGB")
        img = preprocess(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            feat = model.encode_image(img)
        embeddings.append(feat.cpu().numpy().flatten())

    return np.array(embeddings)


def reduce_to_2d(embeddings: np.ndarray) -> np.ndarray:
    reducer = umap.UMAP(random_state=42)
    return reducer.fit_transform(embeddings)


def plot_interactive(embedding_2d: np.ndarray, images: list[str]) -> None:
    fig = px.scatter(
        x=embedding_2d[:, 0],
        y=embedding_2d[:, 1],
        hover_name=images,
    )
    fig.show()


def plot_mosaic(
    embedding_2d: np.ndarray, images: list[str], output_path: str
) -> None:
    """Save a high-resolution mosaic where each point is the actual thumbnail."""
    x = embedding_2d[:, 0]
    y = embedding_2d[:, 1]
    x = (x - x.min()) / (x.max() - x.min())
    y = (y - y.min()) / (y.max() - y.min())

    fig, ax = plt.subplots(figsize=(20, 20))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    for i, img_path in enumerate(images):
        try:
            img = Image.open(img_path).resize((70, 70))
            imagebox = OffsetImage(img, zoom=1)
            ab = AnnotationBbox(imagebox, (x[i], y[i]), frameon=False)
            ax.add_artist(ab)
        except Exception:
            continue

    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()
    print(f"Saved mosaic to: {os.path.abspath(output_path)}")


def main() -> None:
    images = load_images(IMAGE_DIR)
    print(f"Found {len(images)} images")

    embeddings = embed_images(images)
    embedding_2d = reduce_to_2d(embeddings)

    plot_interactive(embedding_2d, images)
    plot_mosaic(embedding_2d, images, OUTPUT_PNG)


if __name__ == "__main__":
    main()
