# CLIP-UMAP Thumbnail Clustering

Visual clustering pipeline for analyzing large sets of video thumbnails
using CLIP image embeddings and UMAP dimensionality reduction.

## What it does

1. Loads a folder of thumbnail images.
2. Encodes each image with OpenAI's CLIP model (ViT-B/32).
3. Reduces the resulting embeddings to 2D using UMAP.
4. Outputs:
   - an interactive Plotly scatter plot for exploration, and
   - a high-resolution image mosaic (PNG) where each point on the plot
     is replaced by the actual thumbnail, for use in publications.

## Context

Developed for my PhD dissertation (*Communicating Thainess: Journalistic
Practices, News Production and Political Communication during Thailand's
2023 General Election*, Université Le Havre Normandie), where it was used
to map visual/aesthetic clusters across thumbnails from Thai political
media outlets and identify recurring patterns tied to the construction
of national identity ("Thainess") in political news coverage.

## Usage

```bash
pip install -r requirements.txt
```

Put your `.jpg` thumbnails in a folder named `thumbnails/` (or edit
`IMAGE_DIR` in the script), then run:

```bash
python clip_umap_thumbnails.py
```

## Notes / roadmap

This is a working research script, not a packaged library. Planned
extensions include:
- temporal frame sampling within videos (rather than static thumbnails only)
- CLAP audio embeddings to bring tone/music/pacing into the same
  analytic space as image and text
- early- vs. late-fusion comparison across modalities

## Author

Alexandra Colombier Vanijaka — PhD candidate, Information and
Communication Sciences, Université Le Havre Normandie (CNRS UMR 6266 IDEES)
