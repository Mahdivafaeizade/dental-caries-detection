# Dental Caries Detection

Object detection model that locates dental caries (cavities) on panoramic dental X-rays, using the [Dental Disease Panoramic Detection Dataset](https://www.kaggle.com/datasets/lokisilvres/dental-disease-panoramic-detection-dataset) from Kaggle.

## Problem

Manually reading panoramic X-rays to spot caries is time-consuming and error-prone. This project trains a detector that draws bounding boxes around caries regions on a full-mouth panoramic X-ray, as a proof-of-concept for AI-assisted dental screening.

## Dataset

- Source: Kaggle — `lokisilvres/dental-disease-panoramic-detection-dataset`
- Contains: full panoramic X-ray images, caries segmentation masks, cropped X-ray images, and bounding boxes for both caries and teeth.
- Download the dataset from Kaggle and place the extracted contents in `data/`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

## Project structure

```
data/         raw dataset (images + annotations, not committed — see .gitignore)
notebooks/    exploratory analysis, annotation visualization
src/          dataset loading, training, inference scripts
models/       trained model weights (not committed)
```

## Approach

1. `src/dataset.py` — parses bounding box annotations into a format usable by a detector.
2. `src/train.py` — fine-tunes a pretrained object detection model (Faster R-CNN via torchvision) on the caries bounding boxes.
3. `src/predict.py` — runs inference on a new X-ray image and draws predicted caries boxes.

## Usage

```bash
python src/train.py
python src/predict.py --image data/sample.jpg
```

## Results

_TBD after training._

## Disclaimer

This is a learning/portfolio project, not a diagnostic tool. It has not been clinically validated and should not be used for real medical decisions.
