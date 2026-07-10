"""Dataset loader for the Dental Disease Panoramic Detection dataset.

Expects an annotations CSV in data/annotations.csv with columns:
    image_path, xmin, ymin, xmax, ymax, label

Adjust `load_annotations` if the downloaded dataset ships a different
format (e.g. COCO JSON or Pascal VOC XML) - check data/ after extracting
the Kaggle download.
"""

import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

LABEL_TO_ID = {"caries": 1}


def load_annotations(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


class CariesDataset(Dataset):
    def __init__(self, data_dir: str, annotations_csv: str, transforms=None):
        self.data_dir = data_dir
        self.transforms = transforms
        self.annotations = load_annotations(annotations_csv)
        self.image_paths = self.annotations["image_path"].unique()

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(os.path.join(self.data_dir, image_path)).convert("RGB")

        rows = self.annotations[self.annotations["image_path"] == image_path]
        boxes = rows[["xmin", "ymin", "xmax", "ymax"]].values.tolist()
        labels = [LABEL_TO_ID[label] for label in rows["label"]]

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([idx]),
        }

        if self.transforms:
            image = self.transforms(image)

        return image, target
