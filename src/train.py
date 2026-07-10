"""Fine-tune a Faster R-CNN detector to locate dental caries on X-rays."""

import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F

from dataset import CariesDataset

DATA_DIR = "data"
ANNOTATIONS_CSV = "data/annotations.csv"
NUM_CLASSES = 2  # background + caries
EPOCHS = 10
BATCH_SIZE = 4


def to_tensor(image):
    return F.to_tensor(image)


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model(num_classes: int):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = CariesDataset(DATA_DIR, ANNOTATIONS_CSV, transforms=to_tensor)
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn
    )

    model = build_model(NUM_CLASSES).to(device)
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=0.005,
        momentum=0.9,
        weight_decay=0.0005,
    )

    model.train()
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        for images, targets in loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"Epoch {epoch + 1}/{EPOCHS} - loss: {epoch_loss:.4f}")

    torch.save(model.state_dict(), "models/caries_detector.pth")
    print("Saved model to models/caries_detector.pth")


if __name__ == "__main__":
    main()
