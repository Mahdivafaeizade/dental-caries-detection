"""Run caries detection on a single X-ray image and draw predicted boxes."""

import argparse

import cv2
import torch
from torchvision.transforms import functional as F

from train import build_model, NUM_CLASSES

MODEL_PATH = "models/caries_detector.pth"
SCORE_THRESHOLD = 0.5


def load_model(device):
    model = build_model(NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model


def predict(image_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)

    image_bgr = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    tensor = F.to_tensor(image_rgb).to(device)

    with torch.no_grad():
        prediction = model([tensor])[0]

    for box, score in zip(prediction["boxes"], prediction["scores"]):
        if score < SCORE_THRESHOLD:
            continue
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            image_bgr,
            f"caries {score:.2f}",
            (x1, max(y1 - 5, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )

    output_path = image_path.rsplit(".", 1)[0] + "_prediction.jpg"
    cv2.imwrite(output_path, image_bgr)
    print(f"Saved prediction to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to input X-ray image")
    args = parser.parse_args()
    predict(args.image)
