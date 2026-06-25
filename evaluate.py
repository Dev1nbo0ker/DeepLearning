import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from config import CLASS_NAMES, ExperimentConfig
from dataset import build_dataloaders, seed_everything
from model import HerbCNN


def save_confusion_matrix(matrix, output_path: Path):
    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=25, ha="right")
    axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    axis.set(xlabel="Predicted", ylabel="True", title="Test confusion matrix")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, matrix[row, column], ha="center", va="center")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def evaluate(checkpoint_path: Path, data_dir: str, output_dir: Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    stored = checkpoint.get("config", {})
    config = ExperimentConfig(
        data_dir=data_dir,
        output_dir=str(output_dir),
        image_size=int(stored.get("image_size", 128)),
        batch_size=int(stored.get("batch_size", 32)),
        seed=int(stored.get("seed", 42)),
    )
    seed_everything(config.seed)
    _, _, test_loader = build_dataloaders(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HerbCNN(len(CLASS_NAMES)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    predictions = []
    with torch.no_grad():
        for images, targets, filenames in test_loader:
            probabilities = model(images.to(device)).softmax(1).cpu()
            predicted = probabilities.argmax(1)
            for filename, target, prediction, scores in zip(
                filenames, targets, predicted, probabilities
            ):
                true_index, predicted_index = int(target), int(prediction)
                matrix[true_index, predicted_index] += 1
                predictions.append(
                    {
                        "filename": filename,
                        "true_class": CLASS_NAMES[true_index],
                        "predicted_class": CLASS_NAMES[predicted_index],
                        "confidence": round(float(scores[predicted_index]), 6),
                        "correct": true_index == predicted_index,
                    }
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    total = int(matrix.sum())
    per_class = {
        name: float(matrix[i, i] / matrix[i].sum()) if matrix[i].sum() else 0.0
        for i, name in enumerate(CLASS_NAMES)
    }
    metrics = {
        "accuracy": float(np.trace(matrix) / total),
        "correct": int(np.trace(matrix)),
        "total": total,
        "per_class_accuracy": per_class,
        "confusion_matrix": matrix.tolist(),
    }
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)
    with (output_dir / "test_predictions.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=predictions[0].keys())
        writer.writeheader()
        writer.writerows(predictions)
    save_confusion_matrix(matrix, output_dir / "confusion_matrix.png")

    print(f"test accuracy={metrics['accuracy']:.4f} ({metrics['correct']}/{total})")
    for item in predictions:
        print(
            f"{item['filename']}: true={item['true_class']} "
            f"pred={item['predicted_class']} confidence={item['confidence']:.4f}"
        )


def parse_args():
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(description="Evaluate a trained herb CNN")
    parser.add_argument("--checkpoint", default=f"{defaults.output_dir}/best_model.pth")
    parser.add_argument("--data-dir", default=defaults.data_dir)
    parser.add_argument("--output-dir", default=defaults.output_dir)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(Path(args.checkpoint), args.data_dir, Path(args.output_dir))
