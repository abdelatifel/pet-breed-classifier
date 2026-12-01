"""Evaluate on the official test split: accuracy, confusion matrix, most-confused breeds, Grad-CAM examples.

Run:  python -m petcls.evaluate --checkpoint outputs/resnet50_pets.pt
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from petcls.data import MEAN, STD, get_loaders
from petcls.gradcam import GradCAM
from petcls.train import build_model


def most_confused(cm: np.ndarray, classes, k: int = 10):
    off = cm.copy()
    np.fill_diagonal(off, 0)
    idx = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:k], off.shape))[0]
    return [{"true": classes[i], "predicted": classes[j], "count": int(off[i, j])} for i, j in idx if off[i, j] > 0]


def denormalize(x: torch.Tensor) -> np.ndarray:
    img = x.permute(1, 2, 0).numpy() * np.array(STD) + np.array(MEAN)
    return np.clip(img, 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="outputs/resnet50_pets.pt")
    p.add_argument("--reports", default="reports")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device)
    classes = ckpt["classes"]
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    _, _, test_loader, _ = get_loaders()

    preds, top5_hits, labels = [], 0, []
    with torch.no_grad():
        for x, y in test_loader:
            logits = model(x.to(device)).cpu()
            preds.append(logits.argmax(1))
            top5_hits += (logits.topk(5, dim=1).indices == y[:, None]).any(1).sum().item()
            labels.append(y)
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()

    cm = confusion_matrix(labels, preds)
    per_class = cm.diagonal() / cm.sum(1)
    out = Path(args.reports)
    out.mkdir(exist_ok=True)
    metrics = {
        "test_images": int(len(labels)),
        "top1_accuracy": round(float((preds == labels).mean()), 4),
        "top5_accuracy": round(top5_hits / len(labels), 4),
        "worst_breeds": sorted(
            [{"breed": c, "accuracy": round(float(a), 3)} for c, a in zip(classes, per_class)],
            key=lambda d: d["accuracy"],
        )[:5],
        "most_confused_pairs": most_confused(cm, classes),
    }
    json.dump(metrics, open(out / "metrics.json", "w"), indent=2)
    print(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), classes, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=130)

    # Grad-CAM on the first 4 correct and first 4 wrong test images
    cam = GradCAM(model, model.layer4)
    ds = test_loader.dataset
    right = [i for i in range(len(labels)) if preds[i] == labels[i]][:4]
    wrong = [i for i in range(len(labels)) if preds[i] != labels[i]][:4]
    fig, axes = plt.subplots(2, 8, figsize=(20, 6))
    for col, i in enumerate(right + wrong):
        x, y = ds[i]
        heat, pred = cam(x[None].to(device))
        img = denormalize(x)
        axes[0, col].imshow(img)
        axes[0, col].set_title(f"true: {classes[y]}", fontsize=7)
        axes[1, col].imshow(img)
        axes[1, col].imshow(heat.cpu().numpy(), cmap="jet", alpha=0.45)
        axes[1, col].set_title(f"pred: {classes[pred]}", fontsize=7, color="green" if pred == y else "red")
    for a in axes.ravel():
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out / "gradcam_examples.png", dpi=130)


if __name__ == "__main__":
    main()
