"""Fine-tune a pretrained ResNet-50 in two stages.

Stage 1: freeze the backbone, train only the new 37-class head (fast, stable).
Stage 2: unfreeze everything and fine-tune with a small learning rate.

Run:  python -m petcls.train --epochs-head 3 --epochs-full 8
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from petcls.data import get_loaders


def build_model(num_classes: int = 37, pretrained: bool = True) -> nn.Module:
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        correct += (pred == y).sum().item()
        total += len(y)
    return correct / total


def run_stage(model, params, train_loader, val_loader, epochs, lr, device, log):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_loader))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        val_acc = accuracy(model, val_loader, device)
        log.append({"epoch": len(log) + 1, "loss": running / len(train_loader), "val_acc": val_acc})
        print(log[-1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs-head", type=int, default=3)
    p.add_argument("--epochs-full", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out", default="outputs")
    args = p.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, test_loader, classes = get_loaders(batch_size=args.batch_size)
    model = build_model(len(classes)).to(device)
    log, start = [], time.time()

    for p_ in model.parameters():
        p_.requires_grad = False
    for p_ in model.fc.parameters():
        p_.requires_grad = True
    run_stage(model, model.fc.parameters(), train_loader, val_loader, args.epochs_head, 1e-3, device, log)

    for p_ in model.parameters():
        p_.requires_grad = True
    run_stage(model, model.parameters(), train_loader, val_loader, args.epochs_full, 1e-4, device, log)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": classes}, out / "resnet50_pets.pt")
    json.dump({"log": log, "train_minutes": round((time.time() - start) / 60, 1), "device": device},
              open(out / "train_log.json", "w"), indent=2)


if __name__ == "__main__":
    main()
