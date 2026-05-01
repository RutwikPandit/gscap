#!/usr/bin/env python3
"""ResNet training with heavy CPU data augmentation on CIFAR-10."""
import argparse
import json
import os
import time

import torch
import torchvision
from torchvision import transforms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda")

    transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(32, scale=(0.5, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1
            ),
            transforms.RandomGrayscale(p=0.1),
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.3),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
            ),
        ]
    )

    dataset = torchvision.datasets.CIFAR10(
        root=os.path.join(args.output_dir, "data"),
        train=True,
        download=True,
        transform=transform,
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=4,
    )

    model = torchvision.models.resnet18(num_classes=10).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    criterion = torch.nn.CrossEntropyLoss()

    print(
        f"[augment_train] {args.num_workers} workers, batch={args.batch_size}",
        flush=True,
    )

    for epoch in range(args.epochs):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        for i, (images, labels) in enumerate(loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if i % 50 == 0:
                print(
                    f"[augment_train] Epoch {epoch} step {i}/{len(loader)} loss={loss.item():.4f}",
                    flush=True,
                )
        elapsed = time.perf_counter() - t0
        print(
            f"[augment_train] Epoch {epoch} done in {elapsed:.1f}s, avg_loss={running_loss/len(loader):.4f}",
            flush=True,
        )

    summary = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
    }
    with open(os.path.join(args.output_dir, "augment_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("[augment_train] Training complete", flush=True)


if __name__ == "__main__":
    main()
