import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import wandb
import os

from torchvision.utils import make_grid
import matplotlib.pyplot as plt

# Model and dataset
from models.unet import UNet
from data import PolygonColorDataset

# Set config
config = {
    "epochs": 20,
    "batch_size": 8,
    "learning_rate": 1e-3,
    "image_size": 128,
    "project": "polygon-colorization"
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Init wandb
wandb.init(project=config["project"], config=config)


train_dataset = PolygonColorDataset('/content/polygon-colorization/dataset/training', image_size=config["image_size"])
val_dataset = PolygonColorDataset('/content/polygon-colorization/dataset/validation', image_size=config["image_size"])

train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=config["batch_size"])


model = UNet(in_channels=6, out_channels=3).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])


def log_images(inputs, colors, outputs, targets, num=4, tag="Sample"):
    grid = []
    for i in range(num):
        input_img = inputs[i].cpu()
        color_img = colors[i].cpu()
        output_img = outputs[i].detach().cpu()
        target_img = targets[i].cpu()
        combined = torch.cat([input_img, color_img, output_img, target_img], dim=2)
        grid.append(combined)
    grid = make_grid(grid, nrow=1)
    wandb.log({tag: [wandb.Image(grid)]})


best_val_loss = float('inf')

for epoch in range(config["epochs"]):
    model.train()
    train_loss = 0.0

    for batch in train_loader:
        inputs = batch["input_image"].to(device)
        colors = batch["color_tensor"].to(device)
        targets = batch["target_image"].to(device)

        x = torch.cat([inputs, colors], dim=1)  # shape: [B, 6, H, W]
        preds = model(x)
        loss = criterion(preds, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * inputs.size(0)

    train_loss /= len(train_loader.dataset)

    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            inputs = batch["input_image"].to(device)
            colors = batch["color_tensor"].to(device)
            targets = batch["target_image"].to(device)

            x = torch.cat([inputs, colors], dim=1)
            preds = model(x)
            loss = criterion(preds, targets)
            val_loss += loss.item() * inputs.size(0)

        val_loss /= len(val_loader.dataset)

    wandb.log({
        "Epoch": epoch + 1,
        "Train Loss": train_loss,
        "Val Loss": val_loss
    })

    print(f"Epoch [{epoch+1}/{config['epochs']}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

    # Log sample images
    if (epoch + 1) % 5 == 0:
        log_images(inputs, colors, preds, targets, num=4, tag=f"Epoch {epoch+1} Samples")

    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_model.pth")
        print("✅ Best model saved.")

