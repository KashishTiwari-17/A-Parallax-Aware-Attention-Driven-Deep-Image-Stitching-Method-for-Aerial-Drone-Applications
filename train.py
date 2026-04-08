'''import torch
from torch.utils.data import DataLoader
from utils.dataloader import DroneStitchDataset
from models.stitching_net import StitchNet

print("===== TRAINING STARTED =====")

# Load dataset
dataset = DroneStitchDataset("data/train")
print("Total training samples:", len(dataset))

loader = DataLoader(dataset, batch_size=1, shuffle=True)
print("Dataloader initialized")

# Initialize model
model = StitchNet()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
loss_fn = torch.nn.MSELoss()

# Training loop
epochs = 5
for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}/{epochs}")
    epoch_loss = 0

    for i, (img1, img2) in enumerate(loader):
        output = model(img1, img2)
        loss = loss_fn(output, img1)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        print(f"  Batch {i+1} | Loss: {loss.item():.6f}")

    print(f"Epoch {epoch+1} Average Loss: {epoch_loss/len(loader):.6f}")

# Save model
torch.save(model.state_dict(), "stitch_model.pth")
print("\nModel saved as stitch_model.pth")
print("===== TRAINING COMPLETED =====")
'''
import torch
from torch.utils.data import DataLoader
from utils.dataloader import DroneStitchDataset
from models.stitching_net import StitchNet

print("===== TRAINING STARTED =====")

# Load dataset
dataset = DroneStitchDataset("data/train")
print("Total training samples:", len(dataset))

loader = DataLoader(dataset, batch_size=1, shuffle=True)
print("Dataloader initialized")

# Initialize model
model = StitchNet()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
loss_fn = torch.nn.MSELoss()

# Training loop
epochs = 5
for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}/{epochs}")
    epoch_loss = 0

    for i, (img1, img2) in enumerate(loader):
        output = model(img1, img2)

        # Target: average of both images (stitching objective)
        target = (img1 + img2) / 2.0
        loss = loss_fn(output, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        print(f"  Batch {i+1} | Loss: {loss.item():.6f}")

    print(f"Epoch {epoch+1} Average Loss: {epoch_loss/len(loader):.6f}")

# Save model
torch.save(model.state_dict(), "stitch_model.pth")
print("\nModel saved as stitch_model.pth")
print("===== TRAINING COMPLETED =====")