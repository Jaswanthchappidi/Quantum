import os
import random
import shutil
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from qnn_model import HybridResNetQCNN

# ========================
# CONFIG
# ========================
DATASET_DIR = "brain_tumor_dataset"
TRAIN_DIR = os.path.join(DATASET_DIR, "Training")
VAL_DIR = os.path.join(DATASET_DIR, "Validation")
SPLIT_RATIO = 0.8  # 80% train, 20% val

# ========================
# SPLIT DATA
# ========================
def create_train_val_split(dataset_dir, train_dir, val_dir, split_ratio=0.8):
    classes = ['yes', 'no']
    for cls in classes:
        src_dir = os.path.join(dataset_dir, cls)
        images = [f for f in os.listdir(src_dir) if f.lower().endswith(('png', 'jpg', 'jpeg'))]
        random.shuffle(images)

        train_count = int(len(images) * split_ratio)
        train_images = images[:train_count]
        val_images = images[train_count:]

        os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
        os.makedirs(os.path.join(val_dir, cls), exist_ok=True)

        for img in train_images:
            shutil.copy(os.path.join(src_dir, img), os.path.join(train_dir, cls, img))
        for img in val_images:
            shutil.copy(os.path.join(src_dir, img), os.path.join(val_dir, cls, img))

        print(f"{cls.upper()}: {len(train_images)} train, {len(val_images)} val")

if not os.path.exists(TRAIN_DIR) or not os.path.exists(VAL_DIR):
    print("Creating Training and Validation splits...")
    create_train_val_split(DATASET_DIR, TRAIN_DIR, VAL_DIR, SPLIT_RATIO)

# ========================
# TRAINING SETUP
# ========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training on:", device)

batch_size = 16
num_epochs = 50
learning_rate = 0.0003

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.RandomAffine(0, shear=10, scale=(0.8, 1.2)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=transform)
val_dataset = datasets.ImageFolder(root=VAL_DIR, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# ========================
# MODEL
# ========================
model = HybridResNetQCNN().to(device)

# Class balancing
class_counts = [len(os.listdir(os.path.join(TRAIN_DIR, 'no'))),
                len(os.listdir(os.path.join(TRAIN_DIR, 'yes')))]
weights = torch.tensor([1.0/class_counts[0], 1.0/class_counts[1]], device=device)
criterion = nn.CrossEntropyLoss(weight=weights)

optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

# ========================
# TRAIN LOOP
# ========================
best_acc = 0.0
os.makedirs("qcnn_results", exist_ok=True)

for epoch in range(num_epochs):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_acc = 100 * correct / total
    avg_loss = running_loss / len(train_loader)

    # Validation
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)
    val_acc = 100 * val_correct / val_total
    scheduler.step(val_acc)

    print(f"Epoch [{epoch+1}/{num_epochs}] - Loss: {avg_loss:.4f} - Train Acc: {train_acc:.2f}% - Val Acc: {val_acc:.2f}%")

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "best_qcnn_model.pth")
        print(f"✅ Best model saved with Val Acc: {best_acc:.2f}%")

print(f"Training Complete. Best Validation Accuracy: {best_acc:.2f}%")
