import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from qnn_model import HybridResNetQCNN  # make sure this matches your model file name (qnn_model.py)

# Define the same transforms used during training
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# Load your test dataset
test_dataset = datasets.ImageFolder(root='brain_tumor_dataset/Testing', transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Load the trained model
model = HybridResNetQCNN()
model.load_state_dict(torch.load('best_qcnn_model.pth', map_location=torch.device('cpu')))
model.eval()

# Initialize lists for predictions and true labels
y_true = []
y_pred = []

# Evaluate on test data
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        y_true.extend(labels.numpy())
        y_pred.extend(predicted.numpy())

# Compute confusion matrix
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=test_dataset.classes)

# Plot and save
disp.plot(cmap='Blues')
plt.title('Confusion Matrix - HQCNN (ResNet18 + VQC)')
plt.savefig('confusion_matrix.png')
plt.show()

print("✅ Confusion Matrix saved as confusion_matrix.png")
