import torch
import torch.nn as nn
import torchvision.models as models
import pennylane as qml

# Quantum circuit parameters
n_qubits = 4
n_layers = 2
dev = qml.device("default.qubit", wires=n_qubits)

def quantum_circuit(inputs, weights):
    """Parameterized quantum circuit."""
    for i in range(n_qubits):
        qml.RY(inputs[i], wires=i)
    qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

class PennylaneLayer(nn.Module):
    """Torch-compatible Pennylane quantum layer with batch support."""
    def __init__(self, n_qubits=4, n_layers=2):
        super().__init__()
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        qnode = qml.QNode(quantum_circuit, dev, interface="torch")
        self.layer = qml.qnn.TorchLayer(qnode, weight_shapes)

    def forward(self, x):
        # Handle batch manually
        if x.dim() == 1:
            return self.layer(x)
        else:
            return torch.stack([self.layer(sample) for sample in x])

class HybridResNetQCNN(nn.Module):
    """
    ResNet18 + Quantum Layer hybrid model.
    """
    def __init__(self):
        super().__init__()
        # Load pretrained ResNet18
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        for param in self.resnet.parameters():
            param.requires_grad = False  # Freeze pretrained layers

        # Replace final fully connected layer to output 4 features
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, n_qubits)

        # Quantum Layer
        self.q_layer = PennylaneLayer(n_qubits=n_qubits, n_layers=n_layers)

        # Final classification layer
        self.fc = nn.Linear(n_qubits, 2)

    def forward(self, x):
        x = self.resnet(x)  # [batch_size, 4]
        x = self.q_layer(x)
        x = self.fc(x)
        return x
