import torch
import torch.nn as nn
import torch.nn.functional as F

class CharacterCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CharacterCNN, self).__init__()
        # Input: 1x28x28
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        
        # After conv1 (28x28) -> pool (14x14)
        # After conv2 (14x14) -> pool (7x7)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = self.dropout1(x)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

if __name__ == "__main__":
    # Test model instantiation
    model = CharacterCNN(num_classes=47)
    print(model)
    dummy_input = torch.randn(1, 1, 28, 28)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
