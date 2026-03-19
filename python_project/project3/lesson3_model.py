import torch.nn as nn
import numpy as np
import torch


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class RegressorAge(nn.Module):
    def __init__(self):
        super(RegressorAge, self).__init__()
        self.input_size = 128
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.feature_size = 128 * (self.input_size // 8) ** 2
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.feature_size, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1)
        )
    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.head(x)
        return x

if __name__ == "__main__":
    try:
        model = RegressorAge().to(device)
        print("✅ Модель создана успешно!")
        
        dummy_input = torch.randn(1, 3, 128, 128).to(device)
        output = model(dummy_input)
        
        print(f"✅ Прямой проход успешен! Выходной размер: {output.shape}")
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")