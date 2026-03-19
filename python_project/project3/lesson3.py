import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
import os
from PIL import Image
from torchvision import transforms
import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2
import torch.nn as nn
from lesson3_model import RegressorAge 
import torch.optim as optim


df = pd.read_csv('df/df_people.csv')
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)
print(f'Размер трейн: {train_df.shape[0]}, размер тест: {test_df.shape[0]}')

class AgeDataset(Dataset):
    def __init__(self, df, transfrom = None):
        super().__init__()
        self.data_frame = df
        self.transform = transfrom

    def __len__(self):
        return len(self.data_frame)
    
    def __getitem__(self, index):
        row = self.data_frame.iloc[index]
        img_name  = os.path.join(row['path'])
        age = int(row['years'])

        img = cv2.imread(img_name)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            transformed = self.transform(image=img)
            tensor_img = transformed['image']

        return tensor_img, age

class Model(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pass

    def forward(self, df):
        return df



transform_train = A.Compose([
    A.Resize(height=128, width=128),
    A.HorizontalFlip(0.5),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=0.05),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2),
    A.OneOf([
        A.GaussNoise(var_limit=(10.0, 30.0)),
        A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5))
    ]),
    A.Sharpen(
        alpha=(0.2, 0.5),
        lightness=(0.5, 1.0),
        p=0.3
    ),
    A.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    ToTensorV2()
])

transfrom_test = A.Compose([
    A.Resize(height=128, width=128),
    A.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    ToTensorV2()

])

train_dataset = AgeDataset(train_df, transform_train)
test_dataset = AgeDataset(test_df, transfrom_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

epoch = 10
model = RegressorAge().to(device)
loss = nn.L1Loss()
optimizer = optim.Adam(model.parameters())
tr_loss = []
test_loss= []
for i in range(epoch):
    model.train()
    running_loss = 0

    for image, age in train_loader:
        optimizer.zero_grad()
        input, labels = image.to(device), age.to(device)
        output = model(input)
        labels = labels.view_as(output) 
        ls = loss(output,labels)
        ls.backward()
        optimizer.step()

        running_loss += ls.item()

    tr_loss.append(running_loss / len(train_loader))
    print(f'Train Loss epoch = {i+1}:', running_loss / len(train_loader))

print('AVG Train Loss:', sum(tr_loss) / len(tr_loss))

model.eval()
predictions = []
with torch.no_grad():
    ls_test = 0
    for image, age in test_loader:
        input, labels = image.to(device), age.to(device)
        output = model(input)
        labels = labels.view_as(output) 
        ls = loss(output, labels)
        ls_test += ls.item()

        preds = output.cpu().numpy().flatten()
        true_ages = labels.cpu().numpy().flatten()

        for pred, true in zip(preds, true_ages):
            predictions.append({
                'predicted_age': round(pred, 2),
                'true_age': int(true),
                'error': abs(pred - true)
            })

    test_loss.append(ls_test / len(test_loader))

print('AVG MAE Metrics Test:', sum(test_loss) / len(test_loss))

df_results = pd.DataFrame(predictions)
df_results.to_csv('predictions.csv', index=False)
print(f'Сохранено {len(df_results)} предсказаний в predictions.csv')