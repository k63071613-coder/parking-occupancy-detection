import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import time
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import os

# Очистка кэша
torch.cuda.empty_cache()

data_dir = './data/CNREXT'
batch_size = 16       # можно уменьшить до 8, если не хватит памяти
num_epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}, batch size: {batch_size}")

# Трансформации
transform_train = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])
transform_val = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# Загрузка данных
train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=transform_train)
val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'validation'), transform=transform_val)
test_dataset = datasets.ImageFolder(os.path.join(data_dir, 'test'), transform=transform_val)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

# Модель DenseNet121
model = models.densenet121(pretrained=True)
num_ftrs = model.classifier.in_features
model.classifier = nn.Linear(num_ftrs, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\n===== Training DenseNet121 =====")
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    avg_loss = running_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

# Оценка на тестовой выборке
model.eval()
all_preds, all_labels = [], []
inference_times = []
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        start = time.time()
        outputs = model(inputs)
        end = time.time()
        inference_times.append(end - start)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

avg_time_ms = np.mean(inference_times) * 1000
acc = accuracy_score(all_labels, all_preds)
prec = precision_score(all_labels, all_preds, average='binary')
rec = recall_score(all_labels, all_preds, average='binary')
f1 = f1_score(all_labels, all_preds, average='binary')

# Сохраняем модель
torch.save(model.state_dict(), 'densenet121_best.pth')
size_mb = os.path.getsize('densenet121_best.pth') / (1024*1024)

print(f"\nDenseNet121 -> Acc: {acc:.4f}, F1: {f1:.4f}, Time: {avg_time_ms:.2f} ms, Size: {size_mb:.2f} MB")
print("Model saved as densenet121_best.pth")

# Сохраняем метрики в CSV
df_dense = pd.DataFrame([{
    'Model': 'DenseNet121',
    'Accuracy': acc,
    'Precision': prec,
    'Recall': rec,
    'F1': f1,
    'Size_MB': size_mb,
    'Inference_ms': avg_time_ms
}])
df_dense.to_csv('densenet_fixed_results.csv', index=False)
print("Results saved to densenet_fixed_results.csv")
