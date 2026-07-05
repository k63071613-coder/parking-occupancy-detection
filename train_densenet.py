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

# Очистка кэша памяти перед началом работы
torch.cuda.empty_cache()

# Параметры
data_dir = './data/CNREXT'
batch_size = 16  # Уменьшенный размер батча для экономии памяти
num_epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Используется устройство: {device}")
print(f"Размер батча: {batch_size}")

# Трансформации (оставляем как было)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Загрузка данных
test_dataset = datasets.ImageFolder(os.path.join(data_dir, 'test'), transform=transform)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

# Инициализация модели DenseNet121
print("Загрузка модели DenseNet121...")
model = models.densenet121(pretrained=True)
num_ftrs = model.classifier.in_features
model.classifier = nn.Linear(num_ftrs, 2)
model = model.to(device)

# Функция потерь и оптимизатор
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Цикл обучения
print("\n===== Training DenseNet121 =====")
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for inputs, labels in test_loader:  # Загрузка данных
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    avg_loss = running_loss / len(test_loader)
    print(f"Эпоха {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

# Оценка модели
model.eval()
all_preds = []
all_labels = []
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

# Расчёт метрик
avg_time_ms = np.mean(inference_times) * 1000
acc = accuracy_score(all_labels, all_preds)
prec = precision_score(all_labels, all_preds, average='binary')
rec = recall_score(all_labels, all_preds, average='binary')
f1 = f1_score(all_labels, all_preds, average='binary')

# Сохранение модели и результатов
torch.save(model.state_dict(), 'densenet121_model.pth')
print(f"\nDenseNet121 -> Acc: {acc:.4f}, F1: {f1:.4f}, Time: {avg_time_ms:.2f} ms")
print("Модель сохранена как densenet121_model.pth")

# Сохранение метрик в CSV
results_df = pd.DataFrame([{
    'Model': 'DenseNet121',
    'Accuracy': acc,
    'Precision': prec,
    'Recall': rec,
    'F1': f1,
    'Size_MB': os.path.getsize('densenet121_model.pth') / (1024*1024),
    'Inference_ms': avg_time_ms
}])
results_df.to_csv('densenet_results.csv', index=False)
print("Результаты сохранены в densenet_results.csv")
