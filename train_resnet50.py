import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import time
import os

# Очистка кэша памяти (на всякий случай)
torch.cuda.empty_cache()

# Параметры
data_dir = './data/CNREXT'
batch_size = 16          # Уменьшенный размер батча для экономии памяти (если не влезет, снизьте до 14 или 8)
num_epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Используется устройство: {device}, batch size: {batch_size}")

# Трансформации (аугментация для тренировки, только нормализация для теста)
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

transform_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Загрузка данных
train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=transform_train)
test_dataset = datasets.ImageFolder(os.path.join(data_dir, 'test'), transform=transform_test)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")

# Модель ResNet50
model = models.resnet50(pretrained=True)
# Замена последнего полносвязного слоя для бинарной классификации
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)
model = model.to(device)

# Функция потерь и оптимизатор
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\n===== Training ResNet50 =====")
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

# Сохранение весов модели
torch.save(model.state_dict(), 'resnet50_best.pth')
print("\nМодель сохранена как resnet50_best.pth")

# Необязательная быстрая оценка на тесте (вы можете пропустить, если хотите сэкономить время)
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
avg_time_ms = (sum(inference_times) / len(inference_times)) * 1000
from sklearn.metrics import accuracy_score, f1_score
acc = accuracy_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds, average='binary')
print(f"Test Accuracy: {acc:.4f}, F1: {f1:.4f}, Inference time: {avg_time_ms:.2f} ms")
