import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import time
import os

torch.cuda.empty_cache()

data_dir = './data/CNREXT'
batch_size = 32          # для ResNet18 32 должно влезть
num_epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}, batch size: {batch_size}")

transform_train = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])
transform_test = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=transform_train)
test_dataset = datasets.ImageFolder(os.path.join(data_dir, 'test'), transform=transform_test)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

print(f"Train: {len(train_dataset)}, Test: {len(test_dataset)}")

model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\n===== Training ResNet18 =====")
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

torch.save(model.state_dict(), 'resnet18_best.pth')
print("Model saved as resnet18_best.pth")

# Быстрая оценка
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
avg_time_ms = (sum(inference_times) / len(inference_times)) * 1000
from sklearn.metrics import accuracy_score, f1_score
acc = accuracy_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds, average='binary')
print(f"Test Accuracy: {acc:.4f}, F1: {f1:.4f}, Inference time: {avg_time_ms:.2f} ms")
