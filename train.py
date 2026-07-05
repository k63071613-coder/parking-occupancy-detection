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

data_dir = './data/CNREXT'
batch_size = 32
num_epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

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

train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=transform_train)
val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'validation'), transform=transform_val)
test_dataset = datasets.ImageFolder(os.path.join(data_dir, 'test'), transform=transform_val)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

# Список моделей с корректными функциями замены последнего слоя
def replace_last_layer(model, model_name, num_classes=2):
    if model_name == 'EfficientNetB0':
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif model_name in ['MobileNetV2', 'MobileNetV3']:
        in_features = model.classifier[0].in_features if hasattr(model.classifier[0], 'in_features') else model.classifier[-1].in_features
        if hasattr(model.classifier, 'in_features'):
            model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        else:
            # For MobileNetV2: classifier = nn.Sequential(..., Dropout, Linear)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif model_name == 'DenseNet121':
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
    else:  # ResNet18, ResNet50, AlexNet, etc.
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    return model

models_dict = {
    'ResNet18': models.resnet18(pretrained=True),
    'ResNet50': models.resnet50(pretrained=True),
    'EfficientNetB0': models.efficientnet_b0(pretrained=True),
    'MobileNetV2': models.mobilenet_v2(pretrained=True),
    'DenseNet121': models.densenet121(pretrained=True)
}

results = []
best_f1 = 0.0
best_model_name = None
best_model_state = None

for name, model in models_dict.items():
    print(f"\n===== Training {name} =====")
    model = replace_last_layer(model, name, 2)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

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

    # Evaluation on test set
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
    avg_time_ms = np.mean(inference_times) * 1000
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average='binary')
    rec = recall_score(all_labels, all_preds, average='binary')
    f1 = f1_score(all_labels, all_preds, average='binary')

    # Save temp weights to measure size
    torch.save(model.state_dict(), 'temp.pth')
    size_mb = os.path.getsize('temp.pth') / (1024*1024)
    os.remove('temp.pth')

    results.append({
        'Model': name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1': f1,
        'Size_MB': size_mb,
        'Inference_ms': avg_time_ms
    })

    if f1 > best_f1:
        best_f1 = f1
        best_model_name = name
        best_model_state = model.state_dict().copy()

    print(f"{name} -> Acc: {acc:.4f}, F1: {f1:.4f}, Time: {avg_time_ms:.2f} ms")

# Save best model
torch.save(best_model_state, 'best_model.pth')
print(f"\nBest model: {best_model_name} with F1={best_f1:.4f} saved as best_model.pth")

# Save results CSV
df = pd.DataFrame(results)
df.to_csv('results.csv', index=False)
print("\nResults saved to results.csv")
print(df[['Model','Accuracy','F1','Size_MB','Inference_ms']])
