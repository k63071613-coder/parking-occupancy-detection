import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import json
import pandas as pd
import os
from datetime import datetime

# Устройство
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Словарь для загрузки моделей (кэшируем, чтобы не перезагружать при каждом выборе)
@st.cache_resource
def load_model(model_name):
    if model_name == "ResNet18":
        model = models.resnet18(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load('resnet18_best.pth', map_location=device))
    elif model_name == "ResNet50":
        model = models.resnet50(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load('resnet50_best.pth', map_location=device))
    elif model_name == "EfficientNetB0":
        model = models.efficientnet_b0(pretrained=False)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
        model.load_state_dict(torch.load('efficientnet_b0_best.pth', map_location=device))
    elif model_name == "MobileNetV2":
        model = models.mobilenet_v2(pretrained=False)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
        model.load_state_dict(torch.load('mobilenet_v2_best.pth', map_location=device))
    elif model_name == "DenseNet121":
        model = models.densenet121(pretrained=False)
        model.classifier = nn.Linear(model.classifier.in_features, 2)
        model.load_state_dict(torch.load('densenet121_best.pth', map_location=device))
    else:
        raise ValueError("Unknown model")
    model = model.to(device)
    model.eval()
    return model

# Трансформации
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# Интерфейс
st.title("Определение занятости парковочного места")
st.write("Выберите модель и загрузите изображение")

# Выбор модели
model_choice = st.selectbox("Архитектура нейронной сети", 
                            ["ResNet18", "ResNet50", "EfficientNetB0", "MobileNetV2", "DenseNet121"])

# Загрузка изображения
uploaded_file = st.file_uploader("Выберите изображение парковочного места", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # Загружаем выбранную модель
    model = load_model(model_choice)
    
    # Открываем и обрабатываем изображение
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Загруженное изображение', use_column_width=True)
    
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_class].item()
    
    result = "свободно" if pred_class == 0 else "занято"
    st.success(f"**Результат:** {result}")
    st.info(f"**Уверенность:** {confidence:.4f}")
    
    # Сохранение истории в JSON
    history_file = 'history.json'
    if os.path.exists(history_file):
        with open(history_file, 'r') as f:
            history = json.load(f)
    else:
        history = []
    
    history.append({
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model': model_choice,
        'result': result,
        'confidence': confidence
    })
    
    with open(history_file, 'w') as f:
        json.dump(history, f)
    
    st.write("### История проверок")
    st.dataframe(pd.DataFrame(history))
    
    if st.button("Сгенерировать Excel-отчёт"):
        df = pd.DataFrame(history)
        df.to_excel('report.xlsx', index=False)
        st.success("Отчёт сохранён как report.xlsx")
