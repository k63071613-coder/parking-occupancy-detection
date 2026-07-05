import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import json
import pandas as pd
import os
from datetime import datetime

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Загрузка DenseNet121
model = models.densenet121(pretrained=False)
num_ftrs = model.classifier.in_features
model.classifier = nn.Linear(num_ftrs, 2)
model.load_state_dict(torch.load('densenet121_best.pth', map_location=device))
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

classes = ['free', 'occupied']

st.title("Определение занятости парковочного места")
uploaded_file = st.file_uploader("Загрузите изображение", type=['jpg','jpeg','png'])

if uploaded_file:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Загруженное изображение', use_column_width=True)
    input_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_class].item()
    result = classes[pred_class]
    st.write(f"**Результат:** {result}")
    st.write(f"**Уверенность:** {confidence:.4f}")

    # Сохраняем историю
    history_file = 'history.json'
    if os.path.exists(history_file):
        with open(history_file, 'r') as f:
            history = json.load(f)
    else:
        history = []
    history.append({
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'result': result,
        'confidence': confidence
    })
    with open(history_file, 'w') as f:
        json.dump(history, f)

    st.write("**История проверок:**")
    st.dataframe(pd.DataFrame(history))

    if st.button("Сгенерировать Excel-отчёт"):
        df = pd.DataFrame(history)
        df.to_excel('report.xlsx', index=False)
        st.success("Отчёт сохранён как report.xlsx")
