import re
import pandas as pd

# Парсим training.log
log_file = 'training.log'
data = []

with open(log_file, 'r') as f:
    for line in f:
        # Ищем строки формата: "ResNet18 -> Acc: 0.9916, F1: 0.9927, Time: 1.18 ms"
        match = re.search(r'(\w+) -> Acc: ([\d.]+), F1: ([\d.]+), Time: ([\d.]+) ms', line)
        if match:
            model, acc, f1, time_ms = match.groups()
            data.append({
                'Model': model,
                'Accuracy': float(acc),
                'F1': float(f1),
                'Inference_ms': float(time_ms)
            })

# Добавляем DenseNet121 из отдельного файла
try:
    df_dense = pd.read_csv('densenet_fixed_results.csv')
    # Приводим к тем же колонкам
    dense_row = {
        'Model': df_dense.loc[0, 'Model'],
        'Accuracy': df_dense.loc[0, 'Accuracy'],
        'F1': df_dense.loc[0, 'F1'],
        'Inference_ms': df_dense.loc[0, 'Inference_ms']
    }
    data.append(dense_row)
except FileNotFoundError:
    print("Файл densenet_fixed_results.csv не найден, добавьте DenseNet121 вручную.")

# Создаём DataFrame и сохраняем
df = pd.DataFrame(data)
df.to_csv('results.csv', index=False)
print("Итоговый results.csv создан:")
print(df)
