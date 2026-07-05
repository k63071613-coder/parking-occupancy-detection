import os
import shutil

base_dir = '.'
patches_dir = 'PATCHES'
labels_dir = 'LABELS'
dest_dir = './data/CNREXT'

splits = {
    'train': 'train.txt',
    'validation': 'val.txt',
    'test': 'test.txt'
}

# Создаём целевую структуру
for split in splits:
    for cls in ['free', 'occupied']:
        os.makedirs(os.path.join(dest_dir, split, cls), exist_ok=True)

def process_split(split_name, label_file):
    label_path = os.path.join(labels_dir, label_file)
    if not os.path.exists(label_path):
        print(f'Файл {label_path} не найден, пропускаем {split_name}')
        return
    count = 0
    with open(label_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                continue
            img_rel_path, label = parts
            # Полный путь к изображению: PATCHES + img_rel_path
            full_img_path = os.path.join(base_dir, patches_dir, img_rel_path)
            if not os.path.exists(full_img_path):
                print(f'Не найден: {full_img_path}')
                continue
            cls = 'free' if label == '0' else 'occupied'
            # Копируем в target
            dst = os.path.join(dest_dir, split_name, cls, os.path.basename(img_rel_path))
            shutil.copy(full_img_path, dst)
            count += 1
    print(f'{split_name}: скопировано {count} файлов')

for split_name, label_file in splits.items():
    process_split(split_name, label_file)

print(f'Готово! Датасет в {dest_dir}')
