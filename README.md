# Определение занятости парковочного места

Система бинарной классификации изображений парковочных мест
(свободно/занято) с использованием 5 архитектур: ResNet18, ResNet50,
EfficientNetB0, MobileNetV2, DenseNet121. Демонстрационное приложение
на Streamlit (app_all_models.py) с выбором модели.

## Запуск
1. python3 -m venv venv && source venv/bin/activate
2. pip install -r requirements.txt
3. streamlit run app_all_models.py

Датасет: CNR-EXT (CNRPark+EXT). Результаты сравнения — в results.csv.
