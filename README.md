MLOps FastAPI + Streamlit Project

## Описание проекта
Этот проект представляет собой минимальный MLOps-пайплайн для обучения и тестирования моделей машинного обучения через **FastAPI** и визуализацию через **Streamlit**.

Пользователь может:
- Отправить данные и параметры модели через REST API для обучения.
- Выполнить предсказание на новых данных.
- Использовать веб-панель (Streamlit) для интерактивного взаимодействия с сервисом.

Проект демонстрирует базовые принципы MLOps:
автоматизацию, разделение API-сервиса и визуального интерфейса, а также возможность расширения под CI/CD.

##  Технологии
- **Python 3.10+**
- **FastAPI** — для REST API  
- **scikit-learn** — для обучения моделей  
- **pandas / numpy** — для работы с данными  
- **Streamlit** — для пользовательского интерфейса  
- **requests** — для общения Streamlit ↔ FastAPI  

---

## Структура проекта
```
MLOps-FastAPI-Project/
│
├── app/
│   ├── main.py              # Основной API-сервис (FastAPI)
│   └── dashboard.py         # Веб-интерфейс Streamlit
│
├── test_train.py            # Тестовый скрипт для проверки API /train
├── requirements.txt         # Все зависимости проекта
└── README.md                # Описание проекта (этот файл)
```

---

## ⚙️ Установка и запуск

###  Клонирование репозитория
```bash
git clone https://github.com/<your-username>/MLOps-FastAPI-Project.git
cd MLOps-FastAPI-Project
```

###  Создание и активация виртуального окружения
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
```

###  Установка зависимостей
```bash
pip install -r requirements.txt
```

---

##  Запуск приложения

### Запуск FastAPI сервиса
```bash
uvicorn app.main:app --reload
```
После запуска сервер доступен по адресу:  
[http://127.0.0.1:8000](http://127.0.0.1:8000)

Документация API доступна по:
- Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- ReDoc: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

---

###  Запуск Streamlit панели
В **отдельном терминале**:
```bash
streamlit run app/dashboard.py
```
После запуска открой:
[http://localhost:8501](http://localhost:8501)

---
