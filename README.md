# Real or AI?
Локальный русскоязычный исследовательский прототип для 10 класса: детектор полностью синтетических изображений. Никаких внешних API для инференса, аккаунтов или отправки оригиналов. Оценка модели не доказывает происхождение.

## Установка
Python 3.11 рекомендуется; в среде разработки проверен Python 3.12.16. Нужны несколько ГБ свободного диска и RAM.

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements.txt
    python smoke.py --download
    python app.py

Linux/macOS: source .venv/bin/activate; на macOS установите torch из PyPI вместо CPU-индекса. При ограничениях PowerShell используйте .venv\Scripts\python.exe. Откройте http://127.0.0.1:5000. Первый download требует интернет (343 МБ весов); далее модель загружается из кеша, локальный инференс не требует интернета. Сервер не предназначен для внешнего размещения. Python 3.11/Windows непосредственно не тестировались.
 
Модель: [aaronkantrowitz/ai-image-detection](https://huggingface.co/aaronkantrowitz/ai-image-detection), ревизия a6661e07d38f1a097bba07ca9415538819278f09, Apache-2.0, Google ViT Base 224, дообучение dima806 на CIFAKE, 85.8 млн параметров. Метки из config.json: 0 REAL, 1 FAKE. Стандартный Transformers без remote code, только safetensors. Модель прежде всего обучена на старых генераторах; переносимость на новые не установлена. Scores — softmax двух логитов, не калиброванная вероятность истинности. Если загрузка заблокирована, выполните python smoke.py --download снова при доступном интернете; без весов /api/health degraded, анализ возвращает 503. Можно указать MODEL_PATH на каталог с теми же тремя файлами **точной ревизии** (config.json, preprocessor_config.json, model.safetensors); локальную замену весов нельзя выдавать за опубликованную модель. MODEL_DEVICE=cpu/cuda/auto. Скопируйте .env.example в .env по необходимости.
 
## Работа
- Анализ: файл до 20 МиБ, до 40 Мп, JPEG/PNG/WebP; при score ≤0,30 Real; ≥0,70 AI; иначе неопределённость. JSON-отчёт включает модель, пороги и измерения.
- История: фильтр, поиск, сортировка, удаление, CSV с защитой формул; БД instance/realai.sqlite3. Время UTC хранится, в истории отображается локально.
- Статистика: реальные предсказания, не accuracy.
- Лаборатория: два набора известных классов, источники, пороги, преобразования. Сначала оригинальный прогон, затем независимые варианты. SHA-256 исключает точные дубликаты; конфликт меток отклоняет весь запрос. До 150 файлов, 250 МиБ и 1500 прогонов. Один эксперимент одновременно; прогресс из SQLite, незавершённые после перезапуска получают partial. Исходники остаются только в памяти запроса/рабочего потока. CSV и JSON протокол. Перед финальным тестом зафиксируйте пороги на отдельном наборе. Подробнее docs/methodology.md.

## Проверки

    python -m pytest -q
    python smoke.py --download
    python smoke.py path/to/image.jpg

Mock используется только тестами Flask. Smoke на однотонном изображении проверяет работу модели, не измеряет точность. Истинных размеченных наборов в репозитории нет.

## Источники и лицензии
[Карточка модели и Apache-2.0](https://huggingface.co/aaronkantrowitz/ai-image-detection), [исходная настройка dima806](https://huggingface.co/dima806/ai_vs_real_image_detection), [Transformers](https://huggingface.co/docs/transformers/), [PyTorch](https://pytorch.org/), [Flask](https://flask.palletsprojects.com/), [Pillow](https://pillow.readthedocs.io/), [NumPy](https://numpy.org/doc/). Веса не включены, на данные используйте собственные разрешения. Исходный код создан для автора проекта; отдельная лицензия распространения не выбрана.
