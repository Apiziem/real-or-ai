
## Установка
Python 3.11 рекомендуется; в среде разработки проверен Python 3.12.16. Нужны несколько ГБ свободного диска и RAM.

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements.txt
    python smoke.py --download
    python app.py


Модель: [aaronkantrowitz/ai-image-detection](https://huggingface.co/aaronkantrowitz/ai-image-detection), ревизия a6661e07d38f1a097bba07ca9415538819278f09, Apache-2.0, Google ViT Base 224, дообучение dima806 на CIFAKE, 85.8 млн параметров.

## Проверки

    python -m pytest -q
    python smoke.py --download
    python smoke.py path/to/image.jpg



## Простой запуск (v0.2.0)

[Releases](https://github.com/Apiziem/real-or-ai/releases) · [Инструкция к релизу](docs/RELEASE_v0.2.0.md). Windows x64: распаковать архив и открыть START.bat; Linux x64 / macOS Apple Silicon: bash start.sh. В лёгком архиве первый запуск устанавливает Python, CPU-библиотеки и веса самостоятельно. Нативная автономная Windows-сборка публикуется только при успешном тестировании в CI. Браузер открывается автоматически, сервер привязан к 127.0.0.1 на свободном порту. Остальные платформы непосредственно не проверены.

