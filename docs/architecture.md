# Архитектура
Браузер (Jinja, CSS, JS) → Flask → ограничение загрузки, Pillow → RGB и EXIF orientation → стандартный ViT → scores → SQLite → JSON → интерфейс.
- app.py: фабрика сервера, маршруты, защитный заголовок X-Requested-With, same-origin, локальный Host, CSP.
- detector.py: загрузка один раз, eval/inference_mode, блокировка, проверка labels и логитов.
- imaging.py: декодирование, allowlist EXIF, серый фон для alpha; диагностика на копии ≤512 px. 64 интервала 0..256, нормировка количеством пикселей. Лапласиан 4-соседний, дисперсия без границ. FFT от яркости без DC, доля энергии вне радиуса 0,25 цикла/пиксель; логарифмический спектр нормирован к 0..255, отображается 32×32. Не влияет на модель.
- storage.py: SQLite, индексы по дате и категории. analyses: id, date, filename, ai_score, verdict, duration_ms, data JSON (остальные обязательные поля). experiments: конфигурация и состояние; experiment_items FK, данные каждого прогона JSON, связь по SHA-256. Параметризованные SQL; оригиналы не сохраняются.
- experiments.py: один фоновый поток, независимые преобразования, результаты записываются по одному, после остановки незавершённый эксперимент partial.
- metrics.py: бинарные метрики и coverage с Н/Д; AUC через сравнение пар с половиной веса при равенстве.
API: GET /api/health, /api/model/info; POST /api/analyze (image); GET/DELETE /api/history, /api/history/<id>, GET /api/history/export, /api/history/<id>/report, /api/stats. POST/GET /api/experiments, GET/DELETE /api/experiments/<id>, GET /api/experiments/<id>/export и /report. Все изменения требуют X-Requested-With: RealOrAI. Для очистки history дополнительно JSON confirm:true. Ошибки: error.code и error.message. Отчёты JSON (не PDF). Даты UTC ISO.
