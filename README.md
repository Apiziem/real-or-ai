# Real or AI — Rust desktop

## Запуск (Windows 10/11, x64)

1. Откройте [Releases](https://github.com/Apiziem/real-or-ai/releases).
2. Скачайте `Real-or-AI-v0.3.1-Windows-x64.exe`.
3. Запустите файл и выберите изображение либо перетащите его в окно. Извлекать архив, скачивать модель или устанавливать зависимости не нужно.
4. Результат появляется после локального вычисления. При первом анализе модель загружается в память; последующие анализы используют её повторно.

Поддерживаются JPEG, PNG и WebP, до 20 МиБ и 40 Мп; анимации отклоняются. Оценка модели не является доказательством происхождения картинки. Уверенный результат не гарантирует корректной классификации.

## Сборка разработчиком

Rust stable, Cargo. Linux может потребовать библиотеки X11/Wayland/OpenGL и XDG Desktop Portal для диалогов.

```sh
cargo build --release --locked
```

[Веса модели, фиксированная ревизия](https://huggingface.co/aaronkantrowitz/ai-image-detection/resolve/a6661e07d38f1a097bba07ca9415538819278f09/model.safetensors). SHA-256: `4f5d0d4e8e6475faccca9385a2869648bb1f18d3f64c0239ad2bca909d3adc50`.

```sh
cargo run --release -- --model model.safetensors
cargo run --release -- --model model.safetensors --self-test test-result.txt
```

## Проверочные изображения 

[Real_or_AI_test.zip](https://github.com/user-attachments/files/36502052/Real_or_AI_test.zip)


