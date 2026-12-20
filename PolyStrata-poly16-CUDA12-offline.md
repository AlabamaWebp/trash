# PolyStrata poly.16 — офлайн-сборки CUDA 12

Исходники: [v0.2.20-poly.16](https://github.com/simplexai-labs/PolyStrata/releases/tag/v0.2.20-poly.16), коммит `bb3381bda362cfac82dd15ae5ff791f95672f9ce`.

| ОС | Архив | SHA‑256 |
| --- | --- | --- |
| ALT Linux x86‑64, RTX 3050 (SM 86) | [Один `.tar.xz` (504 МиБ)](https://gofile.io/d/3RALg0av) | `86be37fe92bff42dc0b953426e936dd5460abc8bff66b7c5fbac2fedeabeaaf2` |
| Windows 10 x64 | Сборка ещё не опубликована | |

В архиве CUDA 12.9 Update 1, `strata-vision`, переносимый Python 3.12 и русская инструкция. `configure.py` только создаёт конфиг; для запуска есть отдельная команда с `serve-config.py`. Используй свои локальные GGUF и mmproj; DFlash2 и веса не включены. Распакуй в отдельную папку: для отката запусти прежнюю poly.15 с её старым конфигом.

Проверки ALT: целостность после повторной распаковки, миграция конфигурации и кодирование PNG на CPU с Qwen4 BF16 mmproj. Генерация на RTX 3050 не проверялась.
