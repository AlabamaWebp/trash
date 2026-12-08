# PolyStrata + Qwen 4: офлайн-установка на Linux

**Целевая машина:** Linux x86_64, RTX 3050 8 ГБ, 32 ГБ RAM, CUDA 13.2. Python-пакеты и движок переносим готовыми, без компиляции на офлайн-ПК.

## 1. Проверить Python на офлайн-ПК

```bash
python3 --version
```

Далее используется Python 3.12. Если версия другая — скачивать пакеты под неё. Модуль `venv` должен быть установлен; иначе заранее подготовить соответствующий пакет `python3-venv` и его зависимости.

## 2. Подготовить комплект на ПК с интернетом

Использовать Linux или WSL (желательно с той же версией Ubuntu и Python, что и на целевой машине).

```bash
git clone https://github.com/simplexai-labs/PolyStrata.git
cd PolyStrata
git checkout v0.2.20-poly.12
mkdir -p wheels prebuilt

python3.12 -m pip download --only-binary=:all: \
  -r terminal/requirements.txt \
  -r terminal/requirements-monitor.txt \
  nvidia-cublas==13.0.2.14 \
  nvidia-cuda-runtime==13.0.96 \
  -d wheels
```

Скачать архив `strata-poly-linux-x64-cuda13-*.tar.gz` из [релизов PolyStrata](https://github.com/simplexai-labs/PolyStrata/releases) и положить в `prebuilt/`. Версии исходников и движка должны совпадать. Если используется другой релиз, заменить тег и сверить список зависимостей с его исходниками.

Скачать модель (все необходимые GGUF):

- [Unsloth Qwen4 UD-Q4_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M)
- [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) — альтернативный вариант; нужна соответствующая таблица n-gram/PLE.

Перенести папку `PolyStrata/` и файлы модели на офлайн-ПК.

## 3. Установить Python-зависимости офлайн

Из корня `PolyStrata/`:

```bash
python3 -m venv terminal/.venv
source terminal/.venv/bin/activate

export PIP_NO_INDEX=1
export PIP_FIND_LINKS="$PWD/wheels"

python -m pip install -r terminal/requirements.txt \
  -r terminal/requirements-monitor.txt \
  nvidia-cublas==13.0.2.14 \
  nvidia-cuda-runtime==13.0.96
python -m pip check
```

## 4. Попробовать штатный запуск

Все части Unsloth GGUF должны лежать рядом с оригинальными именами. Заменить путь к модели на фактический.

```bash
export STRATA_POLY_PREBUILT_URL="$PWD/prebuilt/"

./setup.sh --setup \
  --custom-gguf /models/Qwen4/ \
  --context 32768 \
  --vision no \
  --gpu 0 \
  --port 8080 \
  --yes
```

При успешном запуске проверить API:

```bash
curl http://127.0.0.1:8080/v1/models
```

Для Pi/OpenCode использовать OpenAI-совместимый адрес `http://127.0.0.1:8080/v1`.

## 5. Если установщик не работает

Проверить сам движок отдельно:

```bash
mkdir -p engine-local
tar -xzf prebuilt/strata-poly-linux-x64-cuda13-*.tar.gz -C engine-local
find engine-local -name strata-poly -type f
```

Перейти в директорию с найденным бинарником:

```bash
./strata-poly --help
ldd ./strata-poly | grep 'not found'
```

Проверить загрузку модели (имя файла заменить фактическим):

```bash
./strata-poly --serve \
  --model /models/Qwen4/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --max-context 32768 \
  --kv q8_0 \
  --ple-direct
```

`--serve` запускает протокол движка для серверной обёртки, а не самостоятельный HTTP API.

**Ограничение:** инструкция собрана из предыдущего обсуждения; полный офлайн-цикл не проверен. Точные имена архивов, параметры `setup.sh`, способ указания локального архива и совместимость GSQ-RCO необходимо сверить с выбранным релизом. `PIP_NO_INDEX=1` запрещает pip обращаться к индексам, но не исключает сетевые запросы самого установщика. Если установка не проходит, наиболее простой запасной вариант — portable-сборка [llama.cpp от Unsloth](https://github.com/unslothai/llama.cpp/releases).
