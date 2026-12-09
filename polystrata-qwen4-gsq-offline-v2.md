# PolyStrata + Qwen4 GSQ-RCO — полностью офлайн на Linux

**Дата:** 08.12.2026. Целевая система: Linux x86_64, RTX 3050 8 ГБ (Ampere), 32 ГБ RAM, CUDA 13.2. Модель: Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS. Начальный контекст 32768, KV Q8_0, встроенный MTP, без зрения. Все команды ниже — Bash. Компиляция движка не нужна.

## 1. Что скачать на машине с интернетом

- [Исходники PolyStrata, коммит d2eb4cd](https://github.com/simplexai-labs/PolyStrata/archive/d2eb4cd.zip) — добавлена семья qwen4-gsq.
- [Движок Linux CUDA 13, poly.12 (87,9 МиБ)](https://github.com/simplexai-labs/PolyStrata/releases/download/v0.2.20-poly.12/strata-poly-linux-x64-cuda13-7c16e2d38bef8f3b.tar.gz). [Релиз](https://github.com/simplexai-labs/PolyStrata/releases/tag/v0.2.20-poly.12).
- [Модель IQ3_XXS, первый GGUF (15,5 ГБ)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf).
- [Таблица n-gram BF16 (41 ГБ)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf) — предпочтительно для качества.
- [Альтернатива: таблица Q8_0 (21,76 ГБ)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) — нужна только вместо BF16, а не вместе с ней. Штатный setup использует именно её.

BF16 не требует 41 ГБ RAM: таблица читается с SSD. Авторы модели использовали BF16 для своих тестов; Q8_0 отдельно не тестировали. Для комплекта BF16 выделить минимум 65–75 ГБ свободного места на SSD, больше при сохранении копий. Скачивать актуальный первый GGUF: 7 декабря авторы обновили встроенный MTP.

На офлайн-ПК заранее проверить:

```bash
python3 --version
python3 -m venv --help
nvidia-smi
uname -m
ldd --version | head -1
```

Если Python/venv отсутствуют, заранее перенести соответствующие deb-пакеты с зависимостями для точного выпуска ОС. Ниже предполагается, что они уже есть. CUDA 13.2 не заменяет проверку драйвера и наличия runtime-библиотек.

## 2. Подготовить переносимый комплект

На Linux или WSL с интернетом, с той же версией Python и совместимым дистрибутивом, что и на целевой машине (например, Python 3.12 на Ubuntu 24.04). Не скачивать Windows wheels.

```bash
mkdir -p ~/poly-offline
cd ~/poly-offline
git clone https://github.com/simplexai-labs/PolyStrata.git
git -C PolyStrata checkout d2eb4cd
mkdir -p wheels prebuilt models/qwen4 packs
```

Если используешь ZIP исходников, распакуй его вместо git clone, переименуй каталог в `PolyStrata`.

Положи архив движка в `prebuilt/`. Проверь SHA-256:

```bash
cd ~/poly-offline
printf '%s  %s\n' \
 ab51d2677c1d518257a7ab624649d1370028f5e951fb27f3da0eebd3a3189e74 \
 prebuilt/strata-poly-linux-x64-cuda13-7c16e2d38bef8f3b.tar.gz | sha256sum -c -
```

Скачай Python wheels (команда должна закончиться успешно до переноса):

```bash
python3 -m venv .download-venv
source .download-venv/bin/activate
python -m pip download --only-binary=:all: -d wheels \
 -r PolyStrata/terminal/requirements.txt \
 -r PolyStrata/terminal/requirements-monitor.txt \
 nvidia-cublas==13.0.2.14 nvidia-cuda-runtime==13.0.96
```

Если версия Python на двух машинах отличается, используй интерпретатор целевой версии для этой команды. В качестве проверки можно установить wheels в отдельный чистый venv через `--no-index`. Ссылки: [requirements.txt](https://github.com/simplexai-labs/PolyStrata/blob/d2eb4cd/terminal/requirements.txt), [CUDA cuBLAS](https://pypi.org/project/nvidia-cublas/), [CUDA runtime](https://pypi.org/project/nvidia-cuda-runtime/).

Помести первый GGUF и выбранную таблицу в `models/qwen4/`. Переименуй таблицу в имя второго шарда:

```bash
cd ~/poly-offline/models/qwen4
mv Qwen4-35B-A3B-ngram-BF16.gguf \
 Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
# Если выбрана Q8_0, вместо BF16 укажи Q8_0 в исходном имени.
ls -lh
```

Не склеивать GGUF, не скачивать оба варианта таблицы. Должны быть два файла с одинаковым префиксом и номерами 00001 и 00002.

Можно подготовить токенизатор уже здесь (не требует GPU):

```bash
cd ~/poly-offline
python -m pip install --no-index --find-links="$PWD/wheels" \
 -r PolyStrata/terminal/requirements.txt
python PolyStrata/terminal/tools/strata_tokenizer.py \
 --gguf "$PWD/models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" \
 --out "$PWD/packs/qwen4-gsq-iq3_xxs"
ls packs/qwen4-gsq-iq3_xxs/tokenizer
```

Перенеси каталоги `PolyStrata`, `wheels`, `prebuilt`, `models`, `packs`. `.download-venv` не переносить. Используй файловую систему с поддержкой файлов >4 ГБ (не FAT32).

## 3. На офлайн-ПК: установить зависимости и распаковать движок

Для примера комплект расположен в `~/poly-offline`. Если каталог другой, поменяй ROOT. Создание venv локально не требует сети при наличии python3-venv.

```bash
cd ~/poly-offline
export ROOT="$PWD"
python3 -m venv "$ROOT/PolyStrata/terminal/.venv"
source "$ROOT/PolyStrata/terminal/.venv/bin/activate"
export PIP_NO_INDEX=1
export PIP_FIND_LINKS="$ROOT/wheels"
python -m pip install -r "$ROOT/PolyStrata/terminal/requirements.txt" \
 -r "$ROOT/PolyStrata/terminal/requirements-monitor.txt" \
 nvidia-cublas==13.0.2.14 nvidia-cuda-runtime==13.0.96
python -m pip check
mkdir -p "$ROOT/engine"
tar -xzf "$ROOT/prebuilt/strata-poly-linux-x64-cuda13-7c16e2d38bef8f3b.tar.gz" -C "$ROOT/engine"
find "$ROOT/engine" -type f -name strata-poly
```

Подготовь пути к динамическим библиотекам (включая библиотеки из wheels):

```bash
export ENGINE="$(find "$ROOT/engine" -type f -name strata-poly -print -quit)"
chmod +x "$ENGINE"
export EXTRA_LIBS="$(find "$VIRTUAL_ENV" "$ROOT/engine" -type f -name '*.so*' -printf '%h\n' | sort -u | paste -sd: -)"
export LD_LIBRARY_PATH="$(dirname "$ENGINE"):$EXTRA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd "$ENGINE" | grep 'not found' || true
"$ENGINE" --help
```

Если обнаружены отсутствующие `.so`, не продолжать до устранения. Не устанавливать полный CUDA Toolkit только ради этого; сначала проверить системные CUDA-библиотеки и wheels. Если отсутствует libcuda.so.1 — проверить драйвер NVIDIA. Если `GLIBC` не подходит — нужен совместимый дистрибутив/бинарник.

## 4. Подготовка модели без setup.sh

Этот путь специально обходит скачивание, проверку версии/хеша движка и возможную автоматическую сборку в установщике. Используем тот же инструмент извлечения токенизатора, что и штатный setup. Если токенизатор уже подготовлен на шаге 2, повторять не нужно.

```bash
export PACK="$ROOT/packs/qwen4-gsq-iq3_xxs"
export MODEL="$ROOT/models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
if [ ! -f "$PACK/tokenizer/vocab.json" ]; then
 python "$ROOT/PolyStrata/terminal/tools/strata_tokenizer.py" \
  --gguf "$MODEL" --out "$PACK"
fi
ls -lh "$PACK/tokenizer"
```

**Expert-profile:** в реализации `install_qwen4` установщик просто формирует путь `pack/expert-profile.txt` и передаёт его движку; отдельного генератора профиля в этой ветке нет. Не подставляй профиль Inkling или другой модели. В ручной конфигурации ниже профиль добавляется, если соответствующий файл уже есть; иначе запускаем без него (без предварительно заданного профиля экспертов).

## 5. Сформировать JSON автоматически, без ручной правки путей

Выполнить в той же оболочке, где заданы ROOT, ENGINE, MODEL, PACK и EXTRA_LIBS. Скрипт создаёт конфигурацию по схеме `install_qwen4` и учитывает реальные пути на Linux. MTP включён по умолчанию: не добавляем `--no-draft`, `mtp: false` или посторонний `--draft-model`.

```bash
python - <<'PY'
import json, os
from pathlib import Path
r = Path(os.environ['ROOT'])
e = Path(os.environ['ENGINE'])
m = Path(os.environ['MODEL'])
p = Path(os.environ['PACK'])
t = r / 'PolyStrata/terminal'
assert e.is_file() and m.is_file()
assert m.with_name(m.name.replace('00001-of-', '00002-of-')).is_file()
assert (p / 'tokenizer/vocab.json').is_file()
a = ['--model', str(m), '--max-context', '32768', '--kv', 'q8_0']
profile = p / 'expert-profile.txt'
if profile.is_file():
    a += ['--expert-profile', str(profile)]
libs = list(dict.fromkeys([str(e.parent)] + [x for x in os.environ.get('LD_LIBRARY_PATH','').split(':') if x]))
c = dict(exe=str(e), args=a, cwd=str(t), tokenizer=str(p/'tokenizer'),
         model_name='qwen4-35b-a3b-gsq-rco-iq3_xxs',
         display_name='Qwen4-35B-A3B GSQ-RCO IQ3_XXS', arch='qwen4exp',
         log=str(t/'strata-qwen4-gsq-iq3_xxs.log'), lib_dirs=libs,
         port=8080, gpu=0, gpus_asked=True, args_written=a.copy())
f = t / 'strata-qwen4-gsq-iq3_xxs.json'
f.write_text(json.dumps(c, indent=2)+'\n')
print(f)
PY
```

В JSON нет `--serve`: серверная обёртка добавляет этот параметр при запуске дочернего движка. `args` — реальные параметры запуска; `args_written` — снимок для учёта правок установщиком. Сокращённый пример JSON (пути условные, скрипт выше создаёт реальные):

```json
{
  "exe": "/home/user/poly-offline/engine/strata-poly",
  "args": ["--model", "/home/user/poly-offline/models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", "--max-context", "32768", "--kv", "q8_0"],
  "cwd": "/home/user/poly-offline/PolyStrata/terminal",
  "tokenizer": "/home/user/poly-offline/packs/qwen4-gsq-iq3_xxs/tokenizer",
  "model_name": "qwen4-35b-a3b-gsq-rco-iq3_xxs",
  "arch": "qwen4exp",
  "port": 8080,
  "gpu": 0
}
```

## 6. Запустить сервер и сделать постоянный скрипт запуска

```bash
cd "$ROOT/PolyStrata/terminal"
./.venv/bin/python serve/server.py --engine strata \
 --config strata-qwen4-gsq-iq3_xxs.json --port 8080
```

В другом терминале:

```bash
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
 -H 'Content-Type: application/json' \
 -H 'Authorization: Bearer local' \
 -d '{"model":"qwen4-35b-a3b-gsq-rco-iq3_xxs","messages":[{"role":"user","content":"Напиши короткую функцию на Python, складывающую два числа."}],"max_tokens":512}'
```

Для следующих запусков создай `~/poly-offline/run-qwen4.sh`:

```bash
#!/usr/bin/env bash
set -e
cd "$(dirname "$(readlink -f "$0")")/PolyStrata/terminal"
exec ./.venv/bin/python serve/server.py --engine strata \
 --config strata-qwen4-gsq-iq3_xxs.json --port 8080
```

`chmod +x ~/poly-offline/run-qwen4.sh`, затем `~/poly-offline/run-qwen4.sh`. Конфигурация содержит пути к библиотекам; при проблемах с загрузкой повтори экспорт LD_LIBRARY_PATH из шага 3.

Для Pi/OpenCode: OpenAI-compatible API `http://127.0.0.1:8080/v1`, model ID `qwen4-35b-a3b-gsq-rco-iq3_xxs`, ключ `local` (если клиент требует ключ). Сервер оставляем на localhost.

## 7. Альтернативный путь: штатный установщик

Поддержка `qwen4-gsq` появилась в коммите d2eb4cd после сборки poly.12. Изменение касается setup, но автоматический подбор архива зависит от хеша исходников. Поэтому успешное автоматическое использование конкретного архива не гарантировано. Ветка setup по умолчанию выбирает Q8_0 n-gram. Для неё на подключённой Linux-машине можно выполнить:

```bash
cd ~/poly-offline/PolyStrata
./setup.sh --setup --family qwen4-gsq --model IQ3_XXS \
 --context 32768 --kv q8_0 --mtp on --vision no --gpu 0 \
 --gguf-dir "$HOME/poly-offline/models/qwen4" \
 --port 8080 --yes --no-start
```

Только если в каталоге лежит ожидаемая Q8_0 таблица; BF16 может не пройти штатную проверку закреплённого хеша. `--no-start` подготавливает модель и JSON, но не исключает загрузок. Если setup хочет сеть/компиляцию, используй ручной путь выше. Не добавляй `--build`. Можно указать `STRATA_POLY_PREBUILT_URL` на локальный каталог архивов, но это не устраняет проверку ожидаемого имени архива.

## 8. Диагностика, MTP и качество

- Проверить журнал `PolyStrata/terminal/strata-qwen4-gsq-iq3_xxs.log` и `nvidia-smi`. Найти строки о MTP/draft, загрузке экспертов, KV, скорости. Наличие MTP в GGUF ещё не гарантирует, что он поместился в VRAM.
- При OOM/illegal memory access сначала уменьшить `--max-context` до 16384, затем 8192; не менять квант модели и KV на Q4. Для сравнения без MTP временно добавить `--no-draft` в args и перезапустить. Если это помогает, ограничение связано с дополнительной памятью/реализацией драфтера, но точную причину нужно проверять по логам.
- Для максимальной точности KV можно попробовать `fp16` вместо `q8_0` при достаточной VRAM. Q8_0 — компромисс, а не строго без потерь.
- Не включать BasinKV, tail-skip, агрессивные кванты кеша или другие экспериментальные параметры ради скорости до проверки базового режима.
- Не обещаю конкретное число tok/s на RTX 3050: скорость зависит от CPU, пропускной способности RAM, PCIe, SSD и свободной VRAM. После успешного запуска можно повышать контекст ступенями.

## Источники и пределы проверки

- [Добавление GSQ-RCO, issue #568](https://github.com/simplexai-labs/PolyStrata/issues/568).
- [Код setup.py, d2eb4cd](https://github.com/simplexai-labs/PolyStrata/blob/d2eb4cd/terminal/setup.py) — семейство около строк 1485, установка около 12318, формирование JSON около 12534–12615, запуск сервера около 9786.
- [Инструкция Qwen4](https://github.com/simplexai-labs/PolyStrata/blob/main/docs/models/qwen4.md).
- [Карточка GSQ-RCO, таблицы и MTP](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF).
- [Релизы PolyStrata](https://github.com/simplexai-labs/PolyStrata/releases).

Ссылки, наличие архива, SHA-256 и основные параметры сверены с опубликованными исходниками. Полный запуск на реальном Linux с RTX 3050 не выполнялся. Ручной JSON — воспроизведение структуры установщика, а не результат аппаратного теста. Особые точки проверки: ABI Linux/CUDA, поддержка BF16 PLE данным бинарником, работа без заранее созданного expert-profile, наличие всех Python-зависимостей. Не удаляй рабочий предыдущий комплект до проверки новой модели.
