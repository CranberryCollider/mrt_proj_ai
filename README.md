# Сегментация опухоли головного мозга на МРТ

Учебная настольная программа для послойной (2D) сегментации опухоли на магнитно-резонансных срезах: подготовка данных, обучение нейросети, проверка, просмотр масок, базовая работа с DICOM.

Репозиторий: [github.com/CranberryCollider/mrt_proj_ai](https://github.com/CranberryCollider/mrt_proj_ai)

> Не является медицинским изделием. Только для учебных и исследовательских целей.

## Быстрый старт

```bash
git clone https://github.com/CranberryCollider/mrt_proj_ai.git
cd mrt_proj_ai
pip install -r requirements.txt
# Arch/CachyOS: pacman -S python-pytorch-cuda python-numpy python-pillow python-tkinter python-pydicom
python3 desktop_app.py
```

## Данные

Снимки и веса моделей в репозиторий **не входят** (слишком большой объём). Инструкции:

- `data/DATASETS.md` — где скачать LGG и BRISC
- после загрузки LGG: положить в `data/lgg/raw/kaggle_3m/`, нажать «Разделить набор данных» в GUI
- BRISC: `python3 data/brisc2025/adapt_for_neuroslop.py`

## Документация

| Файл | Описание |
|------|----------|
| [ДОКУМЕНТАЦИЯ_ПОЛЬЗОВАТЕЛЯ.md](ДОКУМЕНТАЦИЯ_ПОЛЬЗОВАТЕЛЯ.md) | Руководство пользователя |
| [ДОКУМЕНТАЦИЯ_КОДА.md](ДОКУМЕНТАЦИЯ_КОДА.md) | Описание модулей и API |

## Структура

| Файл | Назначение |
|------|------------|
| `desktop_app.py` | Графический интерфейс |
| `data_io.py` | Наборы данных, manifest, предобработка |
| `model.py` | U-Net, Attention U-Net |
| `train.py` / `test.py` | Обучение и проверка |
| `storage.py` | Реестр сохранённых моделей |
| `dicom_act.py` | Сканирование DICOM-папки |

## Запуск из командной строки

```bash
python3 dicom_act.py /path/to/dicom --model models/<id>/model.pt
```
