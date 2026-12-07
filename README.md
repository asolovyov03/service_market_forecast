# Прогноз рынка услуг РФ

Цель проекта — прогнозировать помесячный оборот 13 категорий платных услуг населению России в текущих рублях.

## Настройка окружения

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements.lock -e .
```

## Помесячные данные ЕМИСС

Из корня проекта можно скачать версию исходных данных и собрать из неё CSV. Для повторной сборки без сети передайте сохранённый путь в `services_forecast.target`.

```bash
export PYTHONPATH="$PWD/src"
snapshot=$(python -m services_forecast.fedstat)
python -m services_forecast.target "$snapshot"
```

Исходные ответы и параметры запроса сохраняются в `data/raw/fedstat/`, результат — в `data/processed/<версия>/monthly.csv`. Столбцы `rub_02` … `rub_34` содержат суммы в рублях по выбранным строкам формы П (услуги). При пропуске категории `total_rub` пуст, а `complete` равен `False`.
