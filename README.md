# Bird species classifier
Проект для классификации видов птиц на датасете **CUB-200-2011**  
Реализован с использованием **PyTorch Lightning**, **Hydra**, **DVC**.

---

## Что сделано (по заданию)

- CLI-запуск обучения (`bird-classifier`)
- Конфиги через Hydra (`configs/`)
- Модель `ResNet50` с transfer learning
- Datamodule для CUB-200-2011
- Чекпоинты (`ModelCheckpoint`)
- Возможность resume из чекпоинта
- `toy` режим для быстрого теста
- DVC для трекинга `data/raw` (без коммита данных)

---

## Структура данных

Ожидается:
data/raw/CUB_200_2011/
images/
images.txt
image_class_labels.txt
train_test_split.txt

Обучение ResNet50 на CUB

bird-classifier model=resnet50 data=cub \
  train.fast_dev_run=false train.max_epochs=80 \
  train.enable_checkpointing=true data.num_workers=4

Финальный чекпоинт загружен отдельно (Google Drive) - https://drive.google.com/file/d/1xfTvUKzsQqnYrKwYOr9M1EgmPCA1FLYu/view?usp=sharing
