# Обнаружение поддельной речи

В этом проекте я обучил модель для обнаружения синтезированной и преобразованной речи на датасете **ASVspoof 2019 Logical Access**.

## Архитектура

За основу взял архитектуру **LCNN (Light CNN)** из статьи [«STC Antispoofing Systems for the ASVspoof2019 Challenge» (2019)](https://arxiv.org/abs/1904.05576) и реализовал её на PyTorch. В  реализации получилась следующая последовательность слоёв(числа после Conv обозначают количество выходных каналов до MFM):

```text
Вход: 1 × 60 × 750
Conv 5×5 (64) → MFM → MaxPool 2×2
Conv 1×1 (64) → MFM → BatchNorm
Conv 3×3 (96) → MFM → MaxPool 2×2 → BatchNorm
Conv 1×1 (96) → MFM → BatchNorm
Conv 3×3 (128) → MFM → MaxPool 2×2
Conv 1×1 (128) → MFM → BatchNorm
Conv 3×3 (64) → MFM → BatchNorm
Conv 1×1 (64) → MFM → BatchNorm
Conv 3×3 (64) → MFM → MaxPool 2×2
Flatten: 4416
Linear 4416 → 160 → MFM (80)
Dropout 0,75 → BatchNorm → Linear 80 → 2
Выход: bona fide / spoof
```
## Итоги

- **LFCC-признаки**: 20 коэффициентов + delta и delta-delta.
- Аудио 16 кГц, окно 20 мс и шаг 10 мс. Короткие признаки я дополнял нулями, длинные обрезал до 750 кадров.
- использовал PyTorch и TorchAudio, а метрики отслеживал в Comet ML.
- Модель обучалась до 40 эпох с Adam, CrossEntropyLoss и batch size 8. Начальный learning rate — `3e-4`, каждые 10 эпох я уменьшал его вдвое.

## Результат

- **Лучший dev EER — 0,5881%.**

Основная метрика EER — значение в точке равенства частоты принятия поддельной речи и отклонения настоящей. Чем меньше, тем лучше.

Я пока не подтвердил, что сохранённые eval-предсказания получены именно весами с лучшим dev EER.
