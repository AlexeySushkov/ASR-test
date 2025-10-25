# GigaAM-RNNT - Пример использования для распознавания речи

Этот проект демонстрирует использование модели [GigaAM-RNNT](https://huggingface.co/waveletdeboshir/gigaam-rnnt) для автоматического распознавания русской речи из MP3 и других аудиофайлов.

## Описание модели

GigaAM-RNNT - это модель для автоматического распознавания речи (ASR), оптимизированная для русского языка. Модель использует архитектуру RNN-Transducer (RNN-T) и обучена на большом корпусе русской речи.

## Установка

### 1. Клонируйте репозиторий или скачайте файлы

### 2. Автоматическая установка зависимостей

**Рекомендуемый способ:**
```bash
python install_dependencies.py
```

### 3. Ручная установка зависимостей

```bash
pip install -r requirements.txt
```

### 4. Дополнительная настройка для MP3 файлов

**На Windows:**
```bash
pip install torchaudio[ffmpeg]
```

**На Linux/Mac:**
```bash
# Установите ffmpeg через системный пакетный менеджер
# Ubuntu/Debian:
sudo apt-get install ffmpeg

# macOS (с Homebrew):
brew install ffmpeg
```

### 5. Решение проблем с загрузкой MP3

Если возникают ошибки с TorchCodec, скрипт автоматически попробует альтернативные методы:
- **librosa** - универсальная библиотека для работы с аудио
- **soundfile** - быстрая библиотека для чтения аудиофайлов

Эти библиотеки уже включены в requirements.txt и будут установлены автоматически.

### 6. Решение проблем с SSL сертификатами

Если возникают ошибки SSL при загрузке модели:

**Автоматическое исправление:**
```bash
python ssl_fix.py
```

**Ручное исправление:**
```bash
# Обновите сертификаты
pip install --upgrade certifi

# Или запустите с отключенной SSL проверкой
set CURL_CA_BUNDLE= && set REQUESTS_CA_BUNDLE= && python asr_example.py your_file.mp3
```

**Альтернативные решения:**
- Используйте VPN
- Проверьте настройки корпоративного файрвола
- Убедитесь, что у вас стабильное интернет-соединение

## Использование

### Базовое использование

```bash
python asr_example.py path/to/your/audio.mp3
```

### Сохранение результата в файл

```bash
python asr_example.py path/to/your/audio.mp3 --output result.txt
```

### Использование другой модели

```bash
python asr_example.py path/to/your/audio.mp3 --model "waveletdeboshir/gigaam-rnnt"
```

## Поддерживаемые форматы

- MP3
- WAV
- FLAC
- M4A
- OGG
- И другие форматы, поддерживаемые torchaudio

## Примеры использования

### Пример 1: Распознавание речи из MP3 файла

```bash
python asr_example.py sample_audio.mp3
```

Вывод:
```
============================================================
GigaAM-RNNT - Автоматическое распознавание речи
============================================================
Загружен аудиофайл: sample_audio.mp3
Длительность: 15.32 секунд
Частота дискретизации: 16000 Гц

Загружается модель...
Модель успешно загружена!
Выполняется распознавание речи...

============================================================
РЕЗУЛЬТАТ РАСПОЗНАВАНИЯ:
============================================================
Привет, это тестовое сообщение для проверки работы системы распознавания речи.
============================================================
```

### Пример 2: Сохранение результата

```bash
python asr_example.py sample_audio.mp3 --output transcription.txt
```

## Программное использование

Вы также можете использовать функции из скрипта в своем коде:

```python
from asr_example import load_audio_file, transcribe_audio
from transformers import AutoModel, AutoProcessor

# Загружаем модель
processor = AutoProcessor.from_pretrained("waveletdeboshir/gigaam-rnnt", trust_remote_code=True)
model = AutoModel.from_pretrained("waveletdeboshir/gigaam-rnnt", trust_remote_code=True)
model.eval()

# Загружаем аудио
waveform, sample_rate = load_audio_file("your_audio.mp3")

# Распознаем речь
transcription = transcribe_audio(waveform, sample_rate, model, processor)
print(transcription)
```

## Требования к системе

- Python 3.8+
- PyTorch 2.0+
- Минимум 4 ГБ RAM (рекомендуется 8 ГБ+)
- GPU не обязательно, но ускорит обработку

## Возможные проблемы и решения

### Ошибка SSL при загрузке модели

**Симптомы:** `SSLError(SSLCertVerificationError(1, '[SSL: CERTIFICATE_VERIFY_FAILED]`

**Решения:**
```bash
# Автоматическое исправление
python ssl_fix.py

# Или вручную
pip install --upgrade certifi
set CURL_CA_BUNDLE= && set REQUESTS_CA_BUNDLE= && python asr_example.py your_file.mp3
```

### Ошибка при загрузке MP3 файлов

Если возникают проблемы с загрузкой MP3 файлов, убедитесь, что установлен ffmpeg:

```bash
# Проверьте установку ffmpeg
ffmpeg -version
```

### Недостаточно памяти

Если у вас мало RAM, попробуйте обрабатывать более короткие аудиофайлы или используйте CPU вместо GPU.

### Медленная работа

Для ускорения работы:
1. Используйте GPU (CUDA)
2. Обрабатывайте файлы частями
3. Используйте более мощное оборудование

### Проблемы с сетью

Если модель не загружается:
1. Проверьте интернет-соединение
2. Попробуйте использовать VPN
3. Проверьте настройки файрвола/прокси

## Лицензия

Этот пример кода предоставляется "как есть" для демонстрационных целей. Модель GigaAM-RNNT имеет свою собственную лицензию, которую можно найти на странице модели в Hugging Face.

## Ссылки

- [Модель GigaAM-RNNT на Hugging Face](https://huggingface.co/waveletdeboshir/gigaam-rnnt)
- [Документация Transformers](https://huggingface.co/docs/transformers/)
- [Документация TorchAudio](https://pytorch.org/audio/stable/index.html)
