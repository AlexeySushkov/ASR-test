#!/usr/bin/env python3
"""
Пример использования модели GigaAM-RNNT для автоматического распознавания речи
из MP3 файла.

Модель: https://huggingface.co/waveletdeboshir/gigaam-rnnt
"""

import torch
import torchaudio
from transformers import AutoModel, AutoProcessor
import argparse
import os
import sys
from pathlib import Path
import ssl
import urllib3

# Попытка импорта дополнительных библиотек для работы с MP3
try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False

# Отключаем предупреждения SSL
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Настройка SSL для решения проблем с сертификатами
def setup_ssl_fix():
    """Настраивает SSL для решения проблем с сертификатами."""
    try:
        # Создаем неверифицированный SSL контекст
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE
        
        # Устанавливаем переменные окружения для отключения SSL проверки
        os.environ['CURL_CA_BUNDLE'] = ''
        os.environ['REQUESTS_CA_BUNDLE'] = ''
        
        print("SSL настройки применены для решения проблем с сертификатами")
        return True
    except Exception as e:
        print(f"Предупреждение: Не удалось настроить SSL: {e}")
        return False


def load_audio_file(file_path: str, target_sample_rate: int = 16000):
    """
    Загружает аудиофайл и преобразует его в требуемый формат.
    Использует несколько методов для загрузки MP3 файлов.
    
    Args:
        file_path: Путь к аудиофайлу
        target_sample_rate: Целевая частота дискретизации (по умолчанию 16 кГц)
    
    Returns:
        tuple: (аудио_данные, частота_дискретизации)
    """
    waveform = None
    sample_rate = None
    
    # Метод 1: Попытка загрузки через torchaudio
    try:
        waveform, sample_rate = torchaudio.load(file_path)
        print(f"Загружен аудиофайл через torchaudio: {file_path}")
    except Exception as e:
        print(f"Torchaudio не смог загрузить файл: {e}")
        
        # Метод 2: Попытка загрузки через librosa
        if LIBROSA_AVAILABLE:
            try:
                print("Попытка загрузки через librosa...")
                audio_data, sample_rate = librosa.load(file_path, sr=target_sample_rate)
                waveform = torch.from_numpy(audio_data).unsqueeze(0)
                print(f"Загружен аудиофайл через librosa: {file_path}")
            except Exception as e2:
                print(f"Librosa не смог загрузить файл: {e2}")
        
        # Метод 3: Попытка загрузки через soundfile
        if waveform is None and SOUNDFILE_AVAILABLE:
            try:
                print("Попытка загрузки через soundfile...")
                audio_data, sample_rate = sf.read(file_path)
                if len(audio_data.shape) > 1:  # Если стерео
                    audio_data = audio_data.mean(axis=1)
                waveform = torch.from_numpy(audio_data).unsqueeze(0)
                print(f"Загружен аудиофайл через soundfile: {file_path}")
            except Exception as e3:
                print(f"Soundfile не смог загрузить файл: {e3}")
    
    if waveform is None:
        print("Не удалось загрузить аудиофайл ни одним из методов.")
        print("Убедитесь, что:")
        print("1. Файл существует и доступен для чтения")
        print("2. Установлены необходимые зависимости: pip install librosa soundfile")
        print("3. Для MP3 файлов может потребоваться: pip install torchaudio[ffmpeg]")
        sys.exit(1)
    
    # Если файл стерео, конвертируем в моно
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    
    # Ресемплируем до целевой частоты дискретизации
    if sample_rate != target_sample_rate:
        resampler = torchaudio.transforms.Resample(sample_rate, target_sample_rate)
        waveform = resampler(waveform)
        sample_rate = target_sample_rate
    
    print(f"Длительность: {waveform.shape[1] / target_sample_rate:.2f} секунд")
    print(f"Частота дискретизации: {target_sample_rate} Гц")
    
    return waveform, target_sample_rate


def transcribe_audio(waveform, sample_rate, model, processor):
    """
    Выполняет распознавание речи.
    
    Args:
        waveform: Аудио данные
        sample_rate: Частота дискретизации
        model: Загруженная модель
        processor: Процессор для модели
    
    Returns:
        str: Распознанный текст
    """
    try:
        # Подготавливаем входные данные
        input_features = processor(
            waveform[0], 
            sampling_rate=sample_rate, 
            return_tensors="pt"
        )
        
        print("Выполняется распознавание речи...")
        
        # Выполняем распознавание
        with torch.no_grad():
            pred_ids = model.generate(**input_features)
        
        # Декодируем результат
        transcription = processor.batch_decode(pred_ids, group_tokens=False)[0]
        
        return transcription
        
    except Exception as e:
        print(f"Ошибка при распознавании речи: {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Распознавание речи с помощью модели GigaAM-RNNT"
    )
    parser.add_argument(
        "audio_file", 
        help="Путь к MP3 или другому аудиофайлу"
    )
    parser.add_argument(
        "--output", "-o", 
        help="Путь для сохранения результата (опционально)"
    )
    parser.add_argument(
        "--model", 
        default="waveletdeboshir/gigaam-rnnt",
        help="Название модели на Hugging Face (по умолчанию: waveletdeboshir/gigaam-rnnt)"
    )
    
    args = parser.parse_args()
    
    # Проверяем существование файла
    if not os.path.exists(args.audio_file):
        print(f"Ошибка: Файл {args.audio_file} не найден")
        sys.exit(1)
    
    print("=" * 60)
    print("GigaAM-RNNT - Автоматическое распознавание речи")
    print("=" * 60)
    
    # Загружаем аудиофайл
    waveform, sample_rate = load_audio_file(args.audio_file)
    
    print("\nЗагружается модель...")
    
    # Настраиваем SSL перед загрузкой модели
    setup_ssl_fix()
    
    try:
        # Загружаем процессор и модель с отключенной SSL проверкой
        print("Загружается процессор...")
        processor = AutoProcessor.from_pretrained(
            args.model, 
            trust_remote_code=True,
            use_auth_token=False
        )
        
        print("Загружается модель...")
        model = AutoModel.from_pretrained(
            args.model, 
            trust_remote_code=True,
            use_auth_token=False
        )
        model.eval()
        print("Модель успешно загружена!")
        
    except Exception as e:
        print(f"Ошибка при загрузке модели: {e}")
        print("\nПопробуйте следующие решения:")
        print("1. Проверьте интернет-соединение")
        print("2. Попробуйте использовать VPN")
        print("3. Установите сертификаты SSL:")
        print("   pip install --upgrade certifi")
        print("4. Или запустите с отключенной SSL проверкой:")
        print("   set CURL_CA_BUNDLE= && set REQUESTS_CA_BUNDLE= && python asr_example.py your_file.mp3")
        sys.exit(1)
    
    # Выполняем распознавание
    transcription = transcribe_audio(waveform, sample_rate, model, processor)
    
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТ РАСПОЗНАВАНИЯ:")
    print("=" * 60)
    print(transcription)
    print("=" * 60)
    
    # Сохраняем результат, если указан путь
    if args.output:
        try:
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(transcription)
            print(f"\nРезультат сохранен в файл: {args.output}")
        except Exception as e:
            print(f"Ошибка при сохранении результата: {e}")


if __name__ == "__main__":
    main()
