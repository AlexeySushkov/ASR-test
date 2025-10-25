#!/usr/bin/env python3
"""
Простой пример использования модели GigaAM-RNNT
для быстрого тестирования с MP3 файлом.
"""

import torch
import torchaudio
from transformers import AutoModel, AutoProcessor
import ssl
import urllib3
import os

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
        # Устанавливаем переменные окружения для отключения SSL проверки
        os.environ['CURL_CA_BUNDLE'] = ''
        os.environ['REQUESTS_CA_BUNDLE'] = ''
        print("SSL настройки применены")
        return True
    except Exception as e:
        print(f"Предупреждение: Не удалось настроить SSL: {e}")
        return False


def simple_transcribe(mp3_file_path):
    """
    Простая функция для распознавания речи из MP3 файла.
    
    Args:
        mp3_file_path (str): Путь к MP3 файлу
    
    Returns:
        str: Распознанный текст
    """
    print(f"Загружается файл: {mp3_file_path}")
    
    # Загружаем аудиофайл с несколькими методами
    waveform = None
    sample_rate = None
    
    # Метод 1: Попытка загрузки через torchaudio
    try:
        waveform, sample_rate = torchaudio.load(mp3_file_path)
        print("Файл загружен через torchaudio")
    except Exception as e:
        print(f"Torchaudio не смог загрузить файл: {e}")
        
        # Метод 2: Попытка загрузки через librosa
        if LIBROSA_AVAILABLE:
            try:
                print("Попытка загрузки через librosa...")
                audio_data, sample_rate = librosa.load(mp3_file_path, sr=16000)
                waveform = torch.from_numpy(audio_data).unsqueeze(0)
                print("Файл загружен через librosa")
            except Exception as e2:
                print(f"Librosa не смог загрузить файл: {e2}")
        
        # Метод 3: Попытка загрузки через soundfile
        if waveform is None and SOUNDFILE_AVAILABLE:
            try:
                print("Попытка загрузки через soundfile...")
                audio_data, sample_rate = sf.read(mp3_file_path)
                if len(audio_data.shape) > 1:  # Если стерео
                    audio_data = audio_data.mean(axis=1)
                waveform = torch.from_numpy(audio_data).unsqueeze(0)
                print("Файл загружен через soundfile")
            except Exception as e3:
                print(f"Soundfile не смог загрузить файл: {e3}")
    
    if waveform is None:
        raise Exception("Не удалось загрузить аудиофайл ни одним из методов")
    
    # Конвертируем в моно, если нужно
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    
    # Ресемплируем до 16 кГц (если еще не сделано)
    if sample_rate != 16000:
        resampler = torchaudio.transforms.Resample(sample_rate, 16000)
        waveform = resampler(waveform)
    
    print("Загружается модель...")
    
    # Настраиваем SSL перед загрузкой модели
    setup_ssl_fix()
    
    # Загружаем модель и процессор
    processor = AutoProcessor.from_pretrained(
        "waveletdeboshir/gigaam-rnnt", 
        trust_remote_code=True,
        use_auth_token=False
    )
    model = AutoModel.from_pretrained(
        "waveletdeboshir/gigaam-rnnt", 
        trust_remote_code=True,
        use_auth_token=False
    )
    model.eval()
    
    print("Выполняется распознавание...")
    
    # Подготавливаем входные данные
    input_features = processor(waveform[0], sampling_rate=16000, return_tensors="pt")
    
    # Распознаем речь
    with torch.no_grad():
        pred_ids = model.generate(**input_features)
    
    # Декодируем результат
    transcription = processor.batch_decode(pred_ids, group_tokens=False)[0]
    
    return transcription


if __name__ == "__main__":
    # Замените на путь к вашему MP3 файлу
    mp3_file = "sample.mp3"  # Укажите путь к вашему MP3 файлу
    
    try:
        result = simple_transcribe(mp3_file)
        print("\n" + "="*50)
        print("РЕЗУЛЬТАТ:")
        print("="*50)
        print(result)
        print("="*50)
    except FileNotFoundError:
        print(f"Файл {mp3_file} не найден!")
        print("Пожалуйста, укажите правильный путь к MP3 файлу в переменной mp3_file")
    except Exception as e:
        print(f"Произошла ошибка: {e}")
        print("Убедитесь, что установлены все зависимости: pip install -r requirements.txt")
