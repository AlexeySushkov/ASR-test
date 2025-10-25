#!/usr/bin/env python3
"""
Скрипт для автоматической установки всех необходимых зависимостей
для работы с моделью GigaAM-RNNT и MP3 файлами.
"""

import subprocess
import sys
import os


def run_command(command, description):
    """Выполняет команду и выводит результат."""
    print(f"\n{description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, 
                              capture_output=True, text=True)
        print(f"✓ {description} - успешно")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} - ошибка:")
        print(f"  {e.stderr}")
        return False


def main():
    print("=" * 60)
    print("Установка зависимостей для GigaAM-RNNT")
    print("=" * 60)
    
    # Основные зависимости
    commands = [
        ("pip install torch>=2.0.0", "Установка PyTorch"),
        ("pip install torchaudio>=2.0.0", "Установка TorchAudio"),
        ("pip install transformers>=4.30.0", "Установка Transformers"),
        ("pip install librosa>=0.10.0", "Установка Librosa"),
        ("pip install soundfile>=0.12.0", "Установка SoundFile"),
        ("pip install accelerate>=0.20.0", "Установка Accelerate"),
    ]
    
    success_count = 0
    for command, description in commands:
        if run_command(command, description):
            success_count += 1
    
    # Попытка установки torchaudio с ffmpeg поддержкой
    print(f"\nПопытка установки torchaudio с поддержкой ffmpeg...")
    ffmpeg_success = run_command("pip install torchaudio[ffmpeg]", 
                                "Установка TorchAudio с FFmpeg")
    
    if ffmpeg_success:
        success_count += 1
    
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТ УСТАНОВКИ:")
    print("=" * 60)
    print(f"Успешно установлено: {success_count}/{len(commands) + 1} пакетов")
    
    if success_count == len(commands) + 1:
        print("✓ Все зависимости установлены успешно!")
        print("\nТеперь вы можете использовать:")
        print("  python asr_example.py your_audio.mp3")
        print("  python simple_example.py")
    else:
        print("⚠ Некоторые зависимости не удалось установить.")
        print("\nПопробуйте установить их вручную:")
        print("  pip install -r requirements.txt")
        print("\nДля MP3 файлов может потребоваться:")
        print("  pip install torchaudio[ffmpeg]")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
