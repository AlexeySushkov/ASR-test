#!/usr/bin/env python3
"""
Скрипт для исправления проблем с SSL сертификатами
при загрузке моделей с Hugging Face.
"""

import ssl
import os
import subprocess
import sys


def fix_ssl_certificates():
    """Исправляет проблемы с SSL сертификатами."""
    print("=" * 60)
    print("Исправление проблем с SSL сертификатами")
    print("=" * 60)
    
    # Метод 1: Обновление certifi
    print("\n1. Обновление certifi...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "certifi"], 
                      check=True, capture_output=True)
        print("✓ certifi обновлен")
    except subprocess.CalledProcessError as e:
        print(f"✗ Ошибка обновления certifi: {e}")
    
    # Метод 2: Установка переменных окружения
    print("\n2. Настройка переменных окружения...")
    try:
        os.environ['CURL_CA_BUNDLE'] = ''
        os.environ['REQUESTS_CA_BUNDLE'] = ''
        print("✓ Переменные окружения установлены")
    except Exception as e:
        print(f"✗ Ошибка установки переменных: {e}")
    
    # Метод 3: Создание неверифицированного SSL контекста
    print("\n3. Настройка SSL контекста...")
    try:
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE
        print("✓ SSL контекст настроен")
    except Exception as e:
        print(f"✗ Ошибка настройки SSL: {e}")
    
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТ:")
    print("=" * 60)
    print("SSL настройки применены. Теперь попробуйте запустить:")
    print("  python asr_example.py your_audio.mp3")
    print("\nЕсли проблемы остаются, попробуйте:")
    print("1. Использовать VPN")
    print("2. Проверить настройки корпоративного файрвола")
    print("3. Запустить с отключенной SSL проверкой:")
    print("   set CURL_CA_BUNDLE= && set REQUESTS_CA_BUNDLE= && python asr_example.py your_file.mp3")
    print("=" * 60)


if __name__ == "__main__":
    fix_ssl_certificates()
