#!/bin/bash
echo "🔧 Установка PPG сканера"
echo "========================="

if [[ "$OSTYPE" == "darwin"* ]]; then
    echo "🍎 macOS"
elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
    echo "🐧 Linux"
    sudo apt-get update
    sudo apt-get install -y python3-opencv python3-venv python3-pip python3-tk
fi

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "✅ Установка завершена!"
echo "Запуск: source venv/bin/activate && python3 ppg_scanner.py"