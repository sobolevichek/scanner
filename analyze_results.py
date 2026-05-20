#!/usr/bin/env python3
"""
Анализ записанных PPG данных для дипломной работы
"""
import sqlite3
import numpy as np
import csv
from datetime import datetime

class PPGAnalyzer:
    def __init__(self, db_path='ppg_database.db'):
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
    
    def get_sessions(self):
        """Получить список всех сессий"""
        self.cursor.execute('''
            SELECT id, session_date, duration_seconds, avg_heart_rate 
            FROM sessions 
            ORDER BY session_date DESC
        ''')
        return self.cursor.fetchall()
    
    def get_session_data(self, session_id):
        """Получить данные конкретной сессии"""
        self.cursor.execute('''
            SELECT timestamp, forehead_brightness, left_cheek_brightness, 
                   right_cheek_brightness, combined_signal
            FROM ppg_signals 
            WHERE session_id = ?
            ORDER BY frame_number
        ''', (session_id,))
        return self.cursor.fetchall()
    
    def calculate_signal_quality(self, session_id):
        """Оценка качества сигнала"""
        data = self.get_session_data(session_id)
        if not data:
            return 0
        
        signals = np.array([row[4] for row in data])  # combined_signal
        snr = np.var(signals) / (np.mean(np.diff(signals)**2) + 1e-10)
        return 20 * np.log10(snr)
    
    def export_to_csv(self, session_id, filename=None):
        """Экспорт данных сессии в CSV для анализа"""
        if filename is None:
            filename = f'ppg_session_{session_id}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        
        data = self.get_session_data(session_id)
        
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Timestamp', 'Forehead', 'Left_Cheek', 
                           'Right_Cheek', 'Combined_Signal'])
            writer.writerows(data)
        
        print(f"✅ Данные экспортированы в {filename}")
        return filename
    
    def print_summary(self):
        """Вывод сводки по всем сессиям"""
        sessions = self.get_sessions()
        
        print("\n" + "=" * 70)
        print("📊 СВОДКА PPG СЕССИЙ")
        print("=" * 70)
        
        for session in sessions:
            session_id, date, duration, hr = session
            quality = self.calculate_signal_quality(session_id)
            print(f"ID: {session_id} | Дата: {date} | "
                  f"Длительность: {duration:.1f}с | "
                  f"Пульс: {hr:.0f} уд/мин | "
                  f"Качество: {quality:.1f} дБ")
    
    def close(self):
        self.conn.close()

if __name__ == "__main__":
    analyzer = PPGAnalyzer()
    analyzer.print_summary()
    
    # Экспорт последней сессии
    sessions = analyzer.get_sessions()
    if sessions:
        last_session = sessions[0][0]
        analyzer.export_to_csv(last_session)
    
    analyzer.close()