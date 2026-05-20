#!/usr/bin/env python3
"""
Система фотоплетизмографии (PPG) с веб-камеры
Дипломный проект: Извлечение PPG-сигнала из видеопотока лица
Робастный алгоритм с CHROM-методом и двойной валидацией ЧСС
"""

import cv2
import numpy as np
import sqlite3
from datetime import datetime
import time
import os
import sys
import csv
from collections import deque
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
from PIL import Image, ImageTk
from scipy import signal as scipy_signal
from scipy.interpolate import interp1d
from scipy.signal import find_peaks

IS_MAC = sys.platform == 'darwin'
IS_LINUX = sys.platform.startswith('linux')

class PPGScanner:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml'
        )
        
        # ROI - центральные области лица
        self.roi_params = {
            'forehead': {
                'y_start': 0.08, 'y_end': 0.28, 
                'x_start': 0.35, 'x_end': 0.65
            },
            'left_cheek': {
                'y_start': 0.40, 'y_end': 0.58, 
                'x_start': 0.20, 'x_end': 0.40
            },
            'right_cheek': {
                'y_start': 0.40, 'y_end': 0.58, 
                'x_start': 0.60, 'x_end': 0.80
            }
        }
        
        # Увеличенный буфер - 15 секунд
        self.buffer_size = 450
        self.forehead_signal = deque(maxlen=self.buffer_size)
        self.left_cheek_signal = deque(maxlen=self.buffer_size)
        self.right_cheek_signal = deque(maxlen=self.buffer_size)
        self.timestamps = deque(maxlen=self.buffer_size)
        
        # История измерений для сглаживания
        self.forehead_hr_history = deque(maxlen=10)
        self.left_cheek_hr_history = deque(maxlen=10)
        self.right_cheek_hr_history = deque(maxlen=10)
        
        # Статистика
        self.frame_count = 0
        self.face_detected_count = 0
        self.current_heart_rate = 0
        self.forehead_hr = 0
        self.left_cheek_hr = 0
        self.right_cheek_hr = 0
        
        # Флаги
        self.is_recording = False
        self.start_time = None
        self.session_id = None
        self.prev_time = time.time()
        self.fps = 0
        
        self.init_database()
    
    def init_database(self):
        self.conn = sqlite3.connect('ppg_database.db', check_same_thread=False)
        self.cursor = self.conn.cursor()
        
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                duration_seconds REAL,
                total_frames INTEGER,
                faces_detected INTEGER,
                avg_heart_rate REAL,
                forehead_hr REAL,
                left_cheek_hr REAL,
                right_cheek_hr REAL,
                hr_quality TEXT,
                notes TEXT
            )
        ''')
        
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS ppg_signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                timestamp REAL,
                frame_number INTEGER,
                forehead_brightness REAL,
                left_cheek_brightness REAL,
                right_cheek_brightness REAL,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            )
        ''')
        
        self.conn.commit()
    
    def detect_face_roi(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100)
        )
        
        if len(faces) == 0:
            return None, None
        
        face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = face
        
        rois = {}
        for roi_name, params in self.roi_params.items():
            roi_x = x + int(w * params['x_start'])
            roi_y = y + int(h * params['y_start'])
            roi_w = int(w * (params['x_end'] - params['x_start']))
            roi_h = int(h * (params['y_end'] - params['y_start']))
            
            roi_x = max(0, roi_x)
            roi_y = max(0, roi_y)
            roi_w = min(roi_w, frame.shape[1] - roi_x)
            roi_h = min(roi_h, frame.shape[0] - roi_y)
            
            if roi_w > 15 and roi_h > 15:
                roi_frame = frame[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]
                rois[roi_name] = {
                    'frame': roi_frame,
                    'coords': (roi_x, roi_y, roi_w, roi_h)
                }
        
        return rois, (x, y, w, h)
    
    def calculate_brightness(self, roi_frame):
        """CHROM-метод для устойчивости к движению"""
        if roi_frame is None or roi_frame.size == 0:
            return 0
        
        R = np.mean(roi_frame[:, :, 2].astype(np.float32))
        G = np.mean(roi_frame[:, :, 1].astype(np.float32))
        B = np.mean(roi_frame[:, :, 0].astype(np.float32))
        
        # CHROM сигнал
        chrom_signal = 3*R - 2*G - (1.5*R + G - 1.5*B)
        
        return chrom_signal
    
    def filter_signal(self, signal, fps=30):
        """Многоступенчатая фильтрация PPG сигнала"""
        if len(signal) < fps * 3:
            return signal
        
        signal = np.array(signal, dtype=np.float64)
        
        # 1. Детрендинг
        signal = scipy_signal.detrend(signal)
        
        # 2. Полосовая фильтрация [0.75 - 4 Гц]
        nyquist = fps / 2
        low = 0.75 / nyquist
        high = 4.0 / nyquist
        
        if 0 < low < high < 1:
            try:
                b, a = scipy_signal.butter(4, [low, high], btype='band')
                signal = scipy_signal.filtfilt(b, a, signal)
            except:
                pass
        
        # 3. Скользящее среднее
        window = 5
        if len(signal) > window:
            kernel = np.ones(window) / window
            signal = np.convolve(signal, kernel, mode='same')
        
        return signal
    
    def calculate_hr_from_peaks(self, signal, timestamps, fps=30):
        """Расчет ЧСС через подсчет пиков (time domain)"""
        if len(signal) < fps * 5:
            return 0
        
        filtered_signal = self.filter_signal(signal, fps)
        
        if len(filtered_signal) < fps * 3:
            return 0
        
        filtered_signal = filtered_signal - np.mean(filtered_signal)
        if np.std(filtered_signal) > 0:
            filtered_signal = filtered_signal / np.std(filtered_signal)
        
        distance = int(fps * 0.4)
        height = 0.3
        
        peaks, properties = find_peaks(filtered_signal, 
                                        distance=distance, 
                                        height=height)
        
        if len(peaks) < 2:
            return 0
        
        if timestamps is not None and len(timestamps) == len(filtered_signal):
            peak_times = np.array(timestamps)[peaks]
            intervals = np.diff(peak_times)
        else:
            intervals = np.diff(peaks) / fps
        
        median_interval = np.median(intervals)
        good_intervals = intervals[
            (intervals > median_interval * 0.7) & 
            (intervals < median_interval * 1.3)
        ]
        
        if len(good_intervals) < 2:
            return 0
        
        mean_interval = np.mean(good_intervals)
        if mean_interval > 0:
            hr = 60.0 / mean_interval
        else:
            return 0
        
        if 40 <= hr <= 200:
            return hr
        
        return 0
    
    def calculate_hr_fft(self, signal, timestamps=None, fps=30):
        """Расчет ЧСС через FFT с валидацией"""
        if len(signal) < fps * 5:
            return 0
        
        signal_filtered = self.filter_signal(signal, fps)
        
        if len(signal_filtered) < fps * 3:
            return 0
        
        signal_filtered = signal_filtered - np.mean(signal_filtered)
        if np.std(signal_filtered) > 0:
            signal_filtered = signal_filtered / np.std(signal_filtered)
        
        window = np.hanning(len(signal_filtered))
        signal_windowed = signal_filtered * window
        
        n_fft = max(4096, 2**int(np.ceil(np.log2(len(signal_windowed)))))
        fft = np.fft.fft(signal_windowed, n=n_fft)
        freqs = np.fft.fftfreq(n_fft, 1.0/fps)
        
        pos_mask = freqs > 0
        pos_freqs = freqs[pos_mask]
        pos_fft = np.abs(fft[pos_mask])
        
        hr_mask = (pos_freqs >= 0.7) & (pos_freqs <= 3.3)
        hr_freqs = pos_freqs[hr_mask]
        hr_fft = pos_fft[hr_mask]
        
        if len(hr_freqs) == 0:
            return 0
        
        peak_idx = np.argmax(hr_fft)
        peak_height = hr_fft[peak_idx]
        
        mean_fft = np.mean(hr_fft)
        if peak_height < mean_fft * 2:
            return 0
        
        if peak_idx > 0 and peak_idx < len(hr_freqs) - 1:
            alpha = hr_fft[peak_idx - 1]
            beta = hr_fft[peak_idx]
            gamma = hr_fft[peak_idx + 1]
            
            denom = alpha - 2*beta + gamma
            if abs(denom) > 1e-10:
                p = 0.5 * (alpha - gamma) / denom
                dominant_freq = hr_freqs[peak_idx] + p * (hr_freqs[1] - hr_freqs[0])
            else:
                dominant_freq = hr_freqs[peak_idx]
        else:
            dominant_freq = hr_freqs[peak_idx]
        
        hr = dominant_freq * 60
        
        if 40 <= hr <= 200:
            return hr
        
        return 0
    
    def get_robust_hr(self, signal, timestamps=None, fps=30):
        """Робастная оценка ЧСС: усреднение двух методов"""
        hr_peaks = self.calculate_hr_from_peaks(signal, timestamps, fps)
        hr_fft = self.calculate_hr_fft(signal, timestamps, fps)
        
        if hr_peaks > 0 and hr_fft > 0:
            if abs(hr_peaks - hr_fft) < 10:
                return (hr_peaks + hr_fft) / 2
            else:
                return hr_peaks
        elif hr_peaks > 0:
            return hr_peaks
        elif hr_fft > 0:
            return hr_fft
        
        return 0
    
    def smooth_hr_value(self, new_hr, history):
        """Экспоненциальное сглаживание с защитой от выбросов"""
        history.append(new_hr)
        
        if len(history) < 3:
            return new_hr
        
        hrs = np.array(list(history))
        median_hr = np.median(hrs)
        good_hrs = hrs[np.abs(hrs - median_hr) < 15]
        
        if len(good_hrs) == 0:
            return median_hr
        
        if len(good_hrs) >= 2:
            alpha = 0.3
            smoothed = good_hrs[-1]
            for hr in reversed(good_hrs[:-1]):
                smoothed = alpha * hr + (1 - alpha) * smoothed
            return smoothed
        
        return np.mean(good_hrs)
    
    def start_session(self):
        self.cursor.execute('''
            INSERT INTO sessions (session_date, notes) VALUES (CURRENT_TIMESTAMP, ?)
        ''', ('PPG запись (робастный алгоритм)',))
        self.conn.commit()
        
        self.session_id = self.cursor.lastrowid
        self.is_recording = True
        self.start_time = time.time()
        
        self.forehead_signal.clear()
        self.left_cheek_signal.clear()
        self.right_cheek_signal.clear()
        self.timestamps.clear()
        self.forehead_hr_history.clear()
        self.left_cheek_hr_history.clear()
        self.right_cheek_hr_history.clear()
        
        return self.session_id
    
    def stop_session(self):
        if not self.is_recording:
            return 0
        
        duration = time.time() - self.start_time
        
        self.cursor.execute('''
            UPDATE sessions 
            SET duration_seconds = ?, total_frames = ?, faces_detected = ?,
                avg_heart_rate = ?, forehead_hr = ?, left_cheek_hr = ?, 
                right_cheek_hr = ?, hr_quality = ?
            WHERE id = ?
        ''', (duration, self.frame_count, self.face_detected_count,
              self.current_heart_rate, self.forehead_hr, self.left_cheek_hr, 
              self.right_cheek_hr, 'robust', self.session_id))
        
        self.conn.commit()
        self.is_recording = False
        return duration
    
    def save_signal_data(self, timestamp, frame_number, forehead, left_cheek, right_cheek):
        if self.session_id is not None:
            self.cursor.execute('''
                INSERT INTO ppg_signals 
                (session_id, timestamp, frame_number, forehead_brightness, 
                 left_cheek_brightness, right_cheek_brightness)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (self.session_id, timestamp, frame_number, forehead, left_cheek, right_cheek))


class PPGApplication:
    def __init__(self, root):
        self.root = root
        self.root.title("PPG Scanner - Робастный алгоритм")
        self.root.geometry("1200x800")
        
        self.scanner = PPGScanner()
        self.camera_running = False
        self.cap = None
        self.photo = None
        self.current_frame = None
        
        self.create_widgets()
        self.update_gui()
    
    def create_widgets(self):
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Левая панель - видео
        left_frame = ttk.LabelFrame(main_frame, text="Видео с камеры", padding="10")
        left_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5)
        
        self.video_label = ttk.Label(left_frame)
        self.video_label.grid(row=0, column=0)
        
        # Правая панель
        right_frame = ttk.Frame(main_frame, padding="10")
        right_frame.grid(row=0, column=1, sticky=(tk.N, tk.S), padx=5)
        
        # Статус
        status_frame = ttk.LabelFrame(right_frame, text="Статус", padding="10")
        status_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=5)
        
        self.status_label = ttk.Label(status_frame, text="⏸️ Ожидание запуска", 
                                      font=("Arial", 12, "bold"))
        self.status_label.grid(row=0, column=0, sticky=tk.W)
        
        self.face_label = ttk.Label(status_frame, text="👤 Лицо: не обнаружено", 
                                    font=("Arial", 10))
        self.face_label.grid(row=1, column=0, sticky=tk.W)
        
        self.time_label = ttk.Label(status_frame, text="⏱️ Время: 00:00", 
                                    font=("Arial", 10))
        self.time_label.grid(row=2, column=0, sticky=tk.W)
        
        self.frames_label = ttk.Label(status_frame, text="📊 Кадров: 0", 
                                      font=("Arial", 10))
        self.frames_label.grid(row=3, column=0, sticky=tk.W)
        
        # ЧСС
        hr_frame = ttk.LabelFrame(right_frame, text="Частота сердечных сокращений (уд/мин)", padding="10")
        hr_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Label(hr_frame, text="Общая ЧСС:", font=("Arial", 12, "bold")).grid(
            row=0, column=0, sticky=tk.W)
        self.combined_hr_label = ttk.Label(hr_frame, text="--", 
                                           font=("Arial", 36, "bold"), foreground="blue")
        self.combined_hr_label.grid(row=0, column=1, padx=20, rowspan=2)
        
        ttk.Separator(hr_frame, orient='horizontal').grid(
            row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Label(hr_frame, text="Лоб:", font=("Arial", 11)).grid(
            row=3, column=0, sticky=tk.W, pady=3)
        self.forehead_hr_label = ttk.Label(hr_frame, text="--", 
                                           font=("Arial", 16, "bold"), foreground="green")
        self.forehead_hr_label.grid(row=3, column=1, pady=3)
        
        ttk.Label(hr_frame, text="Левая щека:", font=("Arial", 11)).grid(
            row=4, column=0, sticky=tk.W, pady=3)
        self.left_cheek_hr_label = ttk.Label(hr_frame, text="--", 
                                             font=("Arial", 16, "bold"), foreground="red")
        self.left_cheek_hr_label.grid(row=4, column=1, pady=3)
        
        ttk.Label(hr_frame, text="Правая щека:", font=("Arial", 11)).grid(
            row=5, column=0, sticky=tk.W, pady=3)
        self.right_cheek_hr_label = ttk.Label(hr_frame, text="--", 
                                              font=("Arial", 16, "bold"), foreground="orange")
        self.right_cheek_hr_label.grid(row=5, column=1, pady=3)
        
        # Разброс и качество
        ttk.Label(hr_frame, text="Разброс:", font=("Arial", 9)).grid(
            row=6, column=0, sticky=tk.W, pady=2)
        self.hr_std_label = ttk.Label(hr_frame, text="--", font=("Arial", 9))
        self.hr_std_label.grid(row=6, column=1, pady=2)
        
        self.quality_label = ttk.Label(hr_frame, text="Качество: --", font=("Arial", 9))
        self.quality_label.grid(row=7, column=0, columnspan=2, sticky=tk.W, pady=2)
        
        # Сигналы
        signal_frame = ttk.LabelFrame(right_frame, text="Текущие сигналы (CHROM)", padding="10")
        signal_frame.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=5)
        
        self.forehead_signal_label = ttk.Label(signal_frame, text="Лоб: --", font=("Arial", 9))
        self.forehead_signal_label.grid(row=0, column=0, sticky=tk.W)
        
        self.left_cheek_signal_label = ttk.Label(signal_frame, text="Л.щека: --", font=("Arial", 9))
        self.left_cheek_signal_label.grid(row=1, column=0, sticky=tk.W)
        
        self.right_cheek_signal_label = ttk.Label(signal_frame, text="П.щека: --", font=("Arial", 9))
        self.right_cheek_signal_label.grid(row=2, column=0, sticky=tk.W)
        
        # Кнопки
        control_frame = ttk.LabelFrame(right_frame, text="Управление записью", padding="10")
        control_frame.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=5)
        
        button_frame = ttk.Frame(control_frame)
        button_frame.grid(row=0, column=0)
        
        self.start_button = ttk.Button(button_frame, text="▶️ Старт", 
                                       command=self.start_recording, width=10)
        self.start_button.grid(row=0, column=0, padx=2)
        
        self.stop_button = ttk.Button(button_frame, text="⏹️ Стоп", 
                                      command=self.stop_recording, width=10, state='disabled')
        self.stop_button.grid(row=0, column=1, padx=2)
        
        self.save_button = ttk.Button(button_frame, text="💾 БД", 
                                      command=self.save_to_db, width=8)
        self.save_button.grid(row=0, column=2, padx=2)
        
        self.export_button = ttk.Button(button_frame, text="📁 CSV", 
                                        command=self.export_csv, width=8)
        self.export_button.grid(row=0, column=3, padx=2)
        
        # БД
        db_frame = ttk.LabelFrame(right_frame, text="База данных", padding="10")
        db_frame.grid(row=4, column=0, sticky=(tk.W, tk.E), pady=5)
        
        self.db_label = ttk.Label(db_frame, text="Файл: ppg_database.db", font=("Arial", 9))
        self.db_label.grid(row=0, column=0, sticky=tk.W)
        
        self.records_label = ttk.Label(db_frame, text="Записей: 0", font=("Arial", 9))
        self.records_label.grid(row=1, column=0, sticky=tk.W)
        
        # Настройка сетки
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=3)
        main_frame.columnconfigure(1, weight=1)
    
    def start_recording(self):
        if not self.camera_running:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Ошибка", "Не удалось открыть камеру!")
                return
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.camera_running = True
        
        self.scanner.start_session()
        self.status_label.config(text="🔴 ИДЕТ ЗАПИСЬ", foreground="red")
        self.start_button.config(state='disabled')
        self.stop_button.config(state='normal')
        
        self.video_thread = threading.Thread(target=self.process_video, daemon=True)
        self.video_thread.start()
        
        self.update_db_info()
    
    def stop_recording(self):
        self.scanner.is_recording = False
        time.sleep(0.5)
        
        duration = self.scanner.stop_session()
        if duration > 0:
            messagebox.showinfo("Запись сохранена", 
                              f"✅ Длительность: {duration:.1f} сек\n"
                              f"📊 Кадров: {self.scanner.frame_count}\n\n"
                              f"❤️ Общая ЧСС: {self.scanner.current_heart_rate:.0f} уд/мин\n"
                              f"🟢 Лоб: {self.scanner.forehead_hr:.0f} уд/мин\n"
                              f"🔴 Л.щека: {self.scanner.left_cheek_hr:.0f} уд/мин\n"
                              f"🟠 П.щека: {self.scanner.right_cheek_hr:.0f} уд/мин")
        
        self.status_label.config(text="⏸️ Запись остановлена", foreground="black")
        self.start_button.config(state='normal')
        self.stop_button.config(state='disabled')
        
        self.combined_hr_label.config(text="--")
        self.forehead_hr_label.config(text="--")
        self.left_cheek_hr_label.config(text="--")
        self.right_cheek_hr_label.config(text="--")
        self.hr_std_label.config(text="--")
        self.quality_label.config(text="Качество: --")
        
        self.update_db_info()
    
    def process_video(self):
        """Обработка видео с CHROM и робастным расчетом ЧСС"""
        while self.scanner.is_recording and self.camera_running:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            current_time = time.time()
            self.scanner.frame_count += 1
            
            if self.scanner.frame_count % 30 == 0:
                self.scanner.fps = 30 / (current_time - self.scanner.prev_time)
                self.scanner.prev_time = current_time
            
            rois, face_coords = self.scanner.detect_face_roi(frame)
            
            if rois is not None and all(k in rois for k in ['forehead', 'left_cheek', 'right_cheek']):
                self.scanner.face_detected_count += 1
                
                # CHROM сигнал для каждой области
                fh = self.scanner.calculate_brightness(rois['forehead']['frame'])
                lc = self.scanner.calculate_brightness(rois['left_cheek']['frame'])
                rc = self.scanner.calculate_brightness(rois['right_cheek']['frame'])
                
                timestamp = current_time - self.scanner.start_time
                
                self.scanner.forehead_signal.append(fh)
                self.scanner.left_cheek_signal.append(lc)
                self.scanner.right_cheek_signal.append(rc)
                self.scanner.timestamps.append(timestamp)
                
                # Сохранение в БД каждые 30 кадров
                if self.scanner.frame_count % 30 == 0:
                    self.scanner.save_signal_data(timestamp, self.scanner.frame_count, fh, lc, rc)
                
                # Расчет ЧСС каждые 5 секунд (150 кадров)
                if self.scanner.frame_count % 150 == 0 and len(self.scanner.forehead_signal) >= 150:
                    timestamps_list = list(self.scanner.timestamps)
                    
                    # Расчет для каждой области
                    hr_forehead = self.scanner.get_robust_hr(
                        list(self.scanner.forehead_signal), timestamps_list)
                    hr_left = self.scanner.get_robust_hr(
                        list(self.scanner.left_cheek_signal), timestamps_list)
                    hr_right = self.scanner.get_robust_hr(
                        list(self.scanner.right_cheek_signal), timestamps_list)
                    
                    # Сглаживание
                    if hr_forehead > 0:
                        self.scanner.forehead_hr = self.scanner.smooth_hr_value(
                            hr_forehead, self.scanner.forehead_hr_history)
                    if hr_left > 0:
                        self.scanner.left_cheek_hr = self.scanner.smooth_hr_value(
                            hr_left, self.scanner.left_cheek_hr_history)
                    if hr_right > 0:
                        self.scanner.right_cheek_hr = self.scanner.smooth_hr_value(
                            hr_right, self.scanner.right_cheek_hr_history)
                    
                    # Согласованная ЧСС (медиана)
                    hrs = [h for h in [self.scanner.forehead_hr, 
                                      self.scanner.left_cheek_hr, 
                                      self.scanner.right_cheek_hr] if h > 0]
                    if len(hrs) >= 2:
                        self.scanner.current_heart_rate = np.median(hrs)
                    elif len(hrs) == 1:
                        self.scanner.current_heart_rate = hrs[0]
                
                self.draw_face_overlay(frame, rois, face_coords)
                self.face_label.config(text="👤 Лицо: обнаружено", foreground="green")
            else:
                self.face_label.config(text="👤 Лицо: не обнаружено", foreground="red")
            
            self.current_frame = frame.copy()
    
    def draw_face_overlay(self, frame, rois, face_coords):
        """Отрисовка лица и ROI на кадре"""
        if face_coords:
            x, y, w, h = face_coords
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        roi_colors = {
            'forehead': (0, 255, 0),
            'left_cheek': (255, 0, 0),
            'right_cheek': (0, 140, 255)
        }
        
        hr_values = {
            'forehead': self.scanner.forehead_hr,
            'left_cheek': self.scanner.left_cheek_hr,
            'right_cheek': self.scanner.right_cheek_hr
        }
        
        for roi_name, roi_info in rois.items():
            rx, ry, rw, rh = roi_info['coords']
            color = roi_colors.get(roi_name, (255, 255, 0))
            cv2.rectangle(frame, (rx, ry), (rx+rw, ry+rh), color, 2)
            
            hr = hr_values.get(roi_name, 0)
            label = roi_name.replace('_', ' ').title()
            if hr > 0:
                label += f" [{hr:.0f}]"
            
            cv2.putText(frame, label, (rx, ry-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Верхняя информационная панель
        if self.scanner.is_recording:
            elapsed = time.time() - self.scanner.start_time
            
            # Полупрозрачный фон
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (frame.shape[1], 50), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
            
            cv2.putText(frame, f"Time: {elapsed:.0f}s | Frames: {self.scanner.frame_count}", 
                       (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            if self.scanner.current_heart_rate > 0:
                cv2.putText(frame, f"HR: {self.scanner.current_heart_rate:.0f} BPM", 
                           (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    def update_gui(self):
        """Обновление графического интерфейса"""
        if self.current_frame is not None:
            frame_rgb = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame_rgb)
            image = image.resize((640, 480))
            self.photo = ImageTk.PhotoImage(image=image)
            self.video_label.config(image=self.photo)
        
        if self.scanner.is_recording and self.scanner.start_time:
            elapsed = time.time() - self.scanner.start_time
            self.time_label.config(text=f"⏱️ Время: {elapsed:.1f} сек")
        
        if self.scanner.is_recording:
            self.frames_label.config(text=f"📊 Кадров: {self.scanner.frame_count}")
        
        # Обновление ЧСС
        if self.scanner.current_heart_rate > 0:
            self.combined_hr_label.config(text=f"{self.scanner.current_heart_rate:.0f}")
        
        if self.scanner.forehead_hr > 0:
            self.forehead_hr_label.config(text=f"{self.scanner.forehead_hr:.0f}")
        
        if self.scanner.left_cheek_hr > 0:
            self.left_cheek_hr_label.config(text=f"{self.scanner.left_cheek_hr:.0f}")
        
        if self.scanner.right_cheek_hr > 0:
            self.right_cheek_hr_label.config(text=f"{self.scanner.right_cheek_hr:.0f}")
        
        # Разброс и качество
        hrs = [h for h in [self.scanner.forehead_hr, self.scanner.left_cheek_hr, 
                          self.scanner.right_cheek_hr] if h > 0]
        if len(hrs) > 1:
            std_val = np.std(hrs)
            self.hr_std_label.config(text=f"±{std_val:.1f} уд/мин")
            
            if std_val < 5:
                self.quality_label.config(text="Качество: ОТЛИЧНОЕ", foreground="green")
            elif std_val < 10:
                self.quality_label.config(text="Качество: ХОРОШЕЕ", foreground="blue")
            else:
                self.quality_label.config(text="Качество: НИЗКОЕ (сидите ровнее)", foreground="red")
        
        # Сигналы
        if len(self.scanner.forehead_signal) > 0:
            self.forehead_signal_label.config(text=f"Лоб: {self.scanner.forehead_signal[-1]:.1f}")
        if len(self.scanner.left_cheek_signal) > 0:
            self.left_cheek_signal_label.config(text=f"Л.щека: {self.scanner.left_cheek_signal[-1]:.1f}")
        if len(self.scanner.right_cheek_signal) > 0:
            self.right_cheek_signal_label.config(text=f"П.щека: {self.scanner.right_cheek_signal[-1]:.1f}")
        
        self.root.after(33, self.update_gui)
    
    def save_to_db(self):
        """Ручное сохранение в БД"""
        self.scanner.conn.commit()
        messagebox.showinfo("Сохранено", "Данные сохранены в базу данных!")
        self.update_db_info()
    
    def export_csv(self):
        """Экспорт данных в CSV"""
        if self.scanner.session_id is None:
            messagebox.showwarning("Нет данных", "Сначала выполните запись!")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if filename:
            self.scanner.cursor.execute('''
                SELECT timestamp, forehead_brightness, left_cheek_brightness, 
                       right_cheek_brightness
                FROM ppg_signals 
                WHERE session_id = ?
                ORDER BY frame_number
            ''', (self.scanner.session_id,))
            
            data = self.scanner.cursor.fetchall()
            
            if data:
                with open(filename, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['Timestamp', 'Forehead', 'Left_Cheek', 'Right_Cheek'])
                    writer.writerows(data)
                messagebox.showinfo("Успех", f"Экспортировано {len(data)} записей в:\n{filename}")
            else:
                messagebox.showwarning("Нет данных", "База данных пуста!")
    
    def update_db_info(self):
        """Обновление информации о БД"""
        try:
            self.scanner.cursor.execute('SELECT COUNT(*) FROM ppg_signals')
            count = self.scanner.cursor.fetchone()[0]
            self.records_label.config(text=f"Записей: {count}")
        except:
            self.records_label.config(text="Записей: 0")
    
    def on_closing(self):
        """Закрытие приложения"""
        self.scanner.is_recording = False
        if self.cap:
            self.cap.release()
        self.scanner.conn.close()
        self.root.destroy()


def main():
    """Точка входа"""
    # Проверка зависимостей
    try:
        import scipy
    except ImportError:
        print("Устанавливаю scipy...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "scipy"])
        print("scipy установлен!")
    
    try:
        from PIL import Image, ImageTk
    except ImportError:
        print("Устанавливаю Pillow...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "Pillow"])
        print("Pillow установлен!")
    
    root = tk.Tk()
    app = PPGApplication(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()