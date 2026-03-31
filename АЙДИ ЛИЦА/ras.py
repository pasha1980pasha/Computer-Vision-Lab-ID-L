import cv2
import numpy as np
import os
import asyncio
import threading
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

# Параметры видео
output_video_filename = "face_detection_output.mp4"
frame_width = 640
frame_height = 480
fps = 30

# Глобальные переменные
is_recording_video = False
out = None
cap = None
face_detected = False
face_cascade = None
video_thread = None

def load_face_cascade():
    """Загружает каскад Хаара для обнаружения лиц"""
    try:
        # Полный путь к файлу каскада
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        if not os.path.exists(cascade_path):
            raise FileNotFoundError(f"Файл каскада не найден: {cascade_path}")
        
        cascade = cv2.CascadeClassifier(cascade_path)
        if cascade.empty():
            raise ValueError("Не удалось загрузить каскад Хаара")
        
        return cascade
    except Exception as e:
        print(f"Ошибка при загрузке каскада Хаара: {e}")
        return None

def record_video():
    global is_recording_video, out, cap, face_detected, face_cascade
    
    # Загрузка каскада Хаара
    face_cascade = load_face_cascade()
    if face_cascade is None:
        print("Не удалось загрузить детектор лиц. Завершение работы.")
        return
    
    while is_recording_video:
        ret, frame = cap.read()
        if not ret:
            print("Ошибка: Не удалось получить кадр.")
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        try:
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            if len(faces) > 0:
                face_detected = True
                print(f"Обнаружено {len(faces)} лиц!")
                
                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            if face_detected:
                out.write(frame)
            
            cv2.imshow("Face Detection", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        except Exception as e:
            print(f"Ошибка при обнаружении лиц: {e}")
            break
        
        if not is_recording_video:
            break

# ... (остальные функции start, record, stop остаются без изменений)

async def record(update: Update, context: ContextTypes.DEFAULT_TYPE):
    global is_recording_video, out, cap, face_detected, video_thread
    
    if is_recording_video:
        await update.message.reply_text("Запись уже идёт! Используйте /stop для остановки.")
        return
    
    # Проверка доступности каскада перед началом записи
    test_cascade = load_face_cascade()
    if test_cascade is None:
        await update.message.reply_text("Ошибка: Не удалось загрузить детектор лиц. Запись невозможна.")
        return
    
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_filename, fourcc, fps, (frame_width, frame_height))
    
    face_detected = False
    is_recording_video = True
    await update.message.reply_text("Запись видео начата! Ожидание лиц...")
    
    video_thread = threading.Thread(target=record_video)
    video_thread.start()

# ... (остальной код без изменений)
