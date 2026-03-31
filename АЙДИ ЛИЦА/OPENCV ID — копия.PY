import cv2
import os
import numpy as np
import pickle
from datetime import datetime
import urllib.request

# Конфигурационные параметры
FACE_DB_FILE = "face_database.dat"
FACE_ROI_SIZE = (150, 150)
SIMILARITY_THRESHOLD = 45
CAMERA_RESOLUTION = (800, 600)

# Функция для загрузки каскадов, если они отсутствуют
def download_cascade_files():
    cascade_files = {
        'haarcascade_frontalface_default.xml': 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml',
        'haarcascade_eye.xml': 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_eye.xml'
    }
    
    for filename, url in cascade_files.items():
        if not os.path.exists(filename):
            print(f"Загрузка {filename}...")
            urllib.request.urlretrieve(url, filename)

# Загружаем каскадные файлы
download_cascade_files()

# Инициализация детекторов
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier('haarcascade_eye.xml')

if face_cascade.empty() or eye_cascade.empty():
    raise SystemExit("Ошибка загрузки каскадных классификаторов")

# Работа с базой данных лиц
class FaceDatabase:
    def __init__(self):
        self.db = self._load_db()
        
    def _load_db(self):
        if os.path.exists(FACE_DB_FILE):
            with open(FACE_DB_FILE, 'rb') as f:
                return pickle.load(f)
        return {}
    
    def save_db(self):
        with open(FACE_DB_FILE, 'wb') as f:
            pickle.dump(self.db, f)
    
    def add_face(self, face_id, face_data):
        self.db[face_id] = face_data
        self.save_db()
    
    def find_match(self, face_img):
        processed_img = self._process_face(face_img)
        for face_id, data in self.db.items():
            diff = self._compare_faces(processed_img, data['face_data'])
            if diff < SIMILARITY_THRESHOLD:
                return face_id
        return None
    
    def _process_face(self, face_img):
        face_img = cv2.resize(face_img, FACE_ROI_SIZE)
        return cv2.equalizeHist(face_img)
    
    def _compare_faces(self, face1, face2):
        return np.mean(np.abs(face1 - face2))

# Основной класс распознавания
class FaceRecognizer:
    def __init__(self):
        self.face_db = FaceDatabase()
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise SystemExit("Не удалось подключиться к камере")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_RESOLUTION[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_RESOLUTION[1])
    
    def process_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        
        faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(80, 80))
        
        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            
            face_id = self.face_db.find_match(face_roi)
            if face_id is None:
                face_id = f"face_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                self.face_db.add_face(face_id, {
                    'face_data': self.face_db._process_face(face_roi),
                    'timestamp': datetime.now()
                })
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"ID: {face_id}", (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        return frame
    
    def release(self):
        self.cap.release()
        cv2.destroyAllWindows()

# Точка входа
if __name__ == "__main__":
    recognizer = FaceRecognizer()
    
    try:
        while True:
            frame = recognizer.process_frame()
            if frame is None:
                break
            
            cv2.imshow('Face Recognition', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        recognizer.release()
