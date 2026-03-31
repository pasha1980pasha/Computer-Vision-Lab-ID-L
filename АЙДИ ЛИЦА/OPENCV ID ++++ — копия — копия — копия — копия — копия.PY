import cv2
import os
import numpy as np
import pickle
from datetime import datetime
import urllib.request
from collections import defaultdict
import winsound  # Альтернатива для Windows
import time     # Для задержки между воспроизведениями

FACE_DB_FILE = "face_database.dat"
FACE_ROI_SIZE = (200, 200)
SIMILARITY_THRESHOLD = 0.6
CAMERA_RESOLUTION = (1280, 720)
MIN_FACE_SIZE = (150, 150)
SCALE_FACTOR = 1.1
MIN_NEIGHBORS = 5
SOUND_FILE_PATH = r"C:\Users\павло\Desktop\Star_Wars_-_imperskijj_marsh_62710962.mp3"

# Унифицированные имена (все варианты → "PAWEL")
ID_TO_NAME = {
    "face_20250606_125340": "PAWEL",
    "face_20250606_125345": "PAWEL",
    "face_20250606_155419": "PAWEL",
    "face_20250606_125339": "PAWEL",
    "face_20250606_125407": "PAWEL",
    "face_20250606_125355": "PAWEL",
    "face_20250606_125417": "PAWEL",
    "face_20250606_125402": "PAWEL",
    "face_20250606_125408": "PAWEL"
}

def download_cascade_files():
    cascade_files = {
        'haarcascade_frontalface_default.xml': 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml',
        'haarcascade_eye.xml': 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_eye.xml'
    }
    
    for filename, url in cascade_files.items():
        if not os.path.exists(filename):
            print(f"Загрузка {filename}...")
            urllib.request.urlretrieve(url, filename)

download_cascade_files()

face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier('haarcascade_eye.xml')

if face_cascade.empty() or eye_cascade.empty():
    raise SystemExit("Ошибка загрузки каскадных классификаторов")

class FaceDatabase:
    def __init__(self):
        self.db = self._load_db()
        self.session_counts = defaultdict(int)
        self.last_played_time = 0  # Время последнего воспроизведения
        
    def _load_db(self):
        if os.path.exists(FACE_DB_FILE):
            with open(FACE_DB_FILE, 'rb') as f:
                db = pickle.load(f)
                for face_id in db:
                    if 'count' not in db[face_id]:
                        db[face_id]['count'] = 1
                return db
        return {}
    
    def save_db(self):
        with open(FACE_DB_FILE, 'wb') as f:
            pickle.dump(self.db, f)
    
    def add_face(self, face_id, face_data):
        self.db[face_id] = {
            'face_data': face_data,
            'timestamp': datetime.now(),
            'count': 1
        }
        self.save_db()
    
    def find_match(self, face_img):
        processed_img = self._process_face(face_img)
        best_match = None
        min_diff = float('inf')
        
        for face_id, data in self.db.items():
            diff = self._compare_faces(processed_img, data['face_data'])
            if diff < min_diff:
                min_diff = diff
                best_match = (face_id, diff)
        
        if best_match and best_match[1] < SIMILARITY_THRESHOLD:
            self.db[best_match[0]]['count'] = self.db[best_match[0]].get('count', 0) + 1
            self.session_counts[best_match[0]] += 1
            self.db[best_match[0]]['timestamp'] = datetime.now()
            self.save_db()
            
            # Проверяем, что это PAWEL и звук не воспроизводился недавно
            display_name = ID_TO_NAME.get(best_match[0], best_match[0])
            if display_name == "PAWEL":
                current_time = time.time()
                if current_time - self.last_played_time > 30:  # 30 секунд задержки
                    try:
                        # Способ 1: winsound (только WAV на Windows)
                        # winsound.PlaySound(SOUND_FILE_PATH, winsound.SND_FILENAME | winsound.SND_ASYNC)
                        
                        # Способ 2: os.system (универсально, но требует плеера)
                        os.system(f'start "" "{SOUND_FILE_PATH}"')  # Windows
                        # os.system(f'xdg-open "{SOUND_FILE_PATH}"')  # Linux
                        
                        self.last_played_time = current_time
                    except Exception as e:
                        print(f"Ошибка воспроизведения звука: {e}")
            
            return best_match[0]
        return None
    
    def _process_face(self, face_img):
        face_img = cv2.resize(face_img, FACE_ROI_SIZE)
        face_img = cv2.equalizeHist(face_img)
        face_img = cv2.GaussianBlur(face_img, (3, 3), 0)
        return face_img
    
    def _compare_faces(self, face1, face2):
        hist1 = cv2.calcHist([face1], [0], None, [256], [0, 256])
        hist2 = cv2.calcHist([face2], [0], None, [256], [0, 256])
        return cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    
    def get_most_frequent_ids(self, top_n=3):
        sorted_ids = sorted(self.session_counts.items(), key=lambda x: x[1], reverse=True)
        return sorted_ids[:top_n]

class FaceRecognizer:
    def __init__(self):
        self.face_db = FaceDatabase()
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise SystemExit("Не удалось подключиться к камере")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_RESOLUTION[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_RESOLUTION[1])
        self.cap.set(cv2.CAP_PROP_BRIGHTNESS, 0.6)
        self.cap.set(cv2.CAP_PROP_CONTRAST, 0.6)
    
    def _detect_faces(self, gray):
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=SCALE_FACTOR,
            minNeighbors=MIN_NEIGHBORS,
            minSize=MIN_FACE_SIZE,
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        if len(faces) == 0:
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=3,
                minSize=(100, 100),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
        return faces
    
    def _get_display_name(self, face_id):
        return ID_TO_NAME.get(face_id, face_id)
    
    def process_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        faces = self._detect_faces(gray)
        
        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            
            brightness = np.mean(face_roi)
            if brightness < 30 or brightness > 220:
                continue
                
            face_id = self.face_db.find_match(face_roi)
            if face_id is None and len(self.face_db.db) < 5:
                face_id = f"face_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                self.face_db.add_face(face_id, self.face_db._process_face(face_roi))
            
            if face_id:
                display_name = self._get_display_name(face_id)
                count = self.face_db.db[face_id]['count']
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f"ID: {face_id}", (x, y-40), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                cv2.putText(frame, f"{display_name} ({count})", (x, y-10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                cv2.putText(frame, "Неизвестное лицо", (x, y-10),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        top_ids = self.face_db.get_most_frequent_ids(3)
        for i, (face_id, count) in enumerate(top_ids):
            display_name = self._get_display_name(face_id)

            cv2.putText(frame, f"Top {i+1}: {display_name} ({count})", (10, 30 + i*30),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame
    
    def release(self):
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    print("\033[94mЗапуск системы распознавания лиц...\033[0m")
    print("\033[94mУбедитесь, что:\033[0m")
    print("\033[94m1. Камера правильно подключена\033[0m")
    print("\033[94m2. Освещение достаточное (не слишком темно/ярко)\033[0m")
    print("\033[94m3. Лицо занимает значительную часть кадра\033[0m")
    
    recognizer = FaceRecognizer()
    
    try:
        while True:
            frame = recognizer.process_frame()
            if frame is None:
                print("\033[94mОшибка получения кадра с камеры\033[0m")
                break
            
            cv2.imshow('Face Recognition - PAWEL', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        print("\n\033[94mСтатистика распознавания:\033[0m")
        top_ids = recognizer.face_db.get_most_frequent_ids()
        for i, (face_id, count) in enumerate(top_ids):
            display_name = recognizer._get_display_name(face_id)
            print(f"\033[94m{i+1}. ID: {face_id} - {display_name} ({count} раз)\033[0m")
        
        recognizer.release()
    print("\033[94mСистема завершила работу\033[0m")
