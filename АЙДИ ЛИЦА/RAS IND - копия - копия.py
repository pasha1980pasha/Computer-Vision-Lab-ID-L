import cv2
import numpy as np
import os
import urllib.request
from datetime import datetime

class FaceDetector:
    def __init__(self):
        # Инициализация параметров
        self.output_dir = "output_videos"
        self.frame_width = 640
        self.frame_height = 480
        self.min_face_size = 100
        self.face_cascade = None
        self.eye_cascade = None  # Добавлен детектор глаз
        self.cap = None
        self.out = None
        self.recording = False
        self.face_detected = False
        self.face_timeout = 0
        self.last_face_position = None
        self.actual_fps = 30
        os.makedirs(self.output_dir, exist_ok=True)

    def load_cascade(self, cascade_name, default_filename):
        """Универсальная функция загрузки каскадов"""
        paths = [
            cv2.data.haarcascades + default_filename,
            default_filename,
            os.path.join(os.path.dirname(__file__), default_filename)
        ]
        
        for path in paths:
            if os.path.exists(path):
                cascade = cv2.CascadeClassifier(path)
                if not cascade.empty():
                    print(f"Каскад {cascade_name} загружен из: {path}")
                    return cascade
        
        print(f"Скачивание каскада {cascade_name}...")
        try:
            url = f"https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/{default_filename}"
            urllib.request.urlretrieve(url, default_filename)
            cascade = cv2.CascadeClassifier(default_filename)
            if not cascade.empty():
                return cascade
        except Exception as e:
            print(f"Ошибка при скачивании каскада {cascade_name}: {e}")
        return None

    def initialize_camera(self):
        """Инициализация камеры"""
        for api in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
            self.cap = cv2.VideoCapture(0, api)
            if self.cap.isOpened():
                break
        
        if not self.cap.isOpened():
            print("Ошибка: Не удалось открыть камеру.")
            return False
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        self.actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self.actual_fps <= 0:
            self.actual_fps = 30
        print(f"Используемый FPS: {self.actual_fps}")
        return True

    def initialize_video_writer(self):
        """Инициализация записи видео"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = os.path.join(self.output_dir, f"face_eye_detection_{timestamp}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.out = cv2.VideoWriter(
            output_filename,
            fourcc,
            self.actual_fps,
            (self.frame_width, self.frame_height)
        )
        return output_filename

    def detect_faces(self, frame):
        """Обнаружение лиц с улучшенными параметрами"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # Улучшение контраста для лучшей детекции
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=12,  # Увеличение для уменьшения ложных срабатываний
            minSize=(self.min_face_size, self.min_face_size),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        return faces

    def detect_eyes(self, face_roi_gray):
        """Обнаружение глаз с улучшенными параметрами"""
        eyes = self.eye_cascade.detectMultiScale(
            face_roi_gray,
            scaleFactor=1.1,
            minNeighbors=8,
            minSize=(30, 30),
            maxSize=(80, 80)  # Ограничение максимального размера глаз
        )
        return eyes

    def draw_face_info(self, frame, faces):
        """Отрисовка информации о лицах и глазах"""
        if len(faces) > 0:
            self.face_detected = True
            self.face_timeout = int(self.actual_fps * 2)
            self.last_face_position = faces[0]
            
            for (x, y, w, h) in faces:
                # Рисуем прямоугольник вокруг лица
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 100, 0), 3)
                cv2.putText(frame, "FACE", (x, y-10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
                
                # Область интереса для глаз (верхняя половина лица)
                face_roi_gray = cv2.cvtColor(frame[y:y+h//2, x:x+w], cv2.COLOR_BGR2GRAY)
                eyes = self.detect_eyes(face_roi_gray)
                
                # Рисуем глаза и добавляем информацию
                for (ex, ey, ew, eh) in eyes:
                    eye_center = (x + ex + ew//2, y + ey + eh//2)
                    radius = int(round((ew + eh)*0.25))
                    cv2.circle(frame, eye_center, radius, (0, 255, 0), 2)
                    cv2.putText(frame, "EYE", (x + ex, y + ey - 5), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        elif self.face_timeout > 0:
            self.face_timeout -= 1
            if self.last_face_position is not None:
                x, y, w, h = self.last_face_position
                cv2.rectangle(frame, (x, y), (x+w, y+h), (200, 200, 0), 2)
        else:
            self.face_detected = False

    def draw_status(self, frame):
        """Отрисовка статуса программы"""
        status = "REC" if self.recording and self.face_detected else "PAUSE" if self.recording else "IDLE"
        color = (0, 0, 255) if status == "REC" else (0, 255, 255) if status == "PAUSE" else (200, 200, 200)
        cv2.putText(frame, f"Status: {status}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        face_status = "YES" if self.face_detected else "NO"
        face_color = (0, 255, 0) if self.face_detected else (0, 0, 255)
        cv2.putText(frame, f"Faces: {face_status}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, face_color, 2)
        
        cv2.putText(frame, f"FPS: {self.actual_fps:.1f}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Resolution: {self.frame_width}x{self.frame_height}", (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def run(self):
        """Основной цикл программы"""
        # Загрузка каскадов
        self.face_cascade = self.load_cascade("лиц", "haarcascade_frontalface_default.xml")
        self.eye_cascade = self.load_cascade("глаз", "haarcascade_eye.xml")
        
        if not self.face_cascade or not self.eye_cascade:
            print("Ошибка: Не удалось загрузить необходимые детекторы.")
            return

        if not self.initialize_camera():
            return

        print("\nУправление:")
        print("'r' - начать/продолжить запись")
        print("'s' - остановить запись")
        print("'c' - создать новый видеофайл")
        print("'q' - выйти из программы\n")

        cv2.namedWindow("Face and Eye Detection", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Face and Eye Detection", self.frame_width, self.frame_height)

        output_filename = None

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Предупреждение: Пропущен кадр.")
                continue

            # Улучшение изображения перед обработкой
            frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=20)  # Увеличение контраста
            
            faces = self.detect_faces(frame)
            self.draw_face_info(frame, faces)
            self.draw_status(frame)
            
            if self.recording and self.face_detected:
                self.out.write(frame)
            
            cv2.imshow("Face and Eye Detection", frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('r'):
                if not self.recording:
                    output_filename = self.initialize_video_writer()
                    print(f"Начата запись в файл: {output_filename}")
                self.recording = True
            elif key == ord('s'):
                if self.recording:
                    print("Запись остановлена")
                self.recording = False
            elif key == ord('c'):
                if self.recording:
                    self.out.release()
                    output_filename = self.initialize_video_writer()
                    print(f"Создан новый файл для записи: {output_filename}")
            elif key == ord('q'):
                print("Завершение работы...")
                break

        self.cap.release()
        if self.out is not None:
            self.out.release()
        cv2.destroyAllWindows()
        
        if output_filename:
            print(f"Видео сохранено как: {output_filename}")

if __name__ == "__main__":
    detector = FaceDetector()
    detector.run()
