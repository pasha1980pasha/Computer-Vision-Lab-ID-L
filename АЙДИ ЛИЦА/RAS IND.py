import cv2
import numpy as np
import os
import urllib.request
from datetime import datetime

class FaceDetector:
    def __init__(self):
        # Параметры видео
        self.output_dir = "output_videos"
        self.frame_width = 640
        self.frame_height = 480
        self.min_face_size = 100
        self.face_cascade = None
        self.cap = None
        self.out = None
        self.recording = False
        self.face_detected = False
        self.face_timeout = 0
        self.last_face_position = None
        self.actual_fps = 30
        
        # Создаем папку для сохранения видео
        os.makedirs(self.output_dir, exist_ok=True)
        
    def load_face_cascade(self):
        """Загружает каскад Хаара для обнаружения лиц с несколькими путями поиска"""
        cascade_paths = [
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml',
            'haarcascade_frontalface_default.xml',
            os.path.join(os.path.dirname(__file__), 'haarcascade_frontalface_default.xml')
        ]
        
        for path in cascade_paths:
            if os.path.exists(path):
                cascade = cv2.CascadeClassifier(path)
                if not cascade.empty():
                    print(f"Каскад загружен из: {path}")
                    return cascade
        
        print("Скачивание каскадного файла...")
        try:
            url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
            urllib.request.urlretrieve(url, "haarcascade_frontalface_default.xml")
            cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
            if not cascade.empty():
                return cascade
        except Exception as e:
            print(f"Ошибка при скачивании каскада: {e}")
        
        return None

    def initialize_camera(self):
        """Инициализирует видеозахват с камеры"""
        # Пробуем разные варианты инициализации камеры
        for api in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
            self.cap = cv2.VideoCapture(0, api)
            if self.cap.isOpened():
                break
        
        if not self.cap.isOpened():
            print("Ошибка: Не удалось открыть камеру.")
            return False
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        
        # Получаем реальный FPS камеры
        self.actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self.actual_fps <= 0:
            self.actual_fps = 30  # Значение по умолчанию
        
        print(f"Используемый FPS: {self.actual_fps}")
        return True

    def initialize_video_writer(self):
        """Инициализирует запись видео"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = os.path.join(self.output_dir, f"face_detection_{timestamp}.mp4")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.out = cv2.VideoWriter(
            output_filename, 
            fourcc, 
            self.actual_fps, 
            (self.frame_width, self.frame_height)
        )
        return output_filename

    def detect_faces(self, frame):
        """Обнаруживает лица на кадре"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=10,
            minSize=(self.min_face_size, self.min_face_size),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        return faces

    def draw_face_info(self, frame, faces):
        """Рисует информацию о лицах на кадре"""
        if len(faces) > 0:
            self.face_detected = True
            self.face_timeout = int(self.actual_fps * 2)  # 2 секунды таймаута
            self.last_face_position = faces[0]
            
            for (x, y, w, h) in faces:
                # Рисуем прямоугольник вокруг лица
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 100, 0), 3)
                # Добавляем текст
                cv2.putText(frame, "FACE", (x, y-10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
                
                # Добавляем дополнительную информацию (размер лица)
                face_size = max(w, h)
                cv2.putText(frame, f"Size: {face_size}px", (x, y+h+20),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        elif self.face_timeout > 0:
            self.face_timeout -= 1
            if self.last_face_position is not None:
                x, y, w, h = self.last_face_position
                cv2.rectangle(frame, (x, y), (x+w, y+h), (200, 200, 0), 2)
        else:
            self.face_detected = False

    def draw_status(self, frame):
        """Отображает статус программы"""
        # Статус записи
        status = "REC" if self.recording and self.face_detected else "PAUSE" if self.recording else "IDLE"
        color = (0, 0, 255) if status == "REC" else (0, 255, 255) if status == "PAUSE" else (200, 200, 200)
        cv2.putText(frame, f"Status: {status}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Статус обнаружения лиц
        face_status = "YES" if self.face_detected else "NO"
        face_color = (0, 255, 0) if self.face_detected else (0, 0, 255)
        cv2.putText(frame, f"Faces: {face_status}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, face_color, 2)
        
        # FPS и разрешение
        cv2.putText(frame, f"FPS: {self.actual_fps:.1f}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Resolution: {self.frame_width}x{self.frame_height}", (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def run(self):
        """Основной цикл программы"""
        self.face_cascade = self.load_face_cascade()
        if self.face_cascade is None:
            print("Ошибка: Не удалось загрузить детектор лиц.")
            return

        if not self.initialize_camera():
            return

        print("\nУправление:")
        print("'r' - начать/продолжить запись")
        print("'s' - остановить запись")
        print("'c' - создать новый видеофайл")
        print("'q' - выйти из программы\n")

        cv2.namedWindow("Face Detection", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Face Detection", self.frame_width, self.frame_height)

        output_filename = None

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Предупреждение: Пропущен кадр.")
                continue

            # Обнаружение лиц
            faces = self.detect_faces(frame)
            
            # Отрисовка информации о лицах
            self.draw_face_info(frame, faces)
            
            # Отрисовка статуса
            self.draw_status(frame)
            
            # Запись видео при необходимости
            if self.recording and self.face_detected:
                self.out.write(frame)
            
            # Отображение кадра
            cv2.imshow("Face Detection", frame)
            
            # Обработка клавиш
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

        # Освобождение ресурсов
        self.cap.release()
        if self.out is not None:
            self.out.release()
        cv2.destroyAllWindows()
        
        if output_filename:
            print(f"Видео сохранено как: {output_filename}")

if __name__ == "__main__":
    detector = FaceDetector()
    detector.run()
