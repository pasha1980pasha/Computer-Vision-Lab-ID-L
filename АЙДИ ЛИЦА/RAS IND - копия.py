import cv2  # Импорт библиотеки OpenCV для работы с компьютерным зрением
import numpy as np  # Импорт библиотеки NumPy для работы с массивами
import os  # Импорт модуля для работы с операционной системой (файлы, папки)
import urllib.request  # Импорт модуля для работы с HTTP-запросами (скачивание файлов)
from datetime import datetime  # Импорт модуля для работы с датой и временем

class FaceDetector:
    def __init__(self):
        # Инициализация класса детектора лиц
        
        # Параметры видео
        self.output_dir = "output_videos"  # Папка для сохранения видео
        self.frame_width = 640  # Ширина кадра видео
        self.frame_height = 480  # Высота кадра видео
        self.min_face_size = 100  # Минимальный размер лица для обнаружения (в пикселях)
        self.face_cascade = None  # Переменная для хранения каскада Хаара (пока не инициализирована)
        self.cap = None  # Переменная для захвата видео с камеры
        self.out = None  # Переменная для записи видео в файл
        self.recording = False  # Флаг состояния записи (вкл/выкл)
        self.face_detected = False  # Флаг обнаружения лица
        self.face_timeout = 0  # Таймер для продолжения записи после исчезновения лица
        self.last_face_position = None  # Последняя известная позиция лица
        self.actual_fps = 30  # Реальная частота кадров камеры (по умолчанию 30)
        
        # Создаем папку для сохранения видео, если она не существует
        os.makedirs(self.output_dir, exist_ok=True)
        
    def load_face_cascade(self):
        """Загружает каскад Хаара для обнаружения лиц с несколькими путями поиска"""
        # Список возможных путей к файлу каскада Хаара
        cascade_paths = [
            # Стандартный путь в установке OpenCV
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml',
            # Файл в текущей директории
            'haarcascade_frontalface_default.xml',
            # Файл в директории скрипта
            os.path.join(os.path.dirname(__file__), 'haarcascade_frontalface_default.xml')
        ]
        
        # Поиск файла каскада по всем возможным путям
        for path in cascade_paths:
            if os.path.exists(path):  # Если файл существует
                cascade = cv2.CascadeClassifier(path)  # Пытаемся загрузить каскад
                if not cascade.empty():  # Если загрузка успешна
                    print(f"Каскад загружен из: {path}")
                    return cascade  # Возвращаем загруженный каскад
        
        # Если файл не найден, пытаемся скачать его из интернета
        print("Скачивание каскадного файла...")
        try:
            # URL файла каскада в репозитории OpenCV
            url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
            urllib.request.urlretrieve(url, "haarcascade_frontalface_default.xml")  # Скачивание файла
            cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")  # Загрузка скачанного файла
            if not cascade.empty():  # Проверка успешности загрузки
                return cascade
        except Exception as e:  # Обработка ошибок скачивания/загрузки
            print(f"Ошибка при скачивании каскада: {e}")
        
        return None  # Возвращаем None если не удалось загрузить каскад

    def initialize_camera(self):
        """Инициализирует видеозахват с камеры"""
        # Пробуем разные варианты инициализации камеры (для разных ОС)
        for api in [cv2.CAP_DSHOW, cv2.CAP_ANY]:  # DSHOW для Windows, ANY для других ОС
            self.cap = cv2.VideoCapture(0, api)  # 0 - индекс камеры по умолчанию
            if self.cap.isOpened():  # Если камера успешно открыта
                break
        
        if not self.cap.isOpened():  # Если камера не открылась
            print("Ошибка: Не удалось открыть камеру.")
            return False
        
        # Установка параметров камеры (ширина и высота кадра)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        
        # Получаем реальный FPS камеры
        self.actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self.actual_fps <= 0:  # Если FPS не определен
            self.actual_fps = 30  # Устанавливаем значение по умолчанию
        
        print(f"Используемый FPS: {self.actual_fps}")
        return True  # Возвращаем успешность инициализации

    def initialize_video_writer(self):
        """Инициализирует запись видео"""
        # Создаем имя файла с текущей датой и временем
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = os.path.join(self.output_dir, f"face_detection_{timestamp}.mp4")
        
        # Кодек для записи видео (MP4V для формата mp4)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        # Создаем объект для записи видео
        self.out = cv2.VideoWriter(
            output_filename,  # Имя файла
            fourcc,  # Кодек
            self.actual_fps,  # Частота кадров
            (self.frame_width, self.frame_height)  # Разрешение
        )
        return output_filename  # Возвращаем имя созданного файла

    def detect_faces(self, frame):
        """Обнаруживает лица на кадре"""
        # Преобразуем кадр в оттенки серого (для работы детектора)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Обнаружение лиц с помощью каскада Хаара
        faces = self.face_cascade.detectMultiScale(
            gray,  # Входное изображение
            scaleFactor=1.1,  # Параметр масштабирования (увеличение на 10% на каждом шаге)
            minNeighbors=10,  # Минимальное количество соседей для учета области как лица
            minSize=(self.min_face_size, self.min_face_size),  # Минимальный размер лица
            flags=cv2.CASCADE_SCALE_IMAGE  # Флаг алгоритма
        )
        return faces  # Возвращаем координаты обнаруженных лиц

    def draw_face_info(self, frame, faces):
        """Рисует информацию о лицах на кадре"""
        if len(faces) > 0:  # Если лица обнаружены
            self.face_detected = True  # Устанавливаем флаг обнаружения
            self.face_timeout = int(self.actual_fps * 2)  # Устанавливаем таймаут 2 секунды
            self.last_face_position = faces[0]  # Сохраняем позицию первого лица
            
            # Рисуем прямоугольники вокруг всех обнаруженных лиц
            for (x, y, w, h) in faces:
                # Рисуем прямоугольник (цвет: синий, толщина: 3)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 100, 0), 3)
                # Добавляем текст "FACE" над прямоугольником
                cv2.putText(frame, "FACE", (x, y-10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
                
                # Добавляем информацию о размере лица под прямоугольником
                face_size = max(w, h)
                cv2.putText(frame, f"Size: {face_size}px", (x, y+h+20),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        elif self.face_timeout > 0:  # Если таймаут еще не истек
            self.face_timeout -= 1  # Уменьшаем таймаут
            if self.last_face_position is not None:  # Если есть последняя позиция лица
                x, y, w, h = self.last_face_position
                # Рисуем бледный прямоугольник на последней позиции лица
                cv2.rectangle(frame, (x, y), (x+w, y+h), (200, 200, 0), 2)
        else:  # Если таймаут истек и лиц не обнаружено
            self.face_detected = False  # Сбрасываем флаг обнаружения

    def draw_status(self, frame):
        """Отображает статус программы"""
        # Определяем текущий статус записи
        status = "REC" if self.recording and self.face_detected else "PAUSE" if self.recording else "IDLE"
        # Выбираем цвет в зависимости от статуса (красный, желтый, серый)
        color = (0, 0, 255) if status == "REC" else (0, 255, 255) if status == "PAUSE" else (200, 200, 200)
        # Рисуем текст статуса в левом верхнем углу
        cv2.putText(frame, f"Status: {status}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Статус обнаружения лиц
        face_status = "YES" if self.face_detected else "NO"
        face_color = (0, 255, 0) if self.face_detected else (0, 0, 255)  # Зеленый/красный
        cv2.putText(frame, f"Faces: {face_status}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, face_color, 2)
        
        # Информация о FPS и разрешении
        cv2.putText(frame, f"FPS: {self.actual_fps:.1f}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Resolution: {self.frame_width}x{self.frame_height}", (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def run(self):
        """Основной цикл программы"""
        # Загружаем каскад для обнаружения лиц
        self.face_cascade = self.load_face_cascade()
        if self.face_cascade is None:  # Если не удалось загрузить
            print("Ошибка: Не удалось загрузить детектор лиц.")
            return

        # Инициализируем камеру
        if not self.initialize_camera():
            return

        # Выводим инструкции по управлению
        print("\nУправление:")
        print("'r' - начать/продолжить запись")
        print("'s' - остановить запись")
        print("'c' - создать новый видеофайл")
        print("'q' - выйти из программы\n")

        # Создаем окно для отображения видео
        cv2.namedWindow("Face Detection", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Face Detection", self.frame_width, self.frame_height)

        output_filename = None  # Имя файла для записи

        while True:  # Основной цикл обработки
            ret, frame = self.cap.read()  # Читаем кадр с камеры
            if not ret:  # Если кадр не прочитан
                print("Предупреждение: Пропущен кадр.")
                continue  # Пропускаем итерацию

            # Обнаружение лиц на кадре
            faces = self.detect_faces(frame)
            
            # Отрисовка информации о лицах
            self.draw_face_info(frame, faces)
            
            # Отрисовка статуса программы
            self.draw_status(frame)
            
            # Запись видео если включено и лицо обнаружено
            if self.recording and self.face_detected:
                self.out.write(frame)
            
            # Отображение кадра в окне
            cv2.imshow("Face Detection", frame)
            
            # Обработка нажатий клавиш
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('r'):  # Клавиша 'r' - начать/продолжить запись
                if not self.recording:  # Если запись не ведется
                    output_filename = self.initialize_video_writer()  # Создаем новый файл
                    print(f"Начата запись в файл: {output_filename}")
                self.recording = True  # Включаем запись
            elif key == ord('s'):  # Клавиша 's' - остановить запись
                if self.recording:
                    print("Запись остановлена")
                self.recording = False  # Выключаем запись
            elif key == ord('c'):  # Клавиша 'c' - создать новый файл
                if self.recording:
                    self.out.release()  # Закрываем текущий файл
                    output_filename = self.initialize_video_writer()  # Создаем новый
                    print(f"Создан новый файл для записи: {output_filename}")
            elif key == ord('q'):  # Клавиша 'q' - выход
                print("Завершение работы...")
                break  # Выход из цикла

        # Освобождение ресурсов после завершения
        self.cap.release()  # Закрываем камеру
        if self.out is not None:
            self.out.release()  # Закрываем файл записи
        cv2.destroyAllWindows()  # Закрываем все окна OpenCV
        
        if output_filename:  # Выводим информацию о сохраненном файле
            print(f"Видео сохранено как: {output_filename}")

if __name__ == "__main__":
    # Создаем экземпляр детектора и запускаем его
    detector = FaceDetector()
    detector.run()
