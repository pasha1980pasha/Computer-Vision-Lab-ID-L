import cv2
import numpy as np
import os
import urllib.request

# Параметры видео
output_video_filename = "face_detection_output.mp4"
frame_width = 640
frame_height = 480
fps = 30

def load_face_cascade():
    """Загружает каскад Хаара для обнаружения лиц"""
    # Проверяем несколько возможных путей к файлу каскада
    cascade_paths = [
        'haarcascade_frontalface_default.xml',  # Текущая директория
        os.path.join(os.path.dirname(__file__), 'haarcascade_frontalface_default.xml'),  # Рядом со скриптом
        os.path.join(cv2.__path__[0], 'data', 'haarcascade_frontalface_default.xml')  # В папке OpenCV
    ]
    
    # Проверяем каждый путь
    for path in cascade_paths:
        if os.path.exists(path):
            cascade = cv2.CascadeClassifier(path)
            if not cascade.empty():
                print(f"Каскад загружен из: {path}")
                return cascade
    
    # Если файл не найден, пробуем скачать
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

def main():
    # Инициализация детектора лиц
    face_cascade = load_face_cascade()
    if face_cascade is None:
        print("Ошибка: Не удалось загрузить детектор лиц.")
        return

    # Инициализация камеры
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Ошибка: Не удалось открыть камеру.")
            return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    # Инициализация видеозаписи
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_filename, fourcc, fps, (frame_width, frame_height))
    
    recording = False
    face_detected = False

    print("Управление:")
    print("'r' - начать запись")
    print("'s' - остановить запись")
    print("'q' - выйти из программы")
    print("Убедитесь, что окно 'Face Detection' активно (кликните по нему)")

    # Создаем окно заранее и даем ему фокус
    cv2.namedWindow("Face Detection", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Face Detection", frame_width, frame_height)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Предупреждение: Пропущен кадр.")
            continue
        
        # Обнаружение лиц
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        
        if len(faces) > 0:
            face_detected = True
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        else:
            face_detected = False
        
        # Отображение статуса записи
        status = "REC" if recording and face_detected else "IDLE"
        cv2.putText(frame, f"Status: {status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Показ кадра
        cv2.imshow("Face Detection", frame)
        
        # Обработка клавиш (увеличиваем время ожидания для лучшей реакции)
        key = cv2.waitKey(100) & 0xFF
        
        if key == ord('r'):
            recording = True
            print("Запись начата. Ожидание лиц...")
        elif key == ord('s'):
            recording = False
            print("Запись остановлена")
        elif key == ord('q'):
            print("Завершение работы...")
            break
        
        # Запись видео
        if recording and face_detected:
            out.write(frame)
    
    # Освобождение ресурсов
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Видео сохранено как {output_video_filename}")

if __name__ == "__main__":
    main()
