"""Чтение видео и анализ движения. Здесь нет обучения или разметки игроков."""

#импорт cv2, numpy
import cv2
import numpy as np

def read_frames(path, stride=2, width=640, max_frames=None):
    """Последовательно читать видео, не загружая его целиком в память.

    Аргументы:
        path (str | Path): путь к видео.
        stride (int): выдавать каждый stride-й исходный кадр, начиная с 0.
        width (int): ширина результата; высоту менять пропорционально.
        max_frames (int | None): предел числа выданных кадров.

    Генерирует:
        dict: frame — исходный номер; time_s = frame / исходный FPS;
            image — уменьшенный BGR-кадр uint8 [H, W, 3].

    Используйте cv2.VideoCapture. Для недоступного видео и неположительных
    параметров вызывайте ValueError. Освобождайте видео в finally, в том
    числе если вызывающий код завершил генератор через close().
    """

    #сначала проверяем продлжительность шага и ширину изображения
    #если не подходит - выбрасываем ошибку
    if stride <= 0 or width <= 0:
        raise ValueError('stride и width должны быть положительными')

    #теперь проверка ограничения кол-ва кадров, если они указаны
    if max_frames is not None and max_frames <= 0:
        raise ValueError('max_frames должен быть положительным или None')


    #после всех проверок открываем видео
    capture = cv2.VideoCapture(str(path))

    #были проблемы без try, почему-то..
    try:
        #проверяем, удалось ли открыть
        if not capture.isOpened():
            raise ValueError('не получилось открыть видео((: ' + str(path))

        #получаем фпс
        fps = capture.get(cv2.CAP_PROP_FPS)

        #проверяем, что с фпс'ом все нормально
        #больше нуля
        if fps <= 0:
            raise ValueError('с фпс что-то не так')

        #нумерация кадров с нуля
        frame_number = 0

        #и счетчик кадров
        returned_frames = 0

        #читаем видео, пока не упремся в диапазон (или конец)
        while max_frames is None or returned_frames < max_frames:
            #читаем кадр
            ok, image = capture.read()

            #проверяем, получили ли мы кадр
            #мало ли, видео закончилось или следующий кадр получить нельзя
            if not ok:
                break

            #теперь выбираем каждый n-ый (вернее, страйдный) кадр
            if frame_number % stride == 0:

                #получаем высоту и ширину изображения 
                original_height, original_width = image.shape[:2]

                #вычисляем высоту с сохранением пропорций
                #все падало без проверки на высоту меньше пикселя
                #либо я ошибся где-то, либо так и задумано..
                new_height = max(1, round(original_height * width / original_width))

                #меняем размер кажра 
                resized_image = cv2.resize(image, (width, new_height))

                #считаем время
                time_s = frame_number / fps

                #увеличиваем счетчик
                returned_frames += 1

                #выдаем кадр вместе с номером и временем
                yield {'frame': frame_number, 'time_s': time_s, 'image': resized_image}

            #увеличиваем исходный номер
            frame_number += 1

    finally:

        #освобождаем видео
        capture.release()



def motion_mask(previous, current, threshold=25, min_area=25):
    """Выделить изменившиеся пиксели между двумя кадрами.

    Аргументы:
        previous, current (np.ndarray): BGR-кадры одинаковой формы.
        threshold (int): порог абсолютной разности яркости, от 0 до 255.
        min_area (int): минимальная площадь связной области в пикселях.

    Возвращает:
        np.ndarray: маска uint8 [H, W] со значениями 0 и 255.

    Переведите кадры в grayscale, примените absdiff и порог > threshold.
    Удалите области с площадью < min_area (связность 8). Кадры не меняйте.
    """
    #переводим предыдущий и текущий кадры в оттенки серого
    previous_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)

    #находим их абсолютную разность яркости 
    diff = cv2.absdiff(previous_gray, current_gray)

    #все, что изменилось - делаем белыми
    #остальное - черными
    _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)

    #получаем количество таких областей и номера для каждого пикселя
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    #перебираем области 
    #тут, прошу прощения, подсказала ИИ, тк не получалось
    #перебираем с первой, потому что нулевая область - это фон
    for i in range(1, count):

        #проверяем минимальную площаль
        #(в столбце 4 как раз площадь)
        if stats[i, 4] < min_area:

            #если область слишком маленькая - заменяем ее пиксели на черные 
            mask[labels == i] = 0

    return mask


def dense_flow(previous, current):
    """Рассчитать плотный оптический поток между двумя кадрами.

    Аргументы:
        previous, current (np.ndarray): BGR-кадры одинаковой формы.

    Возвращает:
        np.ndarray: float32 [H, W, 2], смещение dx, dy в пикселях за шаг.

    Используйте cv2.calcOpticalFlowFarneback по grayscale. Параметры можно
    выбрать самостоятельно; единица результата — не метры в секунду.
    """
    #опять переводим все в оттенкеи серого
    previous_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)

    #рассчитычваем оптический поток
    flow = cv2.calcOpticalFlowFarneback(

        #передаем текущий и предыдущий кадры
        prev=previous_gray,
        next=current_gray,
        flow=None,

        #каждый следующий уровень уменьшаем вдвое
        pyr_scale=0.5,

        #используем 4 уровня
        levels=4,

        #окно в 15 пикселей
        winsize=15,

        #делаем 3 итерации на каджом уровне
        iterations=3,

        #для приближения используем область в 5 пикселей
        poly_n=5,

        #задаем сглаживание
        poly_sigma=1.2,

        #используем режим без флагов
        flags=0
    )

    return flow
    



def summarize_motion(mask, flow, delta_s):
    """Перевести смещения в скорость и кратко описать движение кадра.

    Аргументы:
        mask (np.ndarray): маска [H, W], ненулевые пиксели считаются движущимися.
        flow (np.ndarray): смещения [H, W, 2] в пикселях за шаг.
        delta_s (float): положительное время между кадрами, в секундах.

    Возвращает:
        dict: moving_fraction — доля ненулевой маски; median_speed_px_s —
            медиана нормы flow / delta_s только по ненулевой маске.
            Если маска пуста, оба значения равны 0.

    При неверных формах, NaN/Inf или неположительном delta_s — ValueError.
    """

    #проверяем, что время больше нуля
    if delta_s <= 0:
        raise ValueError('время должно быть больше нуля!!!!')

    #проверяем двумерность маски и налимие 2 потоков на пиксель
    if mask.ndim != 2 or flow.shape != mask.shape + (2,):
        raise ValueError('неверные размеры маски или потока, что очень грустно(')

    #проверяем на NaN и Inf
    if not np.isfinite(mask).all() or not np.isfinite(flow).all():
        raise ValueError('в маске или потоке есть NaN или бесконечность.. как так получилось?')

    #для движущихся пикселей значчение маски не равно нулю
    moving = mask != 0

    #если движущихся пикселей нет - возвращаем два нуля
    if not moving.any():
        return {'moving_fraction': 0.0, 'median_speed_px_s': 0.0}

    #считамем долю движущихся пикселей
    moving_fraction = float(moving.mean())

    #вычисляем длину вектора смещения каждого пикселя
    distance = np.linalg.norm(flow, axis=-1)

    #делим смещение на время и получаем
    #скорость пикселей в секунду
    speed = distance / delta_s

    #выбираем скорости только движущихся объектов 
    #и смотрим их медиану
    median_speed = float(np.median(speed[moving]))

    #возвращаем moving_fraction и median_speed_px_s
    return {'moving_fraction': moving_fraction, 'median_speed_px_s': median_speed}
