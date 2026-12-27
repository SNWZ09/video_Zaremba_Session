"""Часть 2: сравните признаки внешности и подключите DeepSORT.

Реализуйте три функции. Загрузка данных, метрики и видео уже готовы.
После базового запуска исследуйте ошибки и проверьте своё улучшение.
"""

import numpy as np

#импорт IoU
from players.people_metrics import iou

from math import ceil

from deep_sort_realtime.deepsort_tracker import DeepSort

def cosine_distances(queries, gallery):
    """Вычислить косинусные расстояния между запросами и образцами.

    Аргументы:
        queries (np.ndarray): признаки запросов [Q, D].
        gallery (np.ndarray): признаки известных образцов [G, D].

    Возвращает:
        np.ndarray: расстояния [Q, G] от 0 до 2; меньше — больше сходство.

    Нормализуйте векторы, не меняя входные массивы. Нулевой вектор,
    NaN/Inf или неверная размерность должны вызывать ValueError.
    Пустые Q и G допустимы: сохраните форму результата [Q, G].
    """
    #оба массива должны быть двумерными
    if queries.ndim != 2 or gallery.ndim != 2:
        raise ValueError('массивы должны быть двумерными')

    #оличество признаков у запрсоов и образцов должно совпадать
    if queries.shape[1] != gallery.shape[1]:
        raise ValueError('количество признаков не совпадает')

    #проверяем на NaN и бесконечные значения
    if not np.isfinite(queries).all() or not np.isfinite(gallery).all():
        raise ValueError('в признаках есть недопустимые значения')

    #создаем копию запросов и образцов
    queries = queries.astype(float)
    gallery = gallery.astype(float)

    #перебираем векторы для нормализации
    for i in range(len(queries)):

        #тут вычисление взял из первой ДЗшки
        length = np.linalg.norm(queries[i])

        #нулевой вектор - ошибка
        if length == 0:
            raise ValueError('в запросах есть нулевой вектор')

        #приводим длину вектора к единице
        queries[i] = queries[i] / length

    #перебираем так же векторы образцов
    for i in range(len(gallery)):
        length = np.linalg.norm(gallery[i])

        if length == 0:
            raise ValueError('в запросах есть нулевой вектор')

        gallery[i] = gallery[i] / length

    #получаем расстояния между парами
    distances = 1 - queries @ gallery.T

    #ограничиваем результат диапазоном
    return np.clip(distances, 0, 2)


def identify_people(queries, gallery, gallery_ids, threshold=0.3):
    """Найти ближайший известный образец или ответить «неизвестно».

    Аргументы:
        queries (np.ndarray): признаки запросов [Q, D].
        gallery (np.ndarray): признаки образцов [G, D].
        gallery_ids (np.ndarray): целочисленные ID образцов [G].
        threshold (float): наибольшее допустимое расстояние.

    Возвращает:
        np.ndarray: целочисленные ID [Q]. Если ближайшее расстояние больше
            threshold или gallery пуста, верните -1 для этого запроса.

    Используйте cosine_distances. При равных расстояниях выбирайте
    первый образец. Правильные ID запросов этой функции неизвестны.
    """

    #получаем запросы, образц, айдишники и допустимый порог расстояния

    distances = cosine_distances(queries, gallery)

    #создаем массив ответов
    result = np.full(len(queries), -1, dtype=int)

    #при пустой галереии - все игроки неизвестные
    if len(gallery) == 0:
        return result

    #перебираем запросы, где нужно определить игрока
    for i in range(len(queries)):
        best_index = distances[i].argmin()

        if distances[i, best_index] <= threshold:
            result[i] = gallery_ids[best_index]

    #возвращаем найденные айдишники
    return result

def track_with_deepsort(data, fps, max_age_s=1.0, cosine_threshold=0.3):
    """Сопроводить людей по готовым детекциям и признакам внешности.

    Аргументы:
        data (dict): frames — все шаги; det_frame — кадр каждой детекции;
            bbox [N, 4] — рамки xyxy; confidence [N] — уверенность;
            embeddings [N, 512] — признаки внешности.
        fps (float): частота исходного видео, до прореживания кадров.
        max_age_s (float): время ожидания трека без наблюдений, в секундах.
        cosine_threshold (float): порог сопоставления по внешности.

    Возвращает:
        list[dict]: по одному элементу {frame, time_s, tracks} на шаг.
            Формат каждого трека с примером приведён в docs/API.md.

    Используйте библиотеку deep-sort-realtime с внешними признаками.
    Выполняйте predict/update и на пустых шагах. Шаг кадров получите
    из frames (для единственного кадра примите 2). Время ожидания
    в шагах: ceil(max_age_s * fps / шаг). Разметка в data не передаётся.
    """

    #для единственного кадра принимаем шаг 2
    stride = 2

    #если кадров несколько
    if len(data['frames']) > 1:
        stride = int(data['frames'][1] - data['frames'][0])

    #переводим секунды в кол-во шагов
    max_age = ceil(max_age_s * fps / stride)

    #создаем трекер
    tracker = DeepSort(
        max_age=max_age,
        max_cosine_distance=cosine_threshold,
        nn_budget=50,
        n_init=3,
        max_iou_distance=0.7,
        embedder=None, 
    )

    #создаем список результатов
    result = []

    #перебираем каждый шаг
    for frame in data['frames']:

        frame = int(frame)

        #создаем список детекций, признаков и индексов
        detections = []
        embeddings = []
        indices = []

        #перебираем индексы детекций
        for index in range(len(data['det_frame'])):

            #смотрим только на текущий кадр
            if data['det_frame'][index] != frame:
                continue

            #получаем границы рамки
            x1, y1, x2, y2 = data['bbox'][index]

            #преобразуем границы в формат библиотеки
            box = [x1, y1, x2 - x1, y2 - y1]

            #получаем уверенность
            confidence = float(data['confidence'][index])

            #добавляем рамку, уверенность и название класса
            detections.append((box, confidence, 'person'))

            #добавляем признак и сохраняем индекс
            embeddings.append(data['embeddings'][index])
            indices.append(index)

        #передаем детекции, признаки и индексы трекеру
        tracks = tracker.update_tracks(detections, embeds=embeddings, others=indices)

        frame_tracks = []

        #перебираем действующие треки
        for track in tracks:
            #если шагов ноль - текущее наблюдение
            #но пока считаем, что текущей детекции нет
            observed = track.time_since_update == 0
            detection_index = None

            #если трек получил детекцию
            if observed:
                detection_index = int(track.get_det_supplementary())
                box = data['bbox'][detection_index].tolist()

            #если наблюдения нет
            else:
                box = track.to_ltrb().tolist()

                if box[2] <= box[0] or box[3] <= box[1]:
                    box = None

            #собираем состояние трека
            frame_tracks.append({
                'track_id': track.track_id,
                'bbox': box,
                'confirmed': track.is_confirmed(),
                'observed': observed,
                'missed_steps': int(track.time_since_update),
                'detection_index': detection_index,
            })

        #сохраняем и возвращаем результат
        result.append({
            'frame': frame,
            'time_s': frame / fps,
            'tracks': frame_tracks,
        })

    return result

    

def track_with_iou(data, fps, max_age_s=0.5, iou_threshold=0.3):
    """Реализовать простой трекер без признаков внешности и фильтра Калмана.

    Аргументы:
        data (dict): тот же формат детекций, что у track_with_deepsort.
        fps (float): частота исходного видео.
        max_age_s (float): срок хранения трека после последней детекции.
        iou_threshold (float): минимальное IoU для допустимого сопоставления.

    Возвращает:
        list[dict]: тот же формат кадров и треков, что у DeepSORT.

    Сопоставляйте последние рамки и текущие детекции один-к-одному по IoU.
    Можно использовать жадный выбор или scipy.linear_sum_assignment.
    Несопоставленная детекция создаёт новый ID. Просроченный трек удаляется
    до сопоставления; номера не переиспользуются. Пока трек ждёт наблюдения,
    сохраняйте последнюю рамку и observed=False. Все треки confirmed=True
    с создания. Признаки embeddings не используйте. IoU можно взять из
    players/people_metrics.py. Обработайте также пустые шаги и пустое видео.
    """

    #создаем список треков 
    tracks = []


    #немного возьму из tracker.py (первая ДЗшка)
    #начинаем id c 1
    next_id = 1

    #и создаем список результатов
    result = []

    #перебираем все шаги
    for frame in data['frames']:

        #превращаем номер кадра в целое число и рассчитываем время по фпс
        frame = int(frame)
        time_s = frame / fps

        #создаем список действующих треков
        active = []

        #перебираем их
        for track in tracks:

            #считаем время после последнгего наблюдения
            age = (frame - track['last_frame']) / fps

            #оставляем трек с еще не истекшим сроком
            if age <= max_age_s:

                #сначала считаем, что трек еще не получил измерение
                track['observed'] = False

                #учитываем шаг без измерения
                track['missed_steps'] += 1

                #сохраняем трек для сопсоставления
                active.append(track)

        #заменяем список треков оставшимися действующими трекамми
        tracks = active

        #перебираем индексы детекций
        for index in range(len(data['det_frame'])):

            #смотрим только на детекции текущего кадра
            if data['det_frame'][index] != frame:
                continue

            #получаем рамку
            box = data['bbox'][index].tolist()

            #создаем переменную, куда будем закидывать подходящий трек
            best_track = None

            #начинаем поиск с минимального IoU
            best_iou = iou_threshold

            #сравниваем текущую детекцию с действующими треками
            for track in tracks:

                #если трек уже получил детекцию - пропускаем его
                if track['observed']:
                    continue

                #получаем IoU последней рамки трека и детекции
                iou_values = iou([track['bbox']], [box])
                iou_value = iou_values[0, 0]

                #выбираем трек
                if iou_value >= best_iou:

                    #у наибольшего пересечения
                    #запоминаем IoU и трек
                    best_iou = iou_value
                    best_track = track

            #если нет подходящего трека - создаем (
            #присваиваем айдишник, добавляем трек, увеличиваем следующий айдишник)
            if best_track is None:
                best_track = {'track_id': next_id}
                tracks.append(best_track)
                next_id += 1

            #сохраняем рамку измерения
            best_track['bbox'] = box

            #запоминаем кадр последнего наблюдения
            best_track['last_frame'] = frame

            #отмечаем, что трек наблюдался
            best_track['observed'] = True

            #после наблюдения обнуляем пропуски
            best_track['missed_steps'] = 0

            #сохраняем индекс детекции
            best_track['detection_index'] = index

        #создаем список выходных сосстояний кадра
        frame_tracks = []

        #перебираем оставшиеся треки
        for track in tracks:

            #для трека, который не наблюдался, нет индекса текущей детекции
            detection_index = None

            #если измерение есть - берем индекс
            if track['observed']:
                detection_index = track['detection_index']

            #создаем словарь результатов
            frame_tracks.append({
                'track_id': track['track_id'],
                'bbox': track['bbox'].copy(),
                'confirmed': True,
                'observed': track['observed'],
                'missed_steps': track['missed_steps'],
                'detection_index': detection_index,
            })

        #добавляем результат, даже если у кадра нет тректов
        result.append({
            'frame': frame,
            'time_s': time_s,
            'tracks': frame_tracks,
        })

    return result




def player_statistics(rows, fps, image_size, grid_size=(12, 8)):

    """Рассчитать движение и карту посещений отдельно для каждого ID.

    Аргументы:
        rows (list[dict]): полная последовательность выходов трекера.
        fps (float): частота обработанных шагов (частота кеша, не исходника).
        image_size (tuple): ширина и высота исходного кадра в пикселях.
        grid_size (tuple): число столбцов и строк тепловой карты.

    Возвращает:
        dict: ключ — строковый ID; значение — словарь с observed_frames,
            observed_time_s, distance_px, mean_speed_px_s, max_speed_px_s
            и heatmap — список строк счётчиков посещений [строки, столбцы].

    Учитывайте только confirmed=True, observed=True и bbox не None.
    Положение — середина нижней стороны bbox. Время наблюдения равно
    observed_frames / fps. Путь и скорости считайте только между соседними
    шагами с наблюдением того же ID: через пропуски не соединяйте.
    Средняя скорость = суммарный путь / время этих соседних интервалов;
    без интервалов скорость 0. Для карты ограничьте точку границами кадра.
    Это статистика в плоскости изображения, не физические метры на площадке.
    """
    #получаем ширину и высоту изображения + тепловую карту (столбы, строки)
    width, height = image_size
    columns, lines = grid_size

    result = {}

    #создаем словарь интервалов (по которым движение считали)
    movement_time = {}

    previous = {}

    #перебираем все шаги
    for row in rows:
        
        #список наблюдений для текущего шага
        current = {}

        #перебираем треки текущего шага
        for track in row['tracks']:
            if not track['confirmed'] or not track['observed']:
                continue


            #треки без рамки не используем
            if track['bbox'] is None:
                continue

            person_id = str(track['track_id'])

            #если игрок встретился впервые - создаем статистику
            if person_id not in result:
                    result[person_id] = {
                        'observed_frames': 0,
                        'observed_time_s': 0.0,
                        'distance_px': 0.0,
                        'mean_speed_px_s': 0.0,
                        'max_speed_px_s': 0.0,
                        'heatmap': np.zeros((lines, columns), dtype=int),
                    }

                    #пока интервалов движения нет для этого игрока
                    movement_time[person_id] = 0.0

            #получаем статистику текущего игрока
            item = result[person_id]

            #границы рамки
            x1, y1, x2, y2 = track['bbox']

            #середину нижней стороны рамки
            point = np.array([(x1 + x2) / 2, y2])

            #увеличиваем количество шагов, шгде игрок наблюдался
            item['observed_frames'] += 1


            #координаты тепловой карты переводим в строки и столбцы
            column = int(point[0] / width * columns)
            line = int(point[1] / height * lines)

            #ограничиваем положение границами карты
            column = max(0, min(column, columns - 1))
            line = max(0, min(line, lines - 1))

            #добавляем посещенгие в ячейку
            item['heatmap'][line, column] += 1

            #считаем движение только при наблюдении айдишника на предыдщем шаге
            #тут помогал ИИ, прошу прощения, абсолютно не понимал, как посчитать это движение
            if person_id in previous:
                    previous_point, previous_time = previous[person_id]
                    distance = float(np.linalg.norm(point - previous_point))
                    delta_s = row['time_s'] - previous_time
                    speed = distance / delta_s
                    item['distance_px'] += distance
                    movement_time[person_id] += delta_s
                    item['max_speed_px_s'] = max(item['max_speed_px_s'], speed)

            #запоминаем наблюдение
            current[person_id] = (point, row['time_s'])

        previous = current

    #делаем расчет для каждого игрока
    for person_id in result:
        item = result[person_id]
        item['observed_time_s'] = item['observed_frames'] / fps
        if movement_time[person_id] > 0:
            item['mean_speed_px_s'] = item['distance_px'] / movement_time[person_id]
        item['heatmap'] = item['heatmap'].tolist()

    return result



