"""Часть 1: реализуйте функции для мяча, бросков и обучения модели.

Начните с track_ball и find_candidates, затем перейдите к обучению.
Загрузка данных, сохранение весов, оценка и видео уже готовы.
"""

#импорты для обучения и работы с тензорами + сохранения лучших весов
import torch
from copy import deepcopy

from torch import nn

#тут я добавлю фильтр Калмана из своей первой ДЗшки
#+ куча формул из API.md
import numpy as np

class KalmanCV:
    """Фильтр Калмана с постоянной скоростью для состояния [cx, cy, vx, vy].

    Параметры
    ----------
    center : Iterable[float]
        Начальный центр объекта в пикселях.
    process_var : float
        Дисперсия шума движения.
    measurement_var : float
        Дисперсия ошибки измерения координат.

    Атрибуты
    --------
    x : np.ndarray
        Состояние формы (4,); скорости измеряются в пикселях в секунду (теперь).
    P : np.ndarray
        Ковариация состояния формы (4, 4).
    """

    def __init__(self, center, process_var, measurement_var):
        cx, cy = center
        self.x = np.array([cx, cy, 0.0, 0.0], dtype=float)
        self.P = np.diag([100.0, 100.0, 400.0, 400.0])
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        self.R = np.eye(2) * measurement_var
        self.process_var = float(process_var)

    @property
    def center(self) -> np.ndarray:
        """Вернуть копию центра объекта формы (2,)."""
        return self.x[:2].copy()

    def predict(self, dt: float = 1.0):
        """Спрогнозировать состояние через dt секунд и вернуть центр (2,).

        Обновите x и P. Матрицы перехода F и шума Q зависят от dt.
        """

        #код беру из урока на платформе 'Урок 3. Модели движения объектов и пространство состояний'
        #матрица перехода F
        F = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt ],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            ])

        #матрица шума Q
        #в том же уроке написано 'q * np.array...', тут q нет, поэтому заменяем его на process_var
        Q = self.process_var * np.array([
            [dt**4 / 4, 0.0, dt**3 / 2, 0.0],
            [0.0, dt**4 / 4, 0.0, dt**3 / 2],
            [dt**3 / 2, 0.0, dt**2, 0.0],
            [0.0, dt**3 / 2, 0.0, dt**2],
            ])

        #и рассчитываем прогноз x и P
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q


        return self.center

    def update(self, measurement):
        """Уточнить состояние по измеренному центру и вернуть центр (2,).

        measurement содержит две координаты в пикселях. Обновите x и P;
        для ковариации используйте форму Джозефа из материала курса.
        """
        # todo(student): невязка, S, коэффициент K, коррекция x и P.

        #код беру из урока на платформе 'Урок 4. Фильтр Калмана: прогноз, измерение и коррекция'
        #превращаем координаты в массив
        z = np.asarray(measurement, dtype=float)

        #вычисляем невязку
        innovation = z - self.H @ self.x

        #ковариацию невяфзки
        S = self.H @ self.P @ self.H.T + self.R


        #коэффициент Калмана
        K = np.linalg.solve(S, self.H @ self.P).T

        #корректируем состояние невязкой
        self.x = self.x + K @ innovation

        #обновляем ковариацию с помозью формы Джозефа
        I_KH = np.eye(4) - K @ self.H
        self.P = (I_KH @ self.P @ I_KH.T + K @ self.R @ K.T)

        #и вместо поднятия ошибки возвращаем уточненные координаты центра
        return self.center



class FrameBaseline(nn.Module):
    """Готовый пример: модель исхода по последнему кадру окна."""

    def __init__(self):
        """Создать небольшую сеть: 70 признаков → 32 числа → один logit."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(70, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features):
        """Преобразовать тензор [пачка, время, 70] в logits [пачка]."""
        last_frame = features[:, -1]
        return self.net(last_frame).squeeze(-1)


class TemporalOutcomeModel(nn.Module):
    """Модель исхода броска: последний кадр, среднее или GRU."""

    def __init__(self, kind="gru"):
        """Создать слои выбранной модели.

        Аргументы:
            kind (str): «last», «mean» или «gru». Для «last» можно
                использовать готовый FrameBaseline.
        """
        super().__init__()

        #сохраняем название выбранной модели
        self.kind = kind

        #если выбран последний шаг - используем готовый FrameBaseline
        if kind == 'last':
            self.baseline = FrameBaseline()


        #lkz mean и gru надо создать обработку признаков каждого шага
        else:

            #собирамем проекцию из слоев, уже использованных в FrameBaseline
            self.projection = nn.Sequential(
                nn.Linear(70, 32),
                nn.ReLU(),
            )

            #преобразуем 32 числа в один резульатт
            self.output = nn.Linear(32, 1)

            #и, если gru 
            #нужен доп слой
            if kind == 'gru':
                self.gru = nn.GRU(32, 32, batch_first=True)


    def forward(self, features):
        """Вычислить исход для каждого окна.

        Аргументы:
            features (torch.Tensor): окна [пачка, время, 70].

        Возвращает:
            torch.Tensor: logits [пачка], без sigmoid.
        """
        #если выбрал last
        #передаем данные готовой модели
        if self.kind == 'last':
            return self.baseline(features)

        #иначе
        #превращаем 70 чисел в 32
        projected = self.projection(features)

        #если mean, объединяем шаги усреднением
        if self.kind == 'mean':
            state = projected.mean(dim=1)

        #если gru
        #то обрабатываем шаги последовательно
        else:

            #получаем скрытое состояние
            _, hidden = self.gru(projected)

            #и выбираем скрытое состояние последнего слоя
            state = hidden[-1]

        #возвращаем так же, как в FrameBaseline
        return self.output(state).squeeze(-1)


def build_training_windows(features, time_s, attempts, length):
    """Собрать окна с известными исходами для обучения.

    Аргументы:
        features (np.ndarray): признаки [кадры, признаки], уже нормализованы.
        time_s (np.ndarray): время каждого шага в секундах.
        attempts (list[dict]): попытки с reference_time_s и outcome.
        length (int): число шагов в окне.

    Возвращает:
        tuple: X [окна, length, признаки] и y [окна], оба float32.
            made = 1, missed = 0; uncertain пропускается.

    Концы окон: range(length - 1, len(features), 2). Конец должен попасть
    в интервал [reference_time_s + 0.8, reference_time_s + 1.8].
    Если примеров нет, верните пустые массивы с теми же размерностями.
    """
    #собираем окна

    #создаем список окон, которые пойдут в модель
    #и список правильных ответов для этих окон
    X = []
    y = []

    #перебираем концы полных окон с шагом 2
    for end in range(length - 1, len(features), 2):

        #получаем время последнего шага текущего окна
        end_time = time_s[end]

        #ищем попытку броска
        for attempt in attempts:

            #неопределенные исходы не используем в обучении
            if attempt['outcome'] == 'uncertain':
                continue

            #получаем время попытки броска
            reference_time = attempt['reference_time_s']

            #конец окна должен попасть в нужные временной промежуток
            if reference_time + 0.8 <= end_time <= reference_time + 1.8:

                #береем окно до end вкл.
                window = features[end - length + 1:end + 1]

                #добавляем найденное окно в обучающие примеры
                X.append(window)


                #попадание обозначаем единицей
                if attempt['outcome'] == 'made':
                    y.append(1)

                #любой другой исход - промах
                else:
                    y.append(0)

                #остальные попытки не рассматриваем
                break

        #если примеров нет - возвращаем пустые массивы
    if len(X) == 0:

        #создаем пустой массив окон
        X = np.empty((0, length, features.shape[1]), dtype=np.float32)

        #и пустой массив правильных ответов
        y = np.empty(0, dtype=np.float32)

        return X, y

    #преобразуем список окон в массив по условию
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    return X, y




def train_model(model, train_data, validation_data, config):
    """Обучить переданную модель на CPU и восстановить её лучшие веса.

    Аргументы:
        model (nn.Module): модель, которую нужно обучить.
        train_data (tuple): обучающие массивы (X, y).
        validation_data (tuple): проверочные массивы (X, y).
        config (dict): epochs — число эпох, lr — шаг обучения, seed.

    Возвращает:
        dict: curve — список {epoch, train_loss, validation_brier};
            best_epoch — номер лучшей эпохи, начиная с 1.

    Используйте BCEWithLogitsLoss. Лучшие веса выбирайте по минимальному
    validation Brier. Сохранять файлы здесь не нужно: это делает runner.
    """
    #самое главное, фиксируем сид
    torch.manual_seed(config['seed'])

    #обучение будет на ЦПУ
    model.cpu()

    #преобразуем обучающие и валидационные окна и их правильные ответы в тензоры
    train_x = torch.tensor(train_data[0], dtype=torch.float32)
    train_y = torch.tensor(train_data[1], dtype=torch.float32)
    validation_x = torch.tensor(validation_data[0], dtype=torch.float32)
    validation_y = torch.tensor(validation_data[1], dtype=torch.float32)

    #делаем оптимизатор из условия
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'])

    #теперь функцию потерь
    loss_function = nn.BCEWithLogitsLoss()

    #делаем список результатов всех эпох
    curve =[]

    #делаем заготовки лучших значений
    best_brier = None
    best_epoch = 0
    best_weights = None

    #обучаем нужное количество эпох
    # (нумерацию с единицы начинаем)
    for epoch in range(1, config['epochs'] + 1):

        #включаем режим обучения, обнуляем градиенты
        #получаем логиты, сравниваем с правильными ответами с помощью функции потерь
        #вычисляем градиенты, обновляем параметры и переключаем в режим оценки
        model.train()
        optimizer.zero_grad()
        logits = model(train_x)
        loss = loss_function(logits, train_y)
        loss.backward()
        optimizer.step()
        model.eval()

        #оцениваем без вычисления градиентов
        with torch.no_grad():
            #получчаем логиты
            validation_logits = model(validation_x)

            #применяем сигмоиду
            probabilities = torch.sigmoid(validation_logits)

            #validation_brier по формуле
            #BS = Σ(p − y)² / N
            validation_brier = ((probabilities - validation_y) ** 2).mean().item()

        #сохраняем резульаты лучшей эпохи
        curve.append({
            'epoch': epoch,
            'train_loss': loss.item(),
            'validation_brier': validation_brier
            })

        #выбираем эпоху с минимальным validation_brier
        #первую - сразу сохраним, а потом будем просто сравнивать с ней остальные
        if best_brier is None or validation_brier < best_brier:
            best_brier = validation_brier
            best_epoch = epoch

            #и копируем веса
            best_weights = deepcopy(model.state_dict())

    #восстанавливаем веса лучшей эпохи
    model.load_state_dict(best_weights)
        
    #возвращаем историю обучения и номер лучшей эпохи
    return {'curve': curve, 'best_epoch': best_epoch}




def track_ball(detections, rim):
    """Сопроводить мяч фильтром Калмана, используя только доступное прошлое.

    Аргументы:
        detections (list): шаги (frame, time_s, объекты). Каждый объект —
            словарь с class_name, confidence и box = [x1, y1, x2, y2].
        rim (np.ndarray): прямоугольник кольца [x1, y1, x2, y2].

    Возвращает:
        list[dict]: по одному состоянию на шаг: frame, time_s, observed,
            x, y, vx, vy. Координаты — в пикселях, скорости — в пикселях/с.
            До появления состояния x, y, vx, vy равны None.

    Обработайте пропуски и выбросы. При прогнозе без принятого наблюдения
    observed = False. Входные данные не изменяйте.
    """
    #по факту, основная логика вщять из tracker (первая ДЗшка)
    #создаем пустой список, куда будем добавлять состояние мяча
    #на каждом шаге
    result = []

    #пока мяча нет - фильтра Калмана тоже нет
    kalman = None

    #задаем переменную, где будем хранить время предыдущего шага для расчета dt
    previous_time = None

    #считаем шаги без измерения
    missed = 0

    #получаем номер кадра, вермя и список обнаруженных объектов
    for frame, time_s, objects in detections:

        #в начале всегда считаем, что нужного измерения нет
        observed = False

        #если фильтр уже есть - прогнозируем положение мяча
        if kalman is not None:
            #'Временной шаг берите из времени'
            #из текста задания
            dt = time_s - previous_time

            #выполняем прогноз
            kalman.predict(dt)

        #сохраняем наиболее уверенную детекцию мяча
        best = None

        #перебираем объекты кадра
        for obj in objects:
            #смотрим только мяч
            if obj['class_name'] == 'ball':

                #если детекции еще нет или есть более уверенная,
                #сохраняем новую детекцию
                if best is None or obj['confidence'] > best['confidence']:
                    best = obj

        #если на кадре есть мяч, получаем его координаты
        if best is not None:

            #получаем левую, верхнюю, правю и нижнюю границы рамки
            x1, y1, x2, y2 = best['box']

            #рассчитываем центр рамки мяча
            center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])

            #если фильтра еще нет, создаем его
            if kalman is None:

                #(взял значения из первой ДЗшки)
                kalman = KalmanCV(center, 25.0, 36.0)

                #и отмечаем, что мяч был замечен
                observed = True

            #если фильтр уже есть,
            #надо сравнить с прогнозом
            else:

                #находим разницу между измерением и прогнозом
                innovation = center - kalman.H @ kalman.x

                #вычисляем расстояние между этими двумя точками
                distance = np.linalg.norm(innovation)

                #принимаем измерение на росстоянии не больше 80 пикселей
                if distance <= 80:

                    #уточняем состояние фильтра
                    kalman.update(center)

                    #и отмечаем, что мяч был замечен
                    observed = True
        #если измерение принято, последовательность пропусков обнуляем
        if observed:
            missed = 0

        #если фильтр есть, но измерение не принято, считаем шаг пропуском
        elif kalman is not None:
            missed += 1

            #используем предел в 15 шагов
            if missed > 15:

                #забываем мяч
                kalman = None

        #до появления фильтра (или после удаления)
        #координаты и скорость неизвестны
        state = [None, None, None, None]

        #если фильтр существует
        #получаем текущее состояние
        if kalman is not None:
            state = kalman.x.tolist()

        #добавляем результат текущего шага
        result.append({
            'frame': frame,  # Сохраняем исходный номер кадра.
            'time_s': time_s,  # Сохраняем время текущего шага.
            'observed': observed,  # Указываем, было ли принято измерение мяча.
            'x': state[0],  # Сохраняем горизонтальную координату.
            'y': state[1],  # Сохраняем вертикальную координату.
            'vx': state[2],  # Сохраняем горизонтальную скорость в пикселях в секунду.
            'vy': state[3],  # Сохраняем вертикальную скорость в пикселях в секунду.
        })

        #запоминаем врея, чтобы на след. шаге рассчитать
        #прошедший промежуток
        previous_time = time_s

    return result


def find_candidates(tracks, rim):
    """Найти попытки броска по движению мяча около кольца.

    Аргументы:
        tracks (list[dict]): состояния из track_ball.
        rim (np.ndarray): прямоугольник кольца [x1, y1, x2, y2].

    Возвращает:
        list[float]: возрастающие времена кандидатов в секундах.
            Используйте время наблюдаемого кадра, без интерполяции назад.

    Подавляйте повторы. Правило пересечения и численные параметры
    для базового сравнения описаны в docs/API.md.
    """
    #берем формулы (rim_y1 - 0.5 * rim_width и прочие)
    #из API.md

    #получаем 4 границы кольца
    x1, y1, x2, y2 = rim

    #рассчитываем ширину кольца
    rim_width = x2 - x1

    #рассчитываем центр кольца
    rim_center = (x1 + x2) / 2

    #линия подлета выше верхней границы кольца
    line = y1 - 0.5 * rim_width

    #создаем список для времени попыток броска
    candidates = []

    #пока что нет предыдущего наблюдения мяча
    previous_y = None

    #и попытки броска
    last_time = None

    #перебираем состояния мяча
    for track in tracks:

        #используем только состояния с принятым наблюдением
        if not track['observed']:
            continue

        #получаем координаты мячва
        x = track['x']
        y = track['y']

        #и время текущего наблюдения
        time_s = track['time_s']

        #проверяем, было ли предыдущее наблюдение
        #(чтобы поискать пересечения)
        if previous_y is not None:

            #пересечение ищется сверху вниз
            if previous_y < line <= y:

                #проверяем горизонтальное расстояние до центра кольца
                if abs(x - rim_center) <= 1.5 * rim_width:

                    #подавляем повторы в течение 1.2 сек
                    if last_time is None or time_s - last_time >= 1.2:

                        #добавляем время наблюдения
                        candidates.append(time_s)

                        #и запоминаем время попытки
                        last_time = time_s
       
       #сохраняем вертикальную координату, чтобы потом посмотреть
       #пересек ли мяч линию 
        previous_y = y

    return candidates
