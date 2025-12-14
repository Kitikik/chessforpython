import tensorflow as tf
import numpy as np
import chess

class ChessPositionEvaluation:
    """
    NN модель для оценки позиций.
    Использует два входа:   - доска (8*8*16)
                            - мета-информация (3 параметра)
    Имеет два выхода:       - оценка позиции (от -1 до 1)
                            - вероятность ходов (4672 класса)
    """

    def __init__(self, model_path=None):
        """
        Инициализация модели.
        На вход: путь к сохраненной (str) or None
        """
        if model_path:
            self.model = tf.keras.models.load_model(model_path)
        else:
            self.model = self._build_adv_model()
    
    def _build_adv_model(self):
        """
        Создание архитектуры нейронной сети.
        Работает с выходами класса AdvancedChessDataParser:
            - board_tensor (доска 8*8*16)
            - meta_vector (мета-данные: прогресс, номер хода и мат. балланс)
        Возвращает:
            - tf.keras.Model (скомп. модель)
        """
        board_input = tf.keras.layers.Input(shape=(8, 8, 16), name='board_input') #вход для доски

        #сверточные слои:
        x = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same')(board_input) #1 слой: 64 фильтра 3х3
        x = tf.keras.layers.BatchNormalization()(x) #нормализация для ускорения обучения
        x = tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x) #2 слой: 128 фильтров 3х3
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x) #3 слой: 256 фильтров 3х3
        x = tf.keras.layers.BatchNormalization()(x)

        x = tf.keras.layers.GlobalAveragePooling2D()(x) #усреднение каждого канала по всей доске

        meta_input = tf.keras.layers.Input(shape=(3,), name='meta_input') #вход мета-данных

        combined = tf.keras.layers.concatenate([x, meta_input]) #объединение признаков доски и мета-информации

        #полносвязные слои:
        combined = tf.keras.layers.Dense(512, activation='relu')(combined) #512 нейронов для ананализа сложных взаимосвязей
        combined = tf.keras.layers.Dropout(0.3)(combined) #защита от переобучения
        combined = tf.keras.layers.Dense(256, activation='relu')(combined) #256 нейронов для дальнейшего выделения признаков
        combined = tf.keras.layers.Dropout(0.3)(combined)
        combined = tf.keras.layers.Dense(128, activation='relu')(combined) #128 нейронов для финальных преобразований
        combined = tf.keras.layers.Dropout(0.3)(combined)

        evaluation = tf.keras.layers.Dense(1, activation='tanh', name='evaluation')(combined) #оценка позиции
        # -1: решающее преимущество черных
        # 0: равная позиция
        # 1: белые имеют решающее преимущество

        move_prediction = tf.keras.layers.Dense(4672, activation='softmax', name='move_prediction')(combined) #вероятности ходов

        model = tf.keras.models.Model(
            inputs=[board_input, meta_input],
            outputs=[evaluation, move_prediction]
        ) #создаем модель на 2 входа и 2 выхода

        #Компилляция модели с разными ф-циями потерь для каждого выхода:
        model.compile(optimizer='adam',
            loss={
                'evaluation' : 'mse', #Mean Squared Error
                'move_prediction' : 'categorical_crossentropy' #для классификации ходов
            },
            loss_weights={
                'evaluation' : 0.7, #большой вес для оценки позиции
                'move_prediction' : 0.3 #меньший для предсказания ходов
            },
            metrics={
                'evaluation' : ['mae'],
                'move_prediction' : ['accuracy']
            }
        )

        return model
    
    def evaluate_position(self, board_tensor, meta_vector):
        """
        Оценка позиции при помощи нейронной сети.
        Вход:   - board_tensor
                - meta_vector
        Выход:  - turple:
                    - оценка позиции: от -1 до 1 (float)
                    - вероятности ходов: массив из 4672 вероятностей (np.array)
        """
        #добавление размерности батча (1) для предсказания
        board_input = np.expand_dims(board_tensor, axis=0) # => (1, 8, 8, 16)
        meta_input = np.expand_dims(meta_vector, axis=0) # (1, 3)

        #Проход серез NN:
        evaluation, move_probs = self.model.predict(
            [board_input, meta_input],
            verbose=0 #не выводить прогресс
        )

        return float(evaluation[0][0]), move_probs[0] #возвращаем без батча
    
    def train(self, dataset, epochs=10, validation_split=0.1, batch_size=32):
        """
        Обучение на данных от AdvancedChessDataParser.
        Вход:   - dataset: [(board_tensor, meta_vector, target, move_target)]
                - epochs - число эпох обучения (int)
                - validation_split - доля данных для валидации (float)
                - batch_size - размер батча (int)
        Выход:  - history - история обучения
        """
        #Разделение данных:
        board_tensors = np.array([i[0] for i in dataset])
        meta_vectors = np.array([i[1] for i in dataset])
        targets = np.array([i[2] for i in dataset])
        move_targets = np.array([i[3] for i in dataset])

        #Обучение:
        history = self.model.fit(
            [board_tensors, meta_vectors], #входные данные
            [targets, move_targets], #целевые значения
            epochs=epochs,
            validation_split=validation_split,
            batch_size=batch_size,
            verbose=1,
            shuffle=True
        )

        return history
    
    def save_model(self, filepath):
        """
        Сохранение модели.
        Вход: путь сохранения модели (str)
        """
        self.model.save(filepath)

    def summary(self):
        """
        Вывод информации о модели.
        """
        self.model.summary()

