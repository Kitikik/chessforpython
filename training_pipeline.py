
import numpy as np
import os
import pickle
import glob
from model_architecture import ChessPositionEvaluation
from data_parser import AdvancedChessDataParser

class ChessTrainPipeline:
    """
    Соединяет парсер и нейросеть для множетсва PGN файлов
    """
    def __init__(self):
        self.parser = AdvancedChessDataParser()
        self.evaluator = ChessPositionEvaluation()
        self.move_to_index = None
        self.index_to_move = None
        self.vocab_size = 4672

    def build_move_vocabulary(self):
        """
        Создает словарь всевозможных шахматных ходов
        """ 
        import chess

        board = chess.Board()
        all_moves = set()

        for move in board.legal_moves: #все легальные ходы
            all_moves.add(move.uci())

        special_moves = [
            'e1g1', 'e1c1', 'e8g8', 'e8c8',
            'a7a8q', 'a7a8r', 'a7a8b', 'a7a8n',
            'h2h1q', 'h2h1r', 'h2h1b', 'h2h1n'
        ] #специальные ходы

        for move in special_moves:
            all_moves.add(move)

        sorted_moves = sorted(list(all_moves))

        #Если ходов меньше, чем 4672, добавляем фиктивные
        while len(sorted_moves) < self.vocab_size:
            sorted_moves.append(f'dummy_move_{len(sorted_moves)}')

        #Если ходов больше, чем 4672, обрезаем массив
        if len(sorted_moves) > self.vocab_size:
            sorted_moves = sorted_moves[:self.vocab_size]

        self.move_to_index = {move: ind for ind, move in enumerate(sorted_moves)}
        self.index_to_move = {ind: move for move, ind in self.move_to_index.items()}

    def find_pgn_files(self, data_dir='data'):
        """
        Находит и возвращает все pgn файлы в заданной папке
        """
        pattern = os.path.join(data_dir, "*.pgn")
        pgn_files = glob.glob(pattern)

        if not pgn_files:
            print(f'В папке {data_dir} не найдено PGN файлов')
            return []
        
        print(f'Найдено {len(pgn_files)} PGN файлов в папке {data_dir}')
        return pgn_files
    
    def prepare_training_data_from_multiple_files(self, data_dir='data', max_games_per_file=50, max_total_games=1000):
        """
        Готовит данные из множетсва PGN файлов
        """
        print(f'Подоготовка данных из заданных файлов директории {data_dir}')

        pgn_files = self.find_pgn_files(data_dir)
        if not pgn_files:
            return None
        
        self.build_move_vocabulary() #создаем словарь один раз для всех PGN файлов

        all_training_data = []
        total_games = 0

        for pgn_file in pgn_files:
            if total_games >= max_total_games:
                print(f'Достигнут лимит в {max_total_games} партий')

            print(f'Обработка файла: {os.path.basename(pgn_file)}')

            games_to_take = min(max_games_per_file, max_total_games - total_games) #число партий для обучения из каждого файла
            raw_data = self.parser.parse_pgn_file(pgn_file, games_to_take) #парсим файл

            if not raw_data or len(raw_data['positions']) == 0:
                print(f'В файле {os.path.basename(pgn_file)} нет данных')
                continue

            file_training_data = self._convert_raw_data_to_training(raw_data)
            all_training_data.extend(file_training_data) #преобразование в формат для обучения

            total_games += games_to_take

            print(f'Файл {os.path.basename(pgn_file)} обработан, собрано {len(file_training_data)} позиций')
        
        print(f'Собрано {len(all_training_data)} позиций')
        return all_training_data
    
    def _convert_raw_data_to_training(self, raw_data):
        """
        Преобразует сырые данные в формат для обучения
        """
        training_data = []

        for i in range(len(raw_data['board_tensors'])):
            board_tensor = raw_data['board_tensors'][i]
            meta_vector = raw_data['meta_vectors'][i]
            target = raw_data['targets'][i]
            move_uci = raw_data['moves'][i]

            move_vector = self._encode_move(move_uci)
            training_example = (board_tensor, meta_vector, target, move_vector)
            training_data.append(training_example)

        return training_data
    
    def _encode_move(self, move_uci: str) -> np.ndarray:
        """
        Переводит ход UCI в one-hot (двоичный) вектор
        """
        move_vector = np.zeros(len(self.move_to_index), dtype=np.float32)

        if move_uci in self.move_to_index:
            move_vector[self.move_to_index[move_uci]] = 1.0
        else:
            move_vector[:] = 1.0 / len(self.move_to_index)

        return move_vector
    
    def train_model(self, training_data, epochs=5, validation_split=0.1):
        """
        Обучение модели на подготовленных данных
        """
        if not training_data:
            print('Нет данных для обучения')
            return None
        
        print('Начало обучения модели')

        history = self.evaluator.train(
            dataset=training_data,
            epochs=epochs,
            validation_split=validation_split,
            batch_size=32
        )

        print('Обучение прошло успешно!!!')
        return history
    
    def save_trained_model(self, model_path="chess_ai.h5", vocab_path="chess_vocabulary.pkl"):
        """
        Сохзраняет обученную модель и словарь ходов
        """
        os.makedirs('models', exist_ok=True) #Создаем папку models, если её нет

        self.evaluator.save_model(model_path) #Сохраняем модель

        vocab_data = {
            'move_to_index' : self.move_to_index,
            'index_to_move' : self.index_to_move
        } #Создаем словарь ходов

        with open(vocab_path, 'wb') as f:
            pickle.dump(vocab_data, f)

        print(f'Модель сохранена в {model_path}')
        print(f'Словарь ходов сохранен в {vocab_path}')

    def evaluate_model(self, test_pgn_path='test.pgn', num_test_games=5):
        """
        Тестировка модели на нескольких партиях
        """
        print('Тест модели:')

        test_data = self.prepare_training_data_from_multiple_files(
            data_dir=os.path.dirname(test_pgn_path),
            max_games_per_file=num_test_games,
            max_total_games=num_test_games
        ) #вытащили тестовые данные

        if test_data:
            board_tensor, meta_vector, target, move_vector = test_data[0]
            evaluation, move_probs = self.evaluator.evaluate_position(board_tensor, meta_vector)

            print(f'Тестовая оценка: {evaluation:.3f}')
            print(f'Изначальная цель: {target:.3f}')
            print('модель обучена и работает')
