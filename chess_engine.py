import tensorflow as tf
import numpy as np
import chess
import pickle
import os
from model_architecture import ChessPositionEvaluation  # 
from data_parser import AdvancedChessDataParser  # Ваш парсер

class ChessEngine:
    def __init__(self, model_path, vocab_path):
        """
        Инициализация движка:
        - Загружает модель.
        - Загружает парсер для конвертации доски.
        - Инициализирует доску в стартовой позиции.
        - Загружает словарь ходов.
        """
        self.evaluator = ChessPositionEvaluation(model_path=model_path)
        self.parser = AdvancedChessDataParser()
        self.board = chess.Board()
        self.load_vocab(vocab_path)
        
    def load_vocab(self, vocab_path):
        """
        Загружает словарь ходов из .pkl файла.
        """
        import pickle
        with open(vocab_path, 'rb') as f:
            vocab_data = pickle.load(f)
        self.move_to_index = vocab_data['move_to_index']
        self.index_to_move = vocab_data['index_to_move']
    
    def predict_best_move(self, board_tensor, meta_vector, legal_moves):
        """
        Предсказывает лучший UCI-ход на основе вероятностей из модели.
        Фильтрует только по легальным ходам.
        
        Ввод:
            - board_tensor: тензор доски (8x8x16)
            - meta_vector: мета-вектор (3)
            - legal_moves: list of chess.Move (легальные ходы)
        Вывод:
            - str: UCI-строка лучшего хода или None, если ходов нет
        """
        if not legal_moves:
            return None
        
        # Вероятности ходов
        _, move_probs = self.evaluator.evaluate_position(board_tensor, meta_vector)
        
        # Конвертация в формат UCI
        legal_uci = [move.uci() for move in legal_moves]
        
        best_prob = -1
        best_uci = None
        
        for uci in legal_uci:
            if uci in self.move_to_index:
                idx = self.move_to_index[uci]
                prob = move_probs[idx]
                if prob > best_prob:
                    best_prob = prob
                    best_uci = uci
        
        if best_uci is None: #если в словаре нет возможного хода
            import random
            best_uci = random.choice(legal_uci)
        
        return best_uci
      
    def make_move(self, uci_move: str = None) -> str:
        if self.board.is_game_over():
            print("Игра уже окончена!")
            return None
        
        # Если передан ход оппонента, применяем его
        if uci_move:
            try:
                self.board.push_uci(uci_move)
            except ValueError:
                raise ValueError(f"Нелегальный ход оппонента: {uci_move}")
            
            if self.board.is_game_over():
                print("Игра окончена после хода оппонента!")
                return None
        
        # вычисляем номер хода
        move_number = self.board.ply() // 2 + 1
        
        # получаем только легальные ходы
        legal_moves = list(self.board.legal_moves)
        
        if not legal_moves:
            print("Нет легальных ходов!")
            return None
        
        board_tensor, meta_vector = self.parser.create_advanced_board_tensor(self.board, move_number) # конвертируем доску в input для модели
        
        best_uci = self.predict_best_move(board_tensor, meta_vector, legal_moves)         # предсказываем лучший ход, фильтруя по легальным ходам
        
        if best_uci is None:
            print("Не удалось найти подходящий ход!")
            return None
        
        self.board.push_uci(best_uci) # применяем ход к доске
        
        return best_uci
