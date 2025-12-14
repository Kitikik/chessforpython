import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Отключить GPU
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'   # Подавить warnings TF

import unittest
import chess
from chess_engine import ChessEngine 

class TestChessEngine(unittest.TestCase):
    def setUp(self):
        self.engine = ChessEngine(model_path="chess_ai.h5", vocab_path="chess_vocabulary.pkl")
    
    def test_initialization(self):
        self.assertEqual(self.engine.board.fen(), chess.Board().fen(), "Доска должна быть в стартовой позиции")
    
    def test_valid_move(self):
        opponent_move = 'e2e4'
        response = self.engine.make_move(opponent_move)
        self.assertIsNotNone(response, "Должен быть ответный ход")
        self.assertIsInstance(response, str, "Ответ должен быть строкой UCI")
    
    def test_invalid_move(self):
        invalid_move = 'e2e5'
        with self.assertRaises(ValueError):
            self.engine.make_move(invalid_move)
    
    def test_game_over_checkmate(self):
        # Устанавливаем позицию с матом (дурацкий мат, белые в мате, их ход)
        checkmate_fen = 'rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3'
        self.engine.board.set_fen(checkmate_fen)
        response = self.engine.make_move('e1e2')  # Любой UCI-формат, не применяется, т.к. игра окончена
        self.assertIsNone(response, "Должен вернуть None при окончании игры")
    
    def test_game_over_stalemate(self):
        # Позиция пата (белые на ходу, нет легальных ходов)
        stalemate_fen = '8/6b1/8/8/8/n7/PP6/K7 w - - 0 1'
        self.engine.board.set_fen(stalemate_fen)
        response = self.engine.make_move('a1a2')  # Не имеет значения, не применяется
        self.assertIsNone(response, "Должен вернуть None при пате")
    
    def test_simulate_short_game(self):
        # Симулируем короткую партию (ходы оппонента — белые)
        moves = ['e2e4', 'g1f3', 'f1c4']  # Корректные ходы белых
        for move in moves:
            response = self.engine.make_move(move)
            self.assertIsNotNone(response, f"Должен быть ответ на {move}")
            print(f"Оппонент: {move}, Двигатель: {response}")  # Для лога
    
if __name__ == '__main__':
    unittest.main()
