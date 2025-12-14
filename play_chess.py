import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import chess
import chess.engine
from chess_engine import ChessEngine

class ChessGame:
    def __init__(self, model_path="chess_ai.h5", vocab_path="chess_vocabulary.pkl"):
        self.engine = ChessEngine(model_path=model_path, vocab_path=vocab_path)
        self.board = self.engine.board
    
    def print_board(self):
        print("Ваша текущая позиция:")
        print(self.board)
        #print(f"FEN: {self.board.fen()}")
        print(f"Ход: {'Белые' if self.board.turn else 'Чёрные'}")
        
        if self.board.is_check():
            print("Поставлен шах")
        
        legal_moves = list(self.board.legal_moves)
        print(f"Доступное количество ходов: {len(legal_moves)}")
    
    def get_game_status(self):
        if self.board.is_checkmate():
            return "Мат! Победили " + ("чёрные" if self.board.turn == chess.WHITE else "белые")
        elif self.board.is_stalemate():
            return "Пат - ничья!"
        elif self.board.is_insufficient_material():
            return "Ничья - недостаточно материала"
        elif self.board.can_claim_draw():
            return "Можно заявить ничью"
        elif self.board.is_check():
            return "Шах"
        else:
            return "Игра продолжается"
    
    def play_human_vs_engine(self, human_color=chess.WHITE):
        print("Игра в шахматы - человек против нейросети")
        print(f"Дорогой пользователь, Вы играете за: {'БЕЛЫЕ' if human_color == chess.WHITE else 'ЧЁРНЫЕ'}")
        print("Предоставляем формат хода: e2e4, g1f3, e7e8q (для превращения)")
        print("Дорогой пользователь, Вам доступны команды: 'quit' - выход, 'moves' - показать ходы, 'undo' - отменить ход")
        
        move_history = []
        if human_color == chess.BLACK:
            print("\nДвижок (белые) делает первый ход...")
            try:
                engine_move = self.engine.make_move()  # Без аргументов!
                if engine_move:
                    move_history.append(f"Движок: {engine_move}")
                    print(f"Движок: {engine_move}")
                    self.comment_on_move(engine_move)
                else:
                    print("Движок не смог сделать первый ход")
                    return
            except Exception as e:
                print(f"Ошибка движка при первом ходе: {e}")
                return
        while not self.board.is_game_over():
            self.print_board()
            status = self.get_game_status()
            print(f"\nСтатус: {status}")
            
            if self.board.turn == human_color:
                # Ход человека
                move_uci = input("\nВаш ход: ").strip().lower()
                
                if move_uci == 'quit':
                    print("Игра завершена.")
                    break
                elif move_uci == 'moves':
                    self.show_legal_moves()
                    continue
                elif move_uci == 'undo':
                    if len(move_history) >= 2:
                        # Отменяем последние два хода (свой и движка)
                        self.board.pop()
                        self.board.pop()
                        move_history = move_history[:-2]
                        print("Отменены последние два хода")
                        continue
                    else:
                        print("Нельзя отменить ход")
                        continue
                
                try:
                    engine_response = self.engine.make_move(move_uci)
                    move_history.append(f"Человек: {move_uci}")
                    print(f"Ваш ход засчитан: {move_uci}")
                    
                    if engine_response is None:
                        print("Игра окончена!")
                        break
                        
                except ValueError as e:
                    print(f"Произошел неверный ход: {e}")
                    print("Попробуйте снова или введите 'moves' чтобы увидеть возможные ходы")
            
            else:
                # Ход движка
                print("\n Движок думает...")
                try:
                    engine_move = self.engine.make_move()  
                    
                    if engine_move:
                        move_history.append(f"Движок: {engine_move}")
                        print(f"Движок: {engine_move}")
                        
                        self.comment_on_move(engine_move)
                    else:
                        print("Движок не смог найти ход")
                        break
                        
                except Exception as e:
                    print(f"Ошибка движка: {e}")
                    break
        
        # Конец игры
        self.print_final_result(move_history)
    
    def show_legal_moves(self):
        """Показывает все легальные ходы"""
        legal_moves = list(self.board.legal_moves)
        print(f"\nВозможные ходы ({len(legal_moves)}):")
        
        # Группируем ходы по фигурам
        moves_by_piece = {}
        for move in legal_moves:
            piece = self.board.piece_at(move.from_square)
            if piece:
                piece_name = self.get_piece_name(piece)
                if piece_name not in moves_by_piece:
                    moves_by_piece[piece_name] = []
                moves_by_piece[piece_name].append(move.uci())
        
        # Выводим ходы по группам
        for piece, moves in moves_by_piece.items():
            print(f"  {piece}: {', '.join(moves[:10])}" + ("..." if len(moves) > 10 else ""))
    
    def get_piece_name(self, piece):
        """Возвращает русское название фигуры"""
        names = {
            'P': 'Пешка', 'N': 'Конь', 'B': 'Слон', 
            'R': 'Ладья', 'Q': 'Ферзь', 'K': 'Король',
            'p': 'Пешка', 'n': 'Конь', 'b': 'Слон', 
            'r': 'Ладья', 'q': 'Ферзь', 'k': 'Король'
        }
        return names.get(piece.symbol(), 'Фигура')
    
    def comment_on_move(self, move_uci):
        """Простые комментарии к ходам движка"""
        move = chess.Move.from_uci(move_uci)
        piece = self.board.piece_at(move.to_square)
        
        if piece:
            piece_name = self.get_piece_name(piece)
            
            # Проверяем специальные ходы
            if self.board.is_capture(move):
                captured_piece = self.board.piece_at(move.to_square)
                if captured_piece:
                    captured_name = self.get_piece_name(captured_piece)
                    print(f"   → Взятие {captured_name}")
            
            elif move_uci in ['e1g1', 'e1c1', 'e8g8', 'e8c8']:
                print("   → Рокировка")
            
            elif len(move_uci) == 5 and move_uci[-1] in 'qnrb':
                promo_piece = move_uci[-1]
                promo_names = {'q': 'ферзя', 'r': 'ладыо', 'b': 'слона', 'n': 'коня'}
                print(f"   → Превращение в {promo_names.get(promo_piece, 'фигуру')}")
    
    def print_final_result(self, move_history):
        print("Дорогой пользователь, игра завершена")
        
        result = self.get_game_status()
        print(f"Результат: {result}")
        
        print(f"\nИстория ходов ({len(move_history)}):")
        for i, move in enumerate(move_history, 1):
            print(f"{i:2d}. {move}")
        
        print(f"\nФинальная позиция (FEN): {self.board.fen()}")

def main():
    try:
        print("Дорогой пользователь, происходит загрузка шахматного движка, просим подождать немного")
        game = ChessGame()
        
        # Выбор цвета
        print("\nДорогой пользователь, предлагаем Вам выбрать цвет первым:")
        print("Белые - это означает, что именно Вы будете ходить первым)")
        print("Черные - это означает, что Ваш противник будет ходить первым)")
        
        choice = input("Дорогой пользователь, выберите и введите кодовое слово Белые или Черные через е: ").strip()
        human_color = chess.WHITE if choice == "Белые" else chess.BLACK
        # запуск игры
        game.play_human_vs_engine(human_color)
        
    except FileNotFoundError as e:
        print(f"Ошибка: Не найдены файлы модели. Проверьте пути: {e}")
    except Exception as e:
        print(f"Произошла ошибка: {e}")

if __name__ == "__main__":
    main()
