import chess
import chess.pgn
import numpy as np
from tqdm import tqdm
import os
from typing import Tuple, List, Dict

class AdvancedChessDataParser:  #читает и анализирует партии в pgn
    def __init__(self):           # стоимости фигур
        self.piece_values = {
            chess.PAWN: 1,
            chess.ROOK: 5,
            chess.KNIGHT: 3,
            chess.BISHOP: 3,
            chess.QUEEN: 9,
            chess.KING: 0
        }

    def calculate_material_count(self, board: chess.Board) -> int:  #подсчет общего баланса по фигурам на доске
        material = 0
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                material += self.piece_values[piece.piece_type]
        return material

    def get_phase_weight(self, move_number: int, material_count: int) -> float:  #получает вес хода в зависимости от фазы игры
        if move_number < 10:
            return 0.3
        elif material_count > 20:
            return 0.6
        else:
            return 0.9

    def calculate_material_balance(self, board: chess.Board) -> float: #подсчитывает материальный баланс (читай перевес в сторону одного из игроков)
        balance = 0
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                value = self.piece_values[piece.piece_type]
                if piece.color == chess.WHITE:
                    balance += value
                else:
                    balance -= value
        return balance

    def normalize_material_balance(self, balance: float) -> float:   #нормируем баланс игры в диапазон от -1 до 1 
        max_possible = 8 * 1 + 2 * 5 + 2 * 3 + 2 * 3 + 1 * 9
        return np.clip(balance / max_possible, -1.0, 1.0)

    def create_advanced_board_tensor(self, board: chess.Board, move_number: int) -> Tuple[np.ndarray, np.ndarray]: #создает тензор с данными, которые кидаются в движок

        board_tensor = np.zeros((8, 8, 16), dtype=np.float32)  #первые 12 каналов - основная инфа 

        piece_to_channel = {
            chess.PAWN: 0,
            chess.ROOK: 1,
            chess.KNIGHT: 2,
            chess.BISHOP: 3,
            chess.QUEEN: 4,
            chess.KING: 5
        }

        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                row, col = 7 - square // 8, square % 8

                if piece.color == chess.WHITE:
                    channel = piece_to_channel[piece.piece_type]
                    board_tensor[row, col, channel] = 1
                else:
                    channel = piece_to_channel[piece.piece_type] + 6
                    board_tensor[row, col, channel] = 1

        board_tensor[:, :, 12] = 1 if board.turn == chess.WHITE else 0   

        castling_rights = 0
        if board.has_kingside_castling_rights(chess.WHITE):
            castling_rights |= 1
        if board.has_queenside_castling_rights(chess.WHITE):
            castling_rights |= 2
        if board.has_kingside_castling_rights(chess.BLACK):
            castling_rights |= 4
        if board.has_queenside_castling_rights(chess.BLACK):
            castling_rights |= 8
        board_tensor[:, :, 13] = castling_rights / 15.0    # передает информацию о праве на рокировку

        game_progress = min(move_number / 100.0, 1.0)
        board_tensor[:, :, 14] = game_progress         #тут передается прогресс игры в зависимости от хода

        material_balance = self.calculate_material_balance(board)    # подсчитывает матбаланс
        normalized_balance = self.normalize_material_balance(material_balance)   #нормирует баланс 
        board_tensor[:, :, 15] = (normalized_balance + 1) / 2    # передает нормализованный баланс в тензор в 15 канале 

        meta_vector = np.array([
            game_progress,
            move_number / 200.0,
            normalized_balance
        ], dtype=np.float32)

        return board_tensor, meta_vector

    def get_advanced_target(self, final_result: float, move_number: int,       # тут вычисляется итоговое значение для обучения и корректируются цвета игрока
                            material_count: int, board: chess.Board) -> float:

        phase_weight = self.get_phase_weight(move_number, material_count)

        if board.turn == chess.WHITE:
            base_target = final_result
        else:
            base_target = 1.0 - final_result

        advanced_target = final_result * phase_weight + 0.5 * (1 - phase_weight)

        if board.turn == chess.WHITE:
            target = advanced_target
        else:
            target = 1.0 - advanced_target

        return float(np.clip(target, 0.0, 1.0))

    def get_game_result(self, result_str: str) -> float:  
        if result_str == "1-0":
            return 1.0  # победа белых
        elif result_str == "0-1":
            return 0.0  # победа черных
        elif result_str == "1/2-1/2":
            return 0.5
        else:
            return None

    def parse_pgn_file(self, pgn_path: str, max_games: int = None) -> Dict:  #читает файл из партии и находит нужные значения для преобразования в тензоре 

        data = {
            'positions': [],
            'board_tensors': [],
            'meta_vectors': [],
            'moves': [],
            'targets': [],
            'game_info': []
        }
        with open("lichess_db_standard_rated_2013-01.pgn", 'r', encoding='utf-8', errors='ignore') as pgn_file:
            game_count = 0
            with tqdm(desc=f"Processing {os.path.basename(pgn_path)}") as pbar:
                while True:
                    if max_games and game_count >= max_games:
                        break

                    game = chess.pgn.read_game(pgn_file)
                    if game is None:
                        break

                    result = self.get_game_result(game.headers.get("Result", ""))
                    if result is None:
                        continue

                    white_elo = game.headers.get("WhiteElo", "?")
                    black_elo = game.headers.get("BlackElo", "?")
                    event = game.headers.get("Event", "?")

                    board = game.board()
                    move_number = 0

                    for move in game.mainline_moves():
                        fen = board.fen()
                        material_count = self.calculate_material_count(board)
                        board_tensor, meta_vector = self.create_advanced_board_tensor(
                            board, move_number
                        )
                        target = self.get_advanced_target(
                            result, move_number, material_count, board
                        )

                        data['positions'].append(fen)
                        data['board_tensors'].append(board_tensor)
                        data['meta_vectors'].append(meta_vector)
                        data['moves'].append(move.uci())
                        data['targets'].append(target)
                        data['game_info'].append({
                            'game_id': game_count,
                            'white_elo': white_elo,
                            'black_elo': black_elo,
                            'event': event,
                            'move_number': move_number
                        })
                        board.push(move)
                        move_number += 1
                    game_count += 1
                    pbar.update(1)
                    pbar.set_postfix({
                        'games': game_count,
                        'positions': len(data['positions'])
                    })

        print(f"Извлечено {len(data['positions'])} позиций из {game_count} партий")
        return data

    def save_advanced_dataset(self, data: Dict, output_dir: str = "advanced_dataset"): 
        os.makedirs(output_dir, exist_ok=True)

        with open(os.path.join(output_dir, "positions.fen"), "w") as f:
            for fen in data['positions']:
                f.write(fen + "\n")

        with open(os.path.join(output_dir, "moves.txt"), "w") as f:
            for move in data['moves']:
                f.write(move + "\n")

        np.save(os.path.join(output_dir, "board_tensors.npy"),
                np.array(data['board_tensors'], dtype=np.float32))
        np.save(os.path.join(output_dir, "meta_vectors.npy"),
                np.array(data['meta_vectors'], dtype=np.float32))
        np.save(os.path.join(output_dir, "targets.npy"),
                np.array(data['targets'], dtype=np.float32))

        import json
        with open(os.path.join(output_dir, "game_info.json"), "w") as f:
            json.dump(data['game_info'], f, indent=2)


        print(f"Датасет сохранили в {output_dir}")
