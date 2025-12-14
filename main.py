from model_architecture import ChessPositionEvaluation
from data_parser import AdvancedChessDataParser
from training_pipeline import ChessTrainPipeline

def main():
    print('начало обучения')

    pipeline = ChessTrainPipeline()

    print('обработка PGN файлов')
    training_data = pipeline.prepare_training_data_from_multiple_files(
        data_dir='data', #наша папка с PGN файлами
        max_games_per_file=500, #максимум партий из каждого файла
        max_total_games=5000 #общий максимум партий
    )

    if training_data is None:
        print('не удалось подготовить данные')
        return
    
    print('Обучаем')
    history = pipeline.train_model(training_data, epochs=5)

    print('Сохраняем')
    pipeline.save_trained_model()

    print('Тестируем')
    pipeline.evaluate_model()

    print('Модель готова')

main()