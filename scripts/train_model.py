# main_retrain_enhanced.py
import sys
import os
import pandas as pd
import numpy as np
import logging
import argparse
from datetime import datetime, timedelta
from typing import Dict, Any

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def setup_logging(log_level="INFO"):
    """Настройка логирования без эмодзи для Windows"""
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Создаем кастомный фильтр для удаления эмодзи
    class NoEmojiFilter(logging.Filter):
        def filter(self, record):
            # Удаляем эмодзи из сообщений
            if hasattr(record, 'msg'):
                record.msg = remove_emojis(record.msg)
            return True
    
    def remove_emojis(text):
        """Удаляет эмодзи из текста"""
        if isinstance(text, str):
            # Простой способ - удаляем не-ASCII символы или заменяем на текст
            import re
            # Удаляем эмодзи
            text = re.sub(r'[^\x00-\x7F]+', '', text)
            # Заменяем популярные эмодзи на текст
            replacements = {
                '🚀': '[LAUNCH]',
                '📥': '[DATA]', 
                '🔧': '[FEATURES]',
                '🤖': '[MODELS]',
                '💾': '[SAVE]',
                '📊': '[RESULTS]',
                '🎯': '[TARGET]',
                '🏆': '[WINNER]',
                '📈': '[CHART]',
                '💰': '[PRICE]',
                '📦': '[BATCH]',
                '🔍': '[SEARCH]',
                '✅': '[OK]',
                '❌': '[ERROR]',
                '⚠️': '[WARN]',
                '🎉': '[SUCCESS]',
                '💥': '[FAIL]'
            }
            for emoji, replacement in replacements.items():
                text = text.replace(emoji, replacement)
        return text
    
    logging.basicConfig(
        level=getattr(logging, log_level),
        format=log_format,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(f'training_{datetime.now().strftime("%Y%m%d_%H%M")}.log')
        ]
    )
    
    # Добавляем фильтр ко всем логгерам
    for handler in logging.root.handlers:
        handler.addFilter(NoEmojiFilter())

def parse_arguments():
    """Парсинг аргументов командной строки с Bayesian Optimization"""
    parser = argparse.ArgumentParser(description='ML Pipeline Retraining with Bayesian Optimization')
    parser.add_argument('--days', type=int, default=90, help='Days of data to use')
    parser.add_argument('--horizon', type=int, default=1, help='Prediction horizon (hours)')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test set size')
    parser.add_argument('--log-level', default='INFO', help='Logging level')
    parser.add_argument('--force-collect', action='store_true', help='Force data collection')
    parser.add_argument('--no-emoji', action='store_true', help='Disable emojis in output')
    parser.add_argument('--modern-only', action='store_true', help='Train only modern models')
    parser.add_argument('--standard-only', action='store_true', help='Train only standard models')
    parser.add_argument('--bayesian-optimize', action='store_true', help='Use Bayesian Optimization for hyperparameter tuning')
    parser.add_argument('--optuna-trials', type=int, default=30, help='Number of Optuna trials for Bayesian Optimization')
    
    return parser.parse_args()

def validate_data_quality(data: pd.DataFrame) -> bool:
    """Проверка качества данных перед обучением"""
    if data.empty:
        logging.error("Empty dataset")
        return False
    
    # Проверяем наличие основных колонок
    required_cols = ['open', 'high', 'low', 'close', 'volume']
    missing_cols = [col for col in required_cols if col not in data.columns]
    if missing_cols:
        logging.error(f"Missing required columns: {missing_cols}")
        return False
    
    # Проверяем на наличие NaN
    nan_count = data[required_cols].isna().sum().sum()
    if nan_count > len(data) * 0.1:  # Более 10% NaN
        logging.warning(f"High NaN count: {nan_count}")
    
    # Проверяем на нулевые значения
    zero_count = (data[required_cols] == 0).sum().sum()
    if zero_count > 0:
        logging.warning(f"Zero values found: {zero_count}")
    
    return True

def train_with_modern_models(features: pd.DataFrame, args) -> Dict[str, Any]:
    """Обучение с современными ML моделями с поддержкой Bayesian Optimization"""
    try:
        from training.model_trainer_simple_modern import SimpleModernTrainer
        
        logger = logging.getLogger(__name__)
        logger.info("Запуск современных моделей...")
        
        trainer = SimpleModernTrainer()
        
        # Подготовка данных
        X, y = trainer.prepare_data_advanced(
            features, 
            prediction_horizon=args.horizon,
            n_features=50
        )
        
        logger.info(f"Данные для современных моделей: X{X.shape}, y{y.shape}")
        
        if len(X) < 100:
            logger.error("Слишком мало данных для обучения")
            return {}
        
        # Bayesian Optimization если включено
        optimized_models = {}
        if args.bayesian_optimize:
            logger.info(f"Активирована Bayesian Optimization с {args.optuna_trials} trials")
            try:
                from training.bayesian_tuner import BayesianHyperparameterTuner
                tuner = BayesianHyperparameterTuner(n_iter=args.optuna_trials)
                
                # Оптимизируем ключевые модели
                logger.info("Оптимизация LightGBM с Bayesian Optimization...")
                optimized_lgbm = tuner.optimize_lightgbm(X, y)
                if optimized_lgbm:
                    optimized_models['lgbm_bayesian'] = optimized_lgbm
                    logger.info("LightGBM оптимизирован успешно")
                
                logger.info("Оптимизация XGBoost с Bayesian Optimization...")
                optimized_xgb = tuner.optimize_xgboost(X, y)
                if optimized_xgb:
                    optimized_models['xgb_bayesian'] = optimized_xgb
                    logger.info("XGBoost оптимизирован успешно")
                    
                logger.info("Оптимизация Random Forest с Bayesian Optimization...")
                optimized_rf = tuner.optimize_random_forest(X, y)
                if optimized_rf:
                    optimized_models['rf_bayesian'] = optimized_rf
                    logger.info("Random Forest оптимизирован успешно")
                    
            except Exception as e:
                logger.warning(f"Bayesian Optimization не удалась: {e}. Продолжаем со стандартными моделями.")
        
        # Обучение моделей
        if optimized_models:
            logger.info("Обучение с Bayesian-оптимизированными моделями...")
            modern_result = trainer.train_modern_models_with_optimized(
                X, y, 
                optimized_models=optimized_models,
                test_size=args.test_size
            )
        else:
            logger.info("Обучение стандартных современных моделей...")
            modern_result = trainer.train_modern_models(X, y, test_size=args.test_size)
        
        if not modern_result.get('models'):
            logger.error("Не удалось обучить современные модели")
            return {}
        
        # Сохранение моделей
        version = f"modern_{datetime.now().strftime('%Y%m%d_%H%M')}"
        if args.bayesian_optimize:
            version += "_bayesian"
            
        models_dir = trainer.save_models_advanced(modern_result, version)
        
        # Детальный отчет
        generate_modern_report(modern_result, models_dir, args)
        
        return modern_result
        
    except Exception as e:
        logger.error(f"Ошибка обучения современных моделей: {e}")
        return {}

def generate_modern_report(training_result, models_dir, args):
    """Генерация отчета по современным моделям"""
    metrics = training_result['metrics']
    best_models = training_result.get('best_models', {})
    
    print("\n" + "="*70)
    print("ОТЧЕТ ПО СОВРЕМЕННЫМ ML МОДЕЛЯМ")
    if args.bayesian_optimize:
        print("С BAYESIAN OPTIMIZATION")
    print("="*70)
    
    print(f"\nЛУЧШИЕ МОДЕЛИ:")
    for criteria, best_info in best_models.items():
        model_name = best_info['name']
        model_metrics = best_info['metrics']
        print(f"  {criteria.upper():<15} {model_name:<25} R²={model_metrics['r2']:.4f}, "
              f"Direction={model_metrics['direction_accuracy']:.4f}")
    
    print(f"\nДЕТАЛЬНЫЕ МЕТРИКИ ВСЕХ МОДЕЛЕЙ:")
    print("  МОДЕЛЬ                      R²      Direction  MAE       ")
    print("  " + "-"*55)
    
    for model_name, model_metrics in sorted(metrics.items(), key=lambda x: x[1]['r2'], reverse=True):
        print(f"  {model_name:<25} {model_metrics['r2']:.4f}   {model_metrics['direction_accuracy']:.4f}    "
              f"{model_metrics['mae']:.2f}")
    
    print(f"\nТОП-5 ВАЖНЫХ ПРИЗНАКОВ (по лучшей модели):")
    if best_models.get('best_r2'):
        best_model_name = best_models['best_r2']['name']
        if best_model_name in metrics and 'feature_importance' in metrics[best_model_name]:
            top_features = list(metrics[best_model_name]['feature_importance'].items())[:5]
            for i, (feature, importance) in enumerate(top_features, 1):
                print(f"  {i}. {feature}: {importance:.4f}")
        else:
            print("  Информация о важности признаков недоступна")
    
    print(f"\nИНФОРМАЦИЯ О СОХРАНЕНИИ:")
    print(f"  Папка: {models_dir}")
    print(f"  Всего моделей: {len(metrics)}")
    print(f"  Признаков: {len(training_result['feature_names'])}")
    if args.bayesian_optimize:
        print(f"  Bayesian Optimization: ДА (trials: {args.optuna_trials})")

def generate_detailed_report(training_result, models_dir, args):
    """Генерация детального отчета без эмодзи"""
    metrics = training_result['metrics']
    
    print("\n" + "="*60)
    print("ДЕТАЛЬНЫЙ ОТЧЕТ О ПЕРЕОБУЧЕНИИ")
    print("="*60)
    
    # Лучшие модели по разным метрикам
    best_r2 = max(metrics.items(), key=lambda x: x[1]['r2'])
    best_direction = max(metrics.items(), key=lambda x: x[1]['direction_accuracy'])
    best_mae = min(metrics.items(), key=lambda x: x[1]['mae'])
    
    print(f"\nЛУЧШИЕ МОДЕЛИ:")
    print(f"  R²:           {best_r2[0]:<20} ({best_r2[1]['r2']:.4f})")
    print(f"  Направление:  {best_direction[0]:<20} ({best_direction[1]['direction_accuracy']:.4f})")
    print(f"  MAE:          {best_mae[0]:<20} ({best_mae[1]['mae']:.2f})")
    
    print(f"\nДЕТАЛЬНЫЕ МЕТРИКИ:")
    for model_name, model_metrics in metrics.items():
        print(f"  {model_name.upper():<25}")
        print(f"    R²: {model_metrics['r2']:.4f} | "
              f"Direction: {model_metrics['direction_accuracy']:.4f} | "
              f"MAE: {model_metrics['mae']:.6f} | "
              f"MSE: {model_metrics['mse']:.6f}")
        
        # Важные признаки
        if model_metrics.get('feature_importance'):
            top_features = list(model_metrics['feature_importance'].items())[:3]
            print(f"    Top features: {[f[0] for f in top_features]}")
    
    print(f"\nИНФОРМАЦИЯ О СОХРАНЕНИИ:")
    print(f"  Папка: {models_dir}")
    print(f"  Моделей: {len(training_result['models'])}")
    print(f"  Признаков: {len(training_result['feature_names'])}")
    
    print(f"\nКОНФИГУРАЦИЯ:")
    print(f"  Данные: {args.days} дней")
    print(f"  Horizon: {args.horizon} часов")
    print(f"  Test size: {args.test_size}")
    if args.bayesian_optimize:
        print(f"  Bayesian Optimization: ДА")

def main():
    """Расширенная главная функция с поддержкой Bayesian Optimization"""
    args = parse_arguments()
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    logger.info("ENHANCED ML PIPELINE WITH BAYESIAN OPTIMIZATION STARTED")
    logger.info(f"Configuration: {vars(args)}")
    
    try:
        # 0. Проверка и сбор данных
        logger.info("Step 0: Data collection")
        from api.bingx_client import BingXDataCollector
        client = BingXDataCollector()
        
        stats = client.get_database_stats()
        logger.info(f"Database stats: {stats}")
        
        if args.force_collect or stats['total_records'] == 0:
            logger.info("Forcing data collection...")
            if not client.get_3months_data():
                logger.error("Data collection failed")
                return False
        
        # 1. Загрузка данных
        logger.info("Step 1: Data loading")
        data = client.get_data_from_db(days=args.days)
        
        if not validate_data_quality(data):
            logger.error("Data quality validation failed")
            return False
        
        logger.info(f"Data loaded: {len(data)} records, date range: {data.index.min()} to {data.index.max()}")
        
        # 2. Создание признаков
        logger.info("Step 2: Feature engineering")
        from processing.feature_engineer import FeatureEngineer
        engineer = FeatureEngineer()
        features = engineer.create_features(data)
        
        logger.info(f"Features created: {features.shape}")
        
        standard_success = False
        modern_success = False
        
        # 3. Обучение ОБЫЧНЫХ моделей (если не отключено)
        if not args.modern_only:
            logger.info("Step 3: Standard Model Training")
            from training.model_trainer import ModelTrainer
            standard_trainer = ModelTrainer()
            
            X_standard, y_standard = standard_trainer.prepare_data(features, prediction_horizon=args.horizon)
            logger.info(f"Standard training data: X{X_standard.shape}, y{y_standard.shape}")
            
            if len(X_standard) >= 100:
                standard_result = standard_trainer.train_models(X_standard, y_standard)
                if standard_result.get('models'):
                    version = f"standard_{datetime.now().strftime('%Y%m%d_%H%M')}"
                    models_dir = standard_trainer.save_models(standard_result, version)
                    generate_detailed_report(standard_result, models_dir, args)
                    standard_success = True
                    logger.info("Standard models training completed successfully")
                else:
                    logger.error("Standard models training failed")
            else:
                logger.warning("Недостаточно данных для стандартного обучения")
        else:
            logger.info("Skipping standard models training (--modern-only flag)")
    
        # 4. Обучение СОВРЕМЕННЫХ моделей (если не отключено)
        if not args.standard_only:
            logger.info("Step 4: Modern ML Models Training")
            modern_result = train_with_modern_models(features, args)
            if modern_result.get('models'):
                modern_success = True
                logger.info("Modern models training completed successfully")
            else:
                logger.error("Modern models training failed")
        else:
            logger.info("Skipping modern models training (--standard-only flag)")
        
        # Итоговый отчет
        logger.info("FINAL TRAINING SUMMARY")
        logger.info(f"Standard models: {'SUCCESS' if standard_success else 'FAILED'}")
        logger.info(f"Modern models: {'SUCCESS' if modern_success else 'FAILED'}")
        if args.bayesian_optimize:
            logger.info(f"Bayesian Optimization: ENABLED ({args.optuna_trials} trials)")
        
        return standard_success or modern_success
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        return False

if __name__ == "__main__":
    success = main()
    
    if success:
        print("\nПАЙПЛАЙН УСПЕШНО ЗАВЕРШЕН!")
        print("Все модели готовы к использованию в продакшене!")
    else:
        print("\nПАЙПЛАЙН ЗАВЕРШИЛСЯ С ОШИБКАМИ")
        sys.exit(1)