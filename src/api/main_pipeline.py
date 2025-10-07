import logging
import sys
import os
import pandas as pd
import numpy as np

# Настраиваем пути импорта
current_dir = os.path.dirname(os.path.abspath(__file__))
modules_dir = os.path.join(current_dir, 'modules')
sys.path.insert(0, modules_dir)

try:
    from api.bingx_client import BingXDataCollector
    from processing.data_cleaner import DataCleaner
    from processing.feature_engineer import FeatureEngineer
    print("✅ Все модули успешно импортированы")
except ImportError as e:
    print(f"❌ Ошибка импорта: {e}")
    sys.exit(1)

# Импорты моделей с обработкой ошибок
try:
    from models.model_loader import ModelLoader
    from models.predictor import PricePredictor
    MODELS_AVAILABLE = True
    print("✅ ML модели доступны")
except ImportError as e:
    print(f"⚠️ ML модели недоступны: {e}")
    MODELS_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    try:
        # 1. Сбор данных
        logger.info("Сбор данных с BingX API...")
        client = BingXDataCollector()
        raw_data = client.get_klines("ETH-USDT", "1h", limit=100)
        
        if raw_data.empty:
            logger.warning("Данные от API пустые, используем тестовые данные")
            # Создаем тестовые данные
            dates = pd.date_range(end=pd.Timestamp.now(), periods=100, freq='1h')
            raw_data = pd.DataFrame({
                'open': np.random.uniform(3000, 4000, 100),
                'high': np.random.uniform(4000, 4500, 100),
                'low': np.random.uniform(2500, 3000, 100),
                'close': np.random.uniform(3000, 4000, 100),
                'volume': np.random.uniform(1000, 10000, 100)
            }, index=dates)
        
        # 2. Очистка данных
        logger.info("Очистка данных...")
        cleaner = DataCleaner()
        cleaned_data = cleaner.clean_data(raw_data)
        
        # 3. Создание признаков
        logger.info("Создание признаков...")
        engineer = FeatureEngineer()
        features = engineer.create_features(cleaned_data)

        # Проверяем, что у нас есть данные для предсказания
        if features.empty:
            logger.error("❌ Нет данных для предсказания после создания признаков")
            return

        logger.info(f"✅ Создано признаков: {len(features.columns)}")
        logger.info(f"✅ Доступно строк для предсказания: {len(features)}")

        # Берем последнюю строку для предсказания
        if len(features) > 0:
            latest_features = features.tail(1)
            logger.info(f"✅ Используем последнюю строку с индексом: {latest_features.index[0]}")
        else:
            logger.error("❌ Нет строк для предсказания")
            return
        
        # 4. ML Предсказание (если модели доступны)
        if MODELS_AVAILABLE:
            logger.info("Загрузка моделей и предсказание...")
            try:
                model_loader = ModelLoader()
                predictor = PricePredictor(model_loader)
                
                if predictor.can_predict():
                    # Предсказание основной моделью
                    prediction = predictor.predict(latest_features, model_type='ensemble')
                    
                    logger.info(f"Предсказание: {prediction}")
                    
                    # Сравнение всех моделей
                    all_predictions = predictor.predict_all_models(latest_features)
                    for model_name, result in all_predictions.items():
                        logger.info(f"{model_name}: {result['prediction']} (уверенность: {result['confidence']:.2f})")
                else:
                    logger.info("Модели не готовы для предсказаний")
                
            except Exception as e:
                logger.error(f"Ошибка в ML блоке: {e}")
                logger.info("Продолжаем без ML предсказаний")
        
        # Если ML недоступно, возвращаем только фичи
        logger.info("✅ Пайплайн завершен")
        return {
            'features': features,
            'predictions': all_predictions if MODELS_AVAILABLE else None
        }
        
    except Exception as e:
        logger.error(f"❌ Критическая ошибка в пайплайне: {e}")
        raise

if __name__ == "__main__":
    result = main()
    if result and result['features'] is not None:
        print(f"✅ Успешно создано {len(result['features'])} строк с {len(result['features'].columns)} признаками")