import pandas as pd
import numpy as np
from typing import Dict, Union, List
import logging

logger = logging.getLogger(__name__)

class PricePredictor:
    def __init__(self, model_loader):
        self.model_loader = model_loader
        self.scaler = model_loader.get_model('scaler')
        self.feature_names = model_loader.get_model('feature_names')
        
    def can_predict(self) -> bool:
        """Проверяет, можно ли выполнять предсказания"""
        if not self.model_loader.is_ready_for_prediction():
            logger.warning("❌ Модели не готовы для предсказаний")
            return False
        
        if self.scaler is None:
            logger.warning("❌ Scaler не загружен")
            return False
            
        if self.feature_names is None:
            logger.warning("❌ Feature names не загружены")
            return False
            
        return True
    
    def prepare_features(self, raw_features: pd.DataFrame) -> pd.DataFrame:
        """Подготавливает фичи для предсказания"""
        try:
            if raw_features.empty:
                logger.error("Получен пустой DataFrame для предсказания")
                return pd.DataFrame()
                
            # Создаем копию чтобы избежать предупреждений
            prepared = raw_features.copy()
            
            # Проверяем доступность нужных фичей
            missing_features = set(self.feature_names) - set(prepared.columns)
            extra_features = set(prepared.columns) - set(self.feature_names)
            
            if missing_features:
                logger.warning(f"⚠️ Отсутствуют {len(missing_features)} фичей из {len(self.feature_names)}")
                # Создаем отсутствующие фичи с нулевыми значениями
                for feature in missing_features:
                    prepared[feature] = 0.0
            
            if extra_features:
                logger.warning(f"⚠️ Удаляем {len(extra_features)} лишних фичей")
                # Удаляем лишние фичи
                prepared = prepared.drop(columns=list(extra_features))
            
            # Убедимся, что у нас есть все нужные фичи в правильном порядке
            available_features = [f for f in self.feature_names if f in prepared.columns]
            
            if len(available_features) != len(self.feature_names):
                logger.error(f"❌ Несоответствие фичей: {len(available_features)} vs {len(self.feature_names)}")
                return pd.DataFrame()
            
            # Выбираем только нужные фичи в правильном порядке
            prepared = prepared[available_features]
            
            # Проверяем на наличие NaN и inf
            if prepared.isnull().any().any():
                logger.warning("⚠️ Обнаружены NaN значения, заполняем нулями")
                prepared = prepared.fillna(0)
            
            if np.isinf(prepared.values).any():
                logger.warning("⚠️ Обнаружены inf значения, заменяем на большие числа")
                prepared = prepared.replace([np.inf, -np.inf], 1e6)
            
            # Масштабирование
            if self.scaler is not None and not prepared.empty:
                try:
                    # Преобразуем в numpy array для избежания проблем с именами фичей
                    prepared_array = prepared.values
                    prepared_scaled = self.scaler.transform(prepared_array)
                    prepared = pd.DataFrame(
                        prepared_scaled,
                        columns=prepared.columns,
                        index=prepared.index
                    )
                    logger.info(f"✅ Успешно масштабированы {len(prepared)} строк")
                except Exception as e:
                    logger.error(f"❌ Ошибка масштабирования: {e}")
                    # Пробуем без масштабирования
                    logger.info("⚠️ Пробуем предсказание без масштабирования")
            
            return prepared
            
        except Exception as e:
            logger.error(f"❌ Ошибка подготовки фичей: {e}")
            return pd.DataFrame()
    
    def predict(self, features: pd.DataFrame, model_type: str = 'ensemble') -> Dict:
        """Выполняет предсказание используя указанную модель"""
        if not self.can_predict():
            return {
                'model_type': model_type,
                'prediction': None,
                'confidence': 0,
                'timestamp': pd.Timestamp.now(),
                'error': 'Models not ready'
            }
        
        try:
            # Подготовка фичей
            prepared_features = self.prepare_features(features)
            
            if prepared_features.empty:
                return {
                    'model_type': model_type,
                    'prediction': None,
                    'confidence': 0,
                    'timestamp': pd.Timestamp.now(),
                    'error': 'No features after preparation'
                }
            
            # Получение модели
            model = self.model_loader.get_model(model_type)
            if not model:
                raise ValueError(f"Модель {model_type} не найдена")
            
            # Предсказание - используем values чтобы избежать проблем с именами фичей
            prediction = model.predict(prepared_features.values)
            
            return {
                'model_type': model_type,
                'prediction': float(prediction[0]) if len(prediction) == 1 else [float(x) for x in prediction],
                'confidence': self._calculate_confidence(prediction),
                'timestamp': pd.Timestamp.now(),
                'error': None
            }
            
        except Exception as e:
            logger.error(f"❌ Ошибка предсказания: {e}")
            return {
                'model_type': model_type,
                'prediction': None,
                'confidence': 0,
                'timestamp': pd.Timestamp.now(),
                'error': str(e)
            }
    
    def predict_all_models(self, features: pd.DataFrame) -> Dict:
        """Предсказание всеми доступными моделями для сравнения"""
        results = {}
        for model_name in self.model_loader.get_available_models():
            results[model_name] = self.predict(features, model_name)
        return results
    
    def _calculate_confidence(self, prediction):
        """Рассчитывает уверенность предсказания"""
        if prediction is None:
            return 0
            
        if isinstance(prediction, (np.ndarray, list)):
            if len(prediction) > 1:
                std = np.std(prediction)
                mean = np.mean(prediction)
                if mean != 0:
                    return float(max(0, 1.0 - (std / abs(mean))))
        return 0.8  # Базовое значение для одиночных предсказаний