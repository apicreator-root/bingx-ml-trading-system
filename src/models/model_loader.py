import pickle
import joblib
from pathlib import Path
import logging
import warnings

logger = logging.getLogger(__name__)

class ModelLoader:
    def __init__(self, models_dir="models/saved_models"):
        self.models_dir = Path(models_dir)
        self.models = {}
        self.load_all_models()
    
    def load_all_models(self):
        """Загружает все сохраненные модели с обработкой разных форматов"""
        try:
            # Пробуем загрузить модели разными способами
            self.models['lasso'] = self._load_model_flexible('final_lasso_model.pkl')
            self.models['ensemble'] = self._load_model_flexible('improved_ensemble_model.pkl')
            self.models['lasso_optimized'] = self._load_model_flexible('improved_lasso_optimized.pkl')
            self.models['ridge'] = self._load_model_flexible('improved_ridge_optimized.pkl')
            
            # Вспомогательные объекты
            self.models['scaler'] = self._load_model_flexible('improved_scaler.pkl')
            self.models['feature_names'] = self._load_model_flexible('improved_feature_names.pkl')
            
            loaded_count = len([m for m in self.models.values() if m is not None])
            logger.info(f"✅ Успешно загружено {loaded_count}/{len(self.models)} моделей")
            
        except Exception as e:
            logger.error(f"❌ Ошибка загрузки моделей: {e}")
    
    def _load_model_flexible(self, filename):
        """Пытается загрузить модель разными способами"""
        filepath = self.models_dir / filename
        if not filepath.exists():
            logger.warning(f"Файл модели не найден: {filepath}")
            return None
        
        methods = [
            self._load_with_joblib,
            self._load_with_pickle_latin1,
            self._load_with_pickle_bytes,
            self._load_with_pickle_default
        ]
        
        for method in methods:
            try:
                result = method(filepath)
                if result is not None:
                    logger.info(f"✅ {filename} загружен с {method.__name__}")
                    return result
            except Exception as e:
                logger.debug(f"❌ {method.__name__} не смог загрузить {filename}: {e}")
                continue
        
        logger.error(f"❌ Не удалось загрузить {filename} ни одним методом")
        return None
    
    def _load_with_joblib(self, filepath):
        """Загрузка с помощью joblib"""
        try:
            return joblib.load(filepath)
        except:
            return None
    
    def _load_with_pickle_latin1(self, filepath):
        """Загрузка с pickle и кодировкой latin1"""
        try:
            with open(filepath, 'rb') as f:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return pickle.load(f, encoding='latin1')
        except:
            return None
    
    def _load_with_pickle_bytes(self, filepath):
        """Загрузка с pickle и кодировкой bytes"""
        try:
            with open(filepath, 'rb') as f:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return pickle.load(f, encoding='bytes')
        except:
            return None
    
    def _load_with_pickle_default(self, filepath):
        """Загрузка с pickle по умолчанию"""
        try:
            with open(filepath, 'rb') as f:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return pickle.load(f)
        except:
            return None
    
    def get_model(self, model_name):
        """Возвращает модель по имени"""
        return self.models.get(model_name)
    
    def get_available_models(self):
        """Возвращает список доступных моделей"""
        return [name for name in self.models.keys() 
                if name not in ['scaler', 'feature_names'] 
                and self.models[name] is not None]

    def is_ready_for_prediction(self):
        """Проверяет, готовы ли модели для предсказаний"""
        has_models = any(self.models.get(name) is not None 
                        for name in ['lasso', 'ensemble', 'lasso_optimized', 'ridge'])
        has_scaler = self.models.get('scaler') is not None
        has_feature_names = self.models.get('feature_names') is not None
        
        return has_models and has_scaler and has_feature_names