# training/model_trainer.py
import pandas as pd
import numpy as np
import pickle
import sys
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import logging
from datetime import datetime
from typing import Dict, Tuple, Any
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)

class ModelTrainer:
    """Класс для переобучения ML моделей на новых данных"""
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)
        self.scaler = StandardScaler()
        self.feature_names = []
        
    def clean_and_validate_data(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Очищает и проверяет данные перед обучением
        """
        try:
            print("Очистка и проверка данных...")
            
            # Создаем копии
            X_clean = X.copy()
            y_clean = y.copy()
            
            # Удаляем ID-подобные колонки
            id_like_columns = [col for col in X_clean.columns if 'id' in col.lower()]
            if id_like_columns:
                print(f"   Удаляем ID-подобные колонки: {id_like_columns}")
                X_clean = X_clean.drop(columns=id_like_columns)
            
            # Убеждаемся, что все колонки числовые
            numeric_columns = []
            for col in X_clean.columns:
                if X_clean[col].dtype in ['object', 'string', 'datetime64[ns]']:
                    print(f"   Удаляем нечисловую колонку: {col}")
                    continue
                try:
                    # Пробуем конвертировать в числовой тип
                    X_clean[col] = pd.to_numeric(X_clean[col], errors='coerce')
                    numeric_columns.append(col)
                except:
                    print(f"   Не удалось конвертировать колонку {col}, удаляем")
                    continue
            
            # Оставляем только числовые колонки
            X_clean = X_clean[numeric_columns]
            
            # Заменяем бесконечные значения на NaN
            X_clean = X_clean.replace([np.inf, -np.inf], np.nan)
            
            # Удаляем строки с NaN в X и соответствующие значения в y
            valid_indices = X_clean.notna().all(axis=1)
            X_clean = X_clean[valid_indices]
            y_clean = y_clean[valid_indices]
            
            # Убеждаемся, что y тоже числовой
            y_clean = pd.to_numeric(y_clean, errors='coerce')
            valid_y_indices = y_clean.notna()
            X_clean = X_clean[valid_y_indices]
            y_clean = y_clean[valid_y_indices]
            
            print(f"   После очистки: X {X_clean.shape}, y {y_clean.shape}")
            print(f"   Числовых колонок: {len(numeric_columns)}")
            
            return X_clean, y_clean
            
        except Exception as e:
            print(f"Ошибка очистки данных: {e}")
            return X, y
    
    def prepare_data(self, features_df: pd.DataFrame, target_col: str = 'close', 
                    prediction_horizon: int = 1) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Подготавливает данные для обучения
        """
        try:
            print("Подготовка данных для обучения...")
            
            # Создаем целевую переменную (цена через prediction_horizon часов)
            features_df = features_df.copy()
            features_df['target'] = features_df[target_col].shift(-prediction_horizon)
            
            # Удаляем последние prediction_horizon строк (у них нет target)
            features_df = features_df.iloc[:-prediction_horizon]
            
            # Удаляем строки с NaN
            features_df = features_df.dropna()
            
            # Отделяем признаки от целевой переменной
            # Исключаем нечисловые колонки и целевую переменную
            exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'target']
            
            # Добавляем все нечисловые колонки в исключения
            numeric_cols = features_df.select_dtypes(include=[np.number]).columns
            feature_cols = [col for col in numeric_cols if col not in exclude_cols]
            
            X = features_df[feature_cols]
            y = features_df['target']
            
            self.feature_names = feature_cols
            print(f"   Подготовлено данных: X {X.shape}, y {y.shape}")
            print(f"   Количество числовых признаков: {len(feature_cols)}")
            
            # Очищаем и проверяем данные
            X, y = self.clean_and_validate_data(X, y)
            
            return X, y
            
        except Exception as e:
            print(f"Ошибка подготовки данных: {e}")
            raise
    
    def train_models(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Обучает несколько ML моделей с УЛУЧШЕННЫМ расчетом направления
        """
        try:
            print("Начало обучения моделей...")
            
            if len(X) < 100:
                print("Слишком мало данных для обучения")
                return {}
            
            # Разделяем данные на train/test
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, shuffle=False, random_state=42
            )
            
            print(f"   Разделение данных: train {X_train.shape}, test {X_test.shape}")
            
            models = {
                'lasso': Lasso(alpha=0.001, random_state=42, max_iter=10000),
                'ridge': Ridge(alpha=0.01, random_state=42, max_iter=10000),
                'lasso_optimized': Lasso(alpha=0.0005, random_state=42, max_iter=10000),
                'ensemble': RandomForestRegressor(
                    n_estimators=100,
                    max_depth=10,
                    min_samples_split=5,
                    random_state=42,
                    n_jobs=-1
                )
            }
            
            trained_models = {}
            metrics = {}
            
            for name, model in models.items():
                print(f"   Обучение модели: {name}")
                
                try:
                    if name == 'ensemble':
                        # Для RandomForest используем оригинальные данные
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)
                    else:
                        # Для линейных моделей масштабируем данные
                        scaler = StandardScaler()
                        X_train_scaled = scaler.fit_transform(X_train)
                        X_test_scaled = scaler.transform(X_test)
                        
                        model.fit(X_train_scaled, y_train)
                        y_pred = model.predict(X_test_scaled)
                    
                    # Вычисляем метрики
                    mse = mean_squared_error(y_test, y_pred)
                    mae = mean_absolute_error(y_test, y_pred)
                    r2 = r2_score(y_test, y_pred)
                    
                    # УЛУЧШЕННЫЙ расчет точности предсказания направления
                    direction_accuracy = self._calculate_direction_accuracy_improved(y_test.values, y_pred)
                    
                    metrics[name] = {
                        'mse': mse,
                        'mae': mae, 
                        'r2': r2,
                        'direction_accuracy': direction_accuracy,
                        'feature_importance': self._get_feature_importance(model, name, X_train)
                    }
                    
                    trained_models[name] = model
                    
                    print(f"   {name}: R²={r2:.4f}, Direction={direction_accuracy:.4f}")
                    
                except Exception as e:
                    print(f"   Ошибка обучения {name}: {e}")
                    continue
            
            return {
                'models': trained_models,
                'metrics': metrics,
                'feature_names': self.feature_names,
                'data_shape': {
                    'X_train': X_train.shape,
                    'X_test': X_test.shape,
                    'y_train': y_train.shape,
                    'y_test': y_test.shape
                }
            }
            
        except Exception as e:
            print(f"Ошибка обучения моделей: {e}")
            raise

    def _calculate_direction_accuracy_improved(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """УЛУЧШЕННЫЙ расчет точности направления движения цены"""
        try:
            if len(y_true) < 2:
                return 0.0
                
            # Используем абсолютные направления (рост/падение от предыдущего значения)
            true_directions = (y_true[1:] > y_true[:-1]).astype(int)
            pred_directions = (y_pred[1:] > y_pred[:-1]).astype(int)
            
            # Считаем точность
            accuracy = np.mean(true_directions == pred_directions)
            
            return float(accuracy)
            
        except Exception as e:
            print(f"Ошибка улучшенного расчета направления: {e}")
            return 0.0

    def save_models(self, training_result: Dict[str, Any], version: str = None):
        """Сохраняет обученные модели и метаданные"""
        try:
            if version is None:
                version = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            models_dir = os.path.join(self.models_dir, version)
            os.makedirs(models_dir, exist_ok=True)
            
            # Сохраняем модели
            for name, model in training_result['models'].items():
                model_path = os.path.join(models_dir, f'{name}.pkl')
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
                print(f"Сохранена модель: {model_path}")
            
            # Сохраняем feature names
            features_path = os.path.join(models_dir, 'feature_names.pkl')
            with open(features_path, 'wb') as f:
                pickle.dump(self.feature_names, f)
            
            # Сохраняем метрики
            metrics_path = os.path.join(models_dir, 'training_metrics.json')
            with open(metrics_path, 'w') as f:
                metrics_serializable = {}
                for model_name, model_metrics in training_result['metrics'].items():
                    metrics_serializable[model_name] = {
                        k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                        for k, v in model_metrics.items()
                    }
                json.dump(metrics_serializable, f, indent=2)
            
            # Сохраняем информацию о данных
            info_path = os.path.join(models_dir, 'training_info.json')
            with open(info_path, 'w') as f:
                training_info = {
                    'version': version,
                    'training_date': datetime.now().isoformat(),
                    'feature_count': len(self.feature_names),
                    'data_shape': training_result['data_shape'],
                    'models_trained': list(training_result['models'].keys())
                }
                json.dump(training_info, f, indent=2)
            
            print(f"Все модели сохранены в: {models_dir}")
            
            return models_dir
            
        except Exception as e:
            print(f"Ошибка сохранения моделей: {e}")
            raise
    
    def _get_feature_importance(self, model, model_name: str, X_train: pd.DataFrame) -> Dict[str, float]:
        """Получает важность признаков для модели"""
        try:
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
            elif hasattr(model, 'coef_'):
                importances = np.abs(model.coef_)
            else:
                return {}
            
            feature_importance = dict(zip(self.feature_names, importances))
            sorted_importance = dict(sorted(feature_importance.items(), 
                                          key=lambda x: x[1], reverse=True)[:10])
            
            return sorted_importance
            
        except Exception as e:
            print(f"Не удалось получить важность признаков для {model_name}: {e}")
            return {}

# Функция для тестирования
def test_model_trainer():
    """Тестирует класс ModelTrainer"""
    try:
        # Создаем тестовые данные
        dates = pd.date_range(end=pd.Timestamp.now(), periods=200, freq='1h')
        test_data = pd.DataFrame({
            'open': np.cumsum(np.random.randn(200)) + 3000,
            'high': np.cumsum(np.random.randn(200)) + 3500,
            'low': np.cumsum(np.random.randn(200)) + 2500,
            'close': np.cumsum(np.random.randn(200)) + 3200,
            'volume': np.random.uniform(1000, 10000, 200)
        }, index=dates)
        
        from processing.feature_engineer import FeatureEngineer
        engineer = FeatureEngineer()
        features = engineer.create_features(test_data)
        
        trainer = ModelTrainer()
        X, y = trainer.prepare_data(features)
        
        result = trainer.train_models(X, y)
        
        print(f"✅ Тест пройден! Обучено {len(result['models'])} стандартных моделей")
        
        return True
        
    except Exception as e:
        print(f"❌ Тест не пройден: {e}")
        return False

if __name__ == "__main__":
    test_model_trainer()