# training/model_trainer_simple_modern.py
import pandas as pd
import numpy as np
import pickle
import sys
import os
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import logging
from datetime import datetime
from typing import Dict, Tuple, Any
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)

class SimpleModernTrainer:
    """Улучшенная версия для современных моделей с поддержкой Bayesian Optimization"""
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)
        self.scaler = StandardScaler()
        self.feature_names = []
        
    def prepare_data_advanced(self, features_df: pd.DataFrame, target_col: str = 'close', 
                            prediction_horizon: int = 1, n_features: int = 50) -> Tuple[pd.DataFrame, pd.Series]:
        """Подготовка данных для современных моделей"""
        try:
            print("Подготовка данных для современных моделей...")
            
            features_df = features_df.copy()
            features_df['target'] = features_df[target_col].shift(-prediction_horizon)
            features_df = features_df.iloc[:-prediction_horizon]
            features_df = features_df.dropna()
            
            exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'target']
            numeric_cols = features_df.select_dtypes(include=[np.number]).columns
            feature_cols = [col for col in numeric_cols if col not in exclude_cols]
            
            X = features_df[feature_cols]
            y = features_df['target']
            
            id_like_columns = [col for col in X.columns if any(word in col.lower() for word in ['id', 'index', 'unnamed'])]
            if id_like_columns:
                print(f"Удаляем ID-подобные колонки: {id_like_columns}")
                X = X.drop(columns=id_like_columns)
            
            self.feature_names = X.columns.tolist()
            print(f"Подготовлено данных: X {X.shape}, y {y.shape}")
            print(f"Количество признаков: {len(self.feature_names)}")
            
            return X, y
            
        except Exception as e:
            print(f"Ошибка подготовки данных: {e}")
            raise
    
    def train_modern_models(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> Dict[str, Any]:
        """Обучение современных ML моделей"""
        try:
            print("Запуск обучения современных ML моделей...")
            
            if len(X) < 100:
                print("Слишком мало данных для обучения")
                return {}
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, shuffle=False, random_state=42
            )
            
            print(f"Разделение данных: train {X_train.shape}, test {X_test.shape}")
            
            # СТАБИЛЬНЫЕ МОДЕЛИ
            models = {
                'xgb_tuned': XGBRegressor(
                    n_estimators=200, 
                    max_depth=8, 
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=0.1,
                    random_state=42, 
                    n_jobs=-1
                ),
                'lgbm_tuned': LGBMRegressor(
                    n_estimators=150,
                    max_depth=8,
                    learning_rate=0.05,
                    num_leaves=31,
                    min_child_samples=20,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=0.1,
                    random_state=42, 
                    n_jobs=-1,
                    verbose=-1
                ),
                'lgbm_fast': LGBMRegressor(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    num_leaves=20,
                    min_child_samples=30,
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1
                ),
                'random_forest_tuned': RandomForestRegressor(
                    n_estimators=150, 
                    max_depth=12,
                    min_samples_split=8,
                    min_samples_leaf=4,
                    max_features=0.8,
                    bootstrap=True,
                    random_state=42, 
                    n_jobs=-1
                ),
                'gradient_boosting': GradientBoostingRegressor(
                    n_estimators=150, 
                    max_depth=6, 
                    learning_rate=0.05,
                    subsample=0.8,
                    min_samples_split=20,
                    min_samples_leaf=10,
                    random_state=42
                ),
                'lasso_modern': Lasso(
                    alpha=0.001, 
                    max_iter=10000, 
                    random_state=42,
                    selection='random'
                ),
                'ridge_modern': Ridge(
                    alpha=0.1, 
                    max_iter=10000, 
                    random_state=42
                )
            }
            
            trained_models = {}
            metrics = {}
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            for name, model in models.items():
                print(f"  Обучение модели: {name}")
                
                try:
                    if any(x in name for x in ['lasso', 'ridge']):
                        # Линейные модели требуют масштабирования
                        model.fit(X_train_scaled, y_train)
                        y_pred = model.predict(X_test_scaled)
                    else:
                        # Деревья и ансамбли работают с оригинальными данными
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)
                    
                    mse = mean_squared_error(y_test, y_pred)
                    mae = mean_absolute_error(y_test, y_pred)
                    r2 = r2_score(y_test, y_pred)
                    direction_accuracy = self._calculate_direction_accuracy(y_test.values, y_pred)
                    
                    metrics[name] = {
                        'mse': float(mse), 
                        'mae': float(mae), 
                        'r2': float(r2),
                        'direction_accuracy': float(direction_accuracy),
                        'feature_importance': self._get_feature_importance(model, name, X_train)
                    }
                    
                    trained_models[name] = model
                    print(f"    {name}: R²={r2:.4f}, Direction={direction_accuracy:.4f}")
                    
                except Exception as e:
                    print(f"    Ошибка обучения {name}: {e}")
                    continue
            
            # Выбираем лучшие модели по разным метрикам
            best_r2 = max(metrics.items(), key=lambda x: x[1]['r2'])
            best_direction = max(metrics.items(), key=lambda x: x[1]['direction_accuracy'])
            best_mae = min(metrics.items(), key=lambda x: x[1]['mae'])
            
            best_models = {
                'best_r2': {'name': best_r2[0], 'metrics': best_r2[1]},
                'best_direction': {'name': best_direction[0], 'metrics': best_direction[1]},
                'best_mae': {'name': best_mae[0], 'metrics': best_mae[1]}
            }
            
            self.scaler = scaler
            
            return {
                'models': trained_models, 
                'metrics': metrics, 
                'feature_names': self.feature_names,
                'data_shape': {'X_train': X_train.shape, 'X_test': X_test.shape},
                'best_models': best_models, 
                'scaler': scaler
            }
            
        except Exception as e:
            print(f"Ошибка обучения современных моделей: {e}")
            raise

    def train_modern_models_with_optimized(self, X: pd.DataFrame, y: pd.Series, 
                                         optimized_models: Dict, test_size: float = 0.2) -> Dict[str, Any]:
        """Обучение с Bayesian-оптимизированными моделями"""
        try:
            print("Запуск обучения с Bayesian-оптимизированными моделями...")
            
            if len(X) < 100:
                print("Слишком мало данных для обучения")
                return {}
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, shuffle=False, random_state=42
            )
            
            print(f"Разделение данных: train {X_train.shape}, test {X_test.shape}")
            
            # Базовые модели (без тех, которые будут заменены оптимизированными)
            base_models = {
                'gradient_boosting': GradientBoostingRegressor(
                    n_estimators=150, 
                    max_depth=6, 
                    learning_rate=0.05,
                    subsample=0.8,
                    min_samples_split=20,
                    min_samples_leaf=10,
                    random_state=42
                ),
                'lasso_modern': Lasso(
                    alpha=0.001, 
                    max_iter=10000, 
                    random_state=42,
                    selection='random'
                ),
                'ridge_modern': Ridge(
                    alpha=0.1, 
                    max_iter=10000, 
                    random_state=42
                )
            }
            
            # Объединяем базовые модели с оптимизированными
            all_models = {**base_models, **optimized_models}
            
            trained_models = {}
            metrics = {}
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            for name, model in all_models.items():
                print(f"  Обучение модели: {name}")
                
                try:
                    # Определяем, нужно ли масштабирование
                    requires_scaling = any(x in name for x in ['lasso', 'ridge'])
                    
                    if requires_scaling:
                        model.fit(X_train_scaled, y_train)
                        y_pred = model.predict(X_test_scaled)
                    else:
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)
                    
                    mse = mean_squared_error(y_test, y_pred)
                    mae = mean_absolute_error(y_test, y_pred)
                    r2 = r2_score(y_test, y_pred)
                    direction_accuracy = self._calculate_direction_accuracy(y_test.values, y_pred)
                    
                    # Помечаем Bayesian-оптимизированные модели в метриках
                    model_type = " [BAYESIAN]" if name in optimized_models else ""
                    
                    metrics[name] = {
                        'mse': float(mse), 
                        'mae': float(mae), 
                        'r2': float(r2),
                        'direction_accuracy': float(direction_accuracy),
                        'feature_importance': self._get_feature_importance(model, name, X_train),
                        'is_bayesian': name in optimized_models
                    }
                    
                    trained_models[name] = model
                    print(f"    {name}{model_type}: R²={r2:.4f}, Direction={direction_accuracy:.4f}")
                    
                except Exception as e:
                    print(f"    Ошибка обучения {name}: {e}")
                    continue
            
            # Выбираем лучшие модели по разным метрикам
            best_r2 = max(metrics.items(), key=lambda x: x[1]['r2'])
            best_direction = max(metrics.items(), key=lambda x: x[1]['direction_accuracy'])
            best_mae = min(metrics.items(), key=lambda x: x[1]['mae'])
            
            # Отмечаем Bayesian-оптимизированные модели в лучших
            best_models = {
                'best_r2': {
                    'name': best_r2[0], 
                    'metrics': best_r2[1],
                    'is_bayesian': best_r2[1].get('is_bayesian', False)
                },
                'best_direction': {
                    'name': best_direction[0], 
                    'metrics': best_direction[1],
                    'is_bayesian': best_direction[1].get('is_bayesian', False)
                },
                'best_mae': {
                    'name': best_mae[0], 
                    'metrics': best_mae[1],
                    'is_bayesian': best_mae[1].get('is_bayesian', False)
                }
            }
            
            self.scaler = scaler
            
            return {
                'models': trained_models, 
                'metrics': metrics, 
                'feature_names': self.feature_names,
                'data_shape': {'X_train': X_train.shape, 'X_test': X_test.shape},
                'best_models': best_models, 
                'scaler': scaler,
                'bayesian_models_count': len(optimized_models)
            }
            
        except Exception as e:
            print(f"Ошибка обучения с оптимизированными моделями: {e}")
            raise

    def _calculate_direction_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Расчет точности направления"""
        try:
            if len(y_true) < 2:
                return 0.0
            true_dir = (y_true[1:] > y_true[:-1]).astype(int)
            pred_dir = (y_pred[1:] > y_pred[:-1]).astype(int)
            return float(np.mean(true_dir == pred_dir))
        except:
            return 0.0

    def _get_feature_importance(self, model, model_name: str, X_train: pd.DataFrame) -> Dict[str, float]:
        """Получает важность признаков для модели"""
        try:
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
            elif hasattr(model, 'coef_'):
                importances = np.abs(model.coef_)
                if len(importances.shape) > 1:
                    importances = np.mean(importances, axis=0)
            else:
                return {}
            
            feature_importance = dict(zip(self.feature_names, importances))
            sorted_importance = dict(sorted(feature_importance.items(), 
                                          key=lambda x: x[1], reverse=True)[:5])
            
            return sorted_importance
            
        except Exception as e:
            print(f"Не удалось получить важность признаков для {model_name}: {e}")
            return {}

    def save_models_advanced(self, training_result: Dict[str, Any], version: str = None):
        """Сохраняет модели и метаданные"""
        try:
            if version is None:
                version = f"modern_{datetime.now().strftime('%Y%m%d_%H%M')}"
            
            models_dir = os.path.join(self.models_dir, version)
            os.makedirs(models_dir, exist_ok=True)
            
            for name, model in training_result['models'].items():
                model_path = os.path.join(models_dir, f'{name}.pkl')
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
                print(f"Сохранена модель: {model_path}")
            
            features_path = os.path.join(models_dir, 'feature_names.pkl')
            with open(features_path, 'wb') as f:
                pickle.dump(self.feature_names, f)
            
            scaler_path = os.path.join(models_dir, 'scaler.pkl')
            with open(scaler_path, 'wb') as f:
                pickle.dump(self.scaler, f)
            
            # УНИВЕРСАЛЬНОЕ ИСПРАВЛЕНИЕ для сериализации
            def convert_to_serializable(obj):
                """Рекурсивно конвертирует объекты в сериализуемые типы"""
                if isinstance(obj, (np.float32, np.float64)):
                    return float(obj)
                elif isinstance(obj, (np.int32, np.int64)):
                    return int(obj)
                elif isinstance(obj, dict):
                    return {key: convert_to_serializable(value) for key, value in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                elif hasattr(obj, 'item'):  # Другие numpy типы
                    return obj.item()
                else:
                    return obj
            
            metrics_path = os.path.join(models_dir, 'training_metrics.json')
            with open(metrics_path, 'w') as f:
                serializable_metrics = convert_to_serializable(training_result['metrics'])
                json.dump(serializable_metrics, f, indent=2)
            
            # Сохраняем дополнительную информацию о Bayesian моделях
            info_path = os.path.join(models_dir, 'training_info.json')
            training_info = {
                'version': version,
                'training_date': datetime.now().isoformat(),
                'feature_count': len(self.feature_names),
                'models_trained': list(training_result['models'].keys()),
                'bayesian_models_count': training_result.get('bayesian_models_count', 0),
                'best_models': training_result.get('best_models', {})
            }
            with open(info_path, 'w') as f:
                json.dump(convert_to_serializable(training_info), f, indent=2)
            
            print(f"Все модели сохранены в: {models_dir}")
            return models_dir
            
        except Exception as e:
            print(f"Ошибка сохранения моделей: {e}")
            raise

# Функция для тестирования
def test_simple_modern_trainer():
    """Тестирует SimpleModernTrainer"""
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
        
        trainer = SimpleModernTrainer()
        X, y = trainer.prepare_data_advanced(features)
        
        # Тестируем стандартное обучение
        result = trainer.train_modern_models(X, y)
        
        # Тестируем обучение с оптимизированными моделями
        optimized_models = {
            'test_bayesian_model': LGBMRegressor(n_estimators=50, random_state=42)
        }
        result_with_bayesian = trainer.train_modern_models_with_optimized(X, y, optimized_models)
        
        print(f"✅ Тест пройден! Стандартные модели: {len(result['models'])}, С Bayesian: {len(result_with_bayesian['models'])}")
        
        return True
        
    except Exception as e:
        print(f"❌ Тест не пройден: {e}")
        return False

if __name__ == "__main__":
    test_simple_modern_trainer()