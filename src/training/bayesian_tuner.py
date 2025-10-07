# training/bayesian_tuner.py
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from skopt import BayesSearchCV
from skopt.space import Real, Integer, Categorical
import optuna
from typing import Dict, Any, List
import logging

logger = logging.getLogger(__name__)

class BayesianHyperparameterTuner:
    """Bayesian Optimization для настройки гиперпараметров"""
    
    def __init__(self, n_iter: int = 50, cv_splits: int = 3, random_state: int = 42):
        self.n_iter = n_iter
        self.cv_splits = cv_splits
        self.random_state = random_state
        self.best_params = {}
        
    def optimize_lightgbm(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """Bayesian Optimization для LightGBM"""
        try:
            from lightgbm import LGBMRegressor
            
            # Пространство поиска гиперпараметров
            search_spaces = {
                'n_estimators': Integer(50, 500),
                'max_depth': Integer(3, 15),
                'learning_rate': Real(0.01, 0.3, prior='log-uniform'),
                'num_leaves': Integer(20, 100),
                'min_child_samples': Integer(10, 100),
                'subsample': Real(0.6, 1.0),
                'colsample_bytree': Real(0.6, 1.0),
                'reg_alpha': Real(1e-9, 10.0, prior='log-uniform'),
                'reg_lambda': Real(1e-9, 10.0, prior='log-uniform'),
            }
            
            model = LGBMRegressor(
                random_state=self.random_state,
                n_jobs=-1,
                verbose=-1
            )
            
            opt = BayesSearchCV(
                model,
                search_spaces,
                n_iter=self.n_iter,
                cv=TimeSeriesSplit(n_splits=self.cv_splits),
                scoring='r2',
                random_state=self.random_state,
                n_jobs=1  # BayesSearchCV не поддерживает параллелизм с n_jobs > 1
            )
            
            logger.info("Запуск Bayesian Optimization для LightGBM...")
            opt.fit(X, y)
            
            self.best_params['lightgbm'] = opt.best_params_
            logger.info(f"Лучшие параметры LightGBM: {opt.best_params_}")
            logger.info(f"Лучший R²: {opt.best_score_:.4f}")
            
            return opt.best_estimator_
            
        except Exception as e:
            logger.error(f"Ошибка оптимизации LightGBM: {e}")
            return None
    
    def optimize_xgboost(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """Bayesian Optimization для XGBoost"""
        try:
            from xgboost import XGBRegressor
            
            search_spaces = {
                'n_estimators': Integer(50, 500),
                'max_depth': Integer(3, 12),
                'learning_rate': Real(0.01, 0.3, prior='log-uniform'),
                'subsample': Real(0.6, 1.0),
                'colsample_bytree': Real(0.6, 1.0),
                'reg_alpha': Real(1e-9, 10.0, prior='log-uniform'),
                'reg_lambda': Real(1e-9, 10.0, prior='log-uniform'),
                'gamma': Real(0, 5),
            }
            
            model = XGBRegressor(
                random_state=self.random_state,
                n_jobs=-1
            )
            
            opt = BayesSearchCV(
                model,
                search_spaces,
                n_iter=self.n_iter,
                cv=TimeSeriesSplit(n_splits=self.cv_splits),
                scoring='r2',
                random_state=self.random_state,
                n_jobs=1
            )
            
            logger.info("Запуск Bayesian Optimization для XGBoost...")
            opt.fit(X, y)
            
            self.best_params['xgboost'] = opt.best_params_
            logger.info(f"Лучшие параметры XGBoost: {opt.best_params_}")
            logger.info(f"Лучший R²: {opt.best_score_:.4f}")
            
            return opt.best_estimator_
            
        except Exception as e:
            logger.error(f"Ошибка оптимизации XGBoost: {e}")
            return None
    
    def optimize_random_forest(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """Bayesian Optimization для Random Forest"""
        try:
            from sklearn.ensemble import RandomForestRegressor
            
            search_spaces = {
                'n_estimators': Integer(50, 300),
                'max_depth': Integer(5, 20),
                'min_samples_split': Integer(2, 20),
                'min_samples_leaf': Integer(1, 10),
                'max_features': Categorical(['sqrt', 'log2', None]),
                'bootstrap': Categorical([True, False]),
            }
            
            model = RandomForestRegressor(random_state=self.random_state, n_jobs=-1)
            
            opt = BayesSearchCV(
                model,
                search_spaces,
                n_iter=self.n_iter,
                cv=TimeSeriesSplit(n_splits=self.cv_splits),
                scoring='r2',
                random_state=self.random_state,
                n_jobs=1
            )
            
            logger.info("Запуск Bayesian Optimization для Random Forest...")
            opt.fit(X, y)
            
            self.best_params['random_forest'] = opt.best_params_
            logger.info(f"Лучшие параметры Random Forest: {opt.best_params_}")
            logger.info(f"Лучший R²: {opt.best_score_:.4f}")
            
            return opt.best_estimator_
            
        except Exception as e:
            logger.error(f"Ошибка оптимизации Random Forest: {e}")
            return None

    def optimize_with_optuna(self, X: pd.DataFrame, y: pd.Series, model_type: str = 'lightgbm', 
                           n_trials: int = 100) -> Dict[str, Any]:
        """Расширенная оптимизация с использованием Optuna"""
        try:
            def objective(trial):
                if model_type == 'lightgbm':
                    from lightgbm import LGBMRegressor
                    params = {
                        'n_estimators': trial.suggest_int('n_estimators', 50, 500),
                        'max_depth': trial.suggest_int('max_depth', 3, 15),
                        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                        'num_leaves': trial.suggest_int('num_leaves', 20, 100),
                        'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
                        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                        'reg_alpha': trial.suggest_float('reg_alpha', 1e-9, 10.0, log=True),
                        'reg_lambda': trial.suggest_float('reg_lambda', 1e-9, 10.0, log=True),
                    }
                    model = LGBMRegressor(**params, random_state=self.random_state, n_jobs=-1, verbose=-1)
                    
                elif model_type == 'xgboost':
                    from xgboost import XGBRegressor
                    params = {
                        'n_estimators': trial.suggest_int('n_estimators', 50, 500),
                        'max_depth': trial.suggest_int('max_depth', 3, 12),
                        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                        'reg_alpha': trial.suggest_float('reg_alpha', 1e-9, 10.0, log=True),
                        'reg_lambda': trial.suggest_float('reg_lambda', 1e-9, 10.0, log=True),
                        'gamma': trial.suggest_float('gamma', 0, 5),
                    }
                    model = XGBRegressor(**params, random_state=self.random_state, n_jobs=-1)
                
                # Кросс-валидация
                cv_scores = []
                tscv = TimeSeriesSplit(n_splits=self.cv_splits)
                
                for train_idx, val_idx in tscv.split(X):
                    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
                    
                    model.fit(X_train, y_train)
                    score = model.score(X_val, y_val)
                    cv_scores.append(score)
                
                return np.mean(cv_scores)
            
            study = optuna.create_study(direction='maximize')
            study.optimize(objective, n_trials=n_trials)
            
            self.best_params[f'{model_type}_optuna'] = study.best_params
            logger.info(f"Optuna лучшие параметры для {model_type}: {study.best_params}")
            logger.info(f"Optuna лучший R²: {study.best_value:.4f}")
            
            return study.best_params
            
        except Exception as e:
            logger.error(f"Ошибка Optuna оптимизации: {e}")
            return None

# Функция для быстрого тестирования
def test_bayesian_tuner():
    """Тестирует Bayesian тюнер"""
    try:
        # Создаем тестовые данные
        from sklearn.datasets import make_regression
        X, y = make_regression(n_samples=1000, n_features=20, random_state=42)
        
        tuner = BayesianHyperparameterTuner(n_iter=10)  # Меньше итераций для теста
        best_lgbm = tuner.optimize_lightgbm(X, y)
        
        if best_lgbm is not None:
            print("✅ Bayesian Optimization тест пройден!")
            return True
        else:
            print("❌ Bayesian Optimization тест не пройден")
            return False
            
    except Exception as e:
        print(f"❌ Ошибка теста: {e}")
        return False

if __name__ == "__main__":
    test_bayesian_tuner()