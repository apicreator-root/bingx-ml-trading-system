# config.py
import os
from dataclasses import dataclass
from typing import Dict, List

@dataclass
class ModelConfig:
    """Конфигурация моделей"""
    lasso_alpha: float = 0.001
    ridge_alpha: float = 0.01
    rf_n_estimators: int = 100
    rf_max_depth: int = 10
    test_size: float = 0.2
    random_state: int = 42

@dataclass
class DataConfig:
    """Конфигурация данных"""
    default_days: int = 90
    prediction_horizon: int = 1
    min_training_samples: int = 100
    validation_split: float = 0.2

@dataclass
class APIConfig:
    """Конфигурация API"""
    base_url: str = "https://open-api.bingx.com"
    timeout: int = 10
    rate_limit_delay: float = 0.2

@dataclass
class FeatureConfig:
    """Конфигурация признаков"""
    rolling_windows: List[int] = None
    lag_periods: List[int] = None
    technical_indicators: Dict = None
    
    def __post_init__(self):
        if self.rolling_windows is None:
            self.rolling_windows = [5, 10, 20, 50, 100]
        if self.lag_periods is None:
            self.lag_periods = [1, 2, 3, 6, 12, 24]
        if self.technical_indicators is None:
            self.technical_indicators = {
                'rsi_periods': [7, 14, 21],
                'ema_spans': [5, 10, 12, 20, 26],
                'sma_windows': [5, 10, 20, 50]
            }

# Глобальная конфигурация
MODEL_CONFIG = ModelConfig()
DATA_CONFIG = DataConfig()
API_CONFIG = APIConfig()
FEATURE_CONFIG = FeatureConfig()