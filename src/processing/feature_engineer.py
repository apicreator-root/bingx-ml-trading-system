import pandas as pd
import numpy as np
import logging
from typing import Optional, Dict

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Класс для создания и преобразования признаков"""
    
    def __init__(self):
        self.feature_count = 0
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Создает признаки из очищенных данных
        
        Args:
            df: DataFrame с базовыми колонками (open, high, low, close, volume)
            
        Returns:
            DataFrame с дополнительными признаками
        """
        try:
            if df.empty:
                logger.warning("Получен пустой DataFrame")
                return df
            
            logger.info(f"Начало создания признаков. Исходная форма: {df.shape}")
            
            # Создаем словарь для новых фич вместо множественного добавления в DataFrame
            new_features = {}
            
            # Базовые ценовые признаки
            new_features.update(self._create_basic_price_features(df))
            
            # Технические индикаторы
            new_features.update(self._create_technical_indicators(df))
            
            # Статистические признаки
            new_features.update(self._create_statistical_features(df))
            
            # Временные признаки
            new_features.update(self._create_time_features(df))
            
            # Волатильность
            new_features.update(self._create_volatility_features(df))
            
            # Лаговые фичи
            new_features.update(self._create_lag_features(df))
            
            # Скользящие статистики
            new_features.update(self._create_rolling_features(df))
            
            # Процентные изменения
            new_features.update(self._create_return_features(df))
            
            # Недостающие фичи для совместимости
            new_features.update(self._create_missing_features(df))
            
            # Создаем новый DataFrame со всеми фичами
            features_df = pd.concat([df, pd.DataFrame(new_features, index=df.index)], axis=1)
            
            # Заполняем пропущенные значения
            features_df = features_df.ffill().bfill().fillna(0)
            
            self.feature_count = len([col for col in features_df.columns if col not in ['open', 'high', 'low', 'close', 'volume']])
            logger.info(f"Создано {self.feature_count} дополнительных признаков. Финальная форма: {features_df.shape}")
            
            return features_df
            
        except Exception as e:
            logger.error(f"Ошибка создания признаков: {e}")
            return df
    
    def _create_basic_price_features(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Создает базовые ценовые признаки"""
        features = {}
        features['price_range'] = df['high'] - df['low']
        features['price_change'] = df['close'] - df['open']
        features['price_change_pct'] = (df['close'] - df['open']) / df['open']
        features['body_size'] = abs(df['close'] - df['open'])
        features['upper_shadow'] = df['high'] - df[['open', 'close']].max(axis=1)
        features['lower_shadow'] = df[['open', 'close']].min(axis=1) - df['low']
        features['high_low_ratio'] = df['high'] / df['low']
        features['typical_price'] = (df['high'] + df['low'] + df['close']) / 3
        return features
    
    def _create_technical_indicators(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Создает технические индикаторы"""
        features = {}
        
        # SMA (Simple Moving Average)
        for window in [5, 10, 20, 50, 100]:
            features[f'sma_{window}'] = df['close'].rolling(window=window).mean()
            features[f'price_vs_sma_{window}'] = (df['close'] - features[f'sma_{window}']) / features[f'sma_{window}']
        
        # EMA (Exponential Moving Average)
        for span in [5, 10, 12, 20, 26, 50, 100]:
            features[f'ema_{span}'] = df['close'].ewm(span=span).mean()
            features[f'price_vs_ema_{span}'] = (df['close'] - features[f'ema_{span}']) / features[f'ema_{span}']
        
        # RSI
        features['rsi_7'] = self._calculate_rsi(df['close'], 7)
        features['rsi_14'] = self._calculate_rsi(df['close'], 14)
        features['rsi_21'] = self._calculate_rsi(df['close'], 21)
        
        # MACD
        exp1 = df['close'].ewm(span=12).mean()
        exp2 = df['close'].ewm(span=26).mean()
        features['macd'] = exp1 - exp2
        features['macd_signal'] = features['macd'].ewm(span=9).mean()
        features['macd_histogram'] = features['macd'] - features['macd_signal']
        
        # Bollinger Bands
        features['bb_middle'] = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        features['bb_upper'] = features['bb_middle'] + (bb_std * 2)
        features['bb_lower'] = features['bb_middle'] - (bb_std * 2)
        features['bb_position'] = (df['close'] - features['bb_lower']) / (features['bb_upper'] - features['bb_lower'])
        features['bb_width'] = (features['bb_upper'] - features['bb_lower']) / features['bb_middle']
        
        return features
    
    def _create_statistical_features(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Создает статистические признаки"""
        features = {}
        # Волатильность
        price_change_pct = (df['close'] - df['open']) / df['open']
        features['volatility'] = price_change_pct.rolling(window=20).std()
        
        # Z-score цены
        features['price_zscore'] = (df['close'] - df['close'].rolling(window=20).mean()) / df['close'].rolling(window=20).std()
        
        # Наклоны скользящих средних
        for window in [10, 20, 50, 100]:
            sma_col = f'sma_{window}'
            if sma_col in features:
                features[f'sma_{window}_slope'] = features[sma_col].diff()
        
        return features
    
    def _create_time_features(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Создает временные признаки"""
        features = {}
        if hasattr(df.index, 'hour'):
            features['hour'] = df.index.hour
            features['day_of_week'] = df.index.dayofweek
            features['day_of_month'] = df.index.day
            features['week_of_year'] = df.index.isocalendar().week.astype(int)
            features['month'] = df.index.month
            features['quarter'] = df.index.quarter
            features['is_weekend'] = (features['day_of_week'] >= 5).astype(int)
            
            # Временные сессии
            features['is_night'] = ((features['hour'] >= 0) & (features['hour'] <= 6)).astype(int)
            features['is_london_session'] = ((features['hour'] >= 8) & (features['hour'] <= 16)).astype(int)
            features['is_us_session'] = ((features['hour'] >= 14) & (features['hour'] <= 22)).astype(int)
            
            # Циклические кодирования времени
            features['hour_sin'] = np.sin(2 * np.pi * features['hour'] / 24)
            features['hour_cos'] = np.cos(2 * np.pi * features['hour'] / 24)
            features['day_sin'] = np.sin(2 * np.pi * features['day_of_week'] / 7)
            features['day_cos'] = np.cos(2 * np.pi * features['day_of_week'] / 7)
        
        return features
    
    def _create_volatility_features(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Создает признаки волатильности"""
        features = {}
        if 'volume' in df.columns:
            # Объемные индикаторы
            features['volume_ma'] = df['volume'].rolling(window=20).mean()
            features['volume_ratio'] = df['volume'] / features['volume_ma']
            features['volume_change'] = df['volume'].pct_change()
            
            # Цена * Объем
            features['dollar_volume'] = df['close'] * df['volume']
            
            # ATR (Average True Range)
            features['atr'] = self._calculate_atr(df)
            features['atr_percentage'] = features['atr'] / df['close']
            
            # OBV (On-Balance Volume)
            features['obv'] = self._calculate_obv(df)
            features['obv_change'] = features['obv'].pct_change()
        
        return features
    
    def _create_lag_features(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Создает лаговые фичи"""
        features = {}
        for lag in [1, 2, 3, 6, 12, 24]:
            features[f'close_lag_{lag}'] = df['close'].shift(lag)
            if 'volume' in df.columns:
                features[f'volume_lag_{lag}'] = df['volume'].shift(lag)
            features[f'high_lag_{lag}'] = df['high'].shift(lag)
            features[f'low_lag_{lag}'] = df['low'].shift(lag)
            if 'price_change' in df.columns:
                features[f'price_change_lag_{lag}'] = df['price_change'].shift(lag)
        
        return features
    
    def _create_rolling_features(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Создает скользящие статистики"""
        features = {}
        windows = [6, 12, 24, 48]
        for window in windows:
            features[f'rolling_mean_{window}'] = df['close'].rolling(window).mean()
            features[f'rolling_std_{window}'] = df['close'].rolling(window).std()
            features[f'rolling_min_{window}'] = df['close'].rolling(window).min()
            features[f'rolling_max_{window}'] = df['close'].rolling(window).max()
            features[f'rolling_range_{window}'] = features[f'rolling_max_{window}'] - features[f'rolling_min_{window}']
            
            if 'volume' in df.columns:
                features[f'volume_rolling_mean_{window}'] = df['volume'].rolling(window).mean()
                features[f'volume_rolling_std_{window}'] = df['volume'].rolling(window).std()
        
        return features
    
    def _create_return_features(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Создает процентные изменения"""
        features = {}
        for period in [1, 3, 6, 12, 24]:
            features[f'price_change_{period}h'] = df['close'].pct_change(period)
        
        features['log_return'] = np.log(df['close'] / df['close'].shift(1))
        
        return features
    
    def _create_missing_features(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Создает недостающие фичи для совместимости с моделями"""
        features = {}
        
        # Добавляем простые версии недостающих фичей
        # Эти фичи могут быть упрощенными версиями оригинальных фичей
        
        # Ichimoku компоненты (упрощенные)
        high_9 = df['high'].rolling(9).max()
        low_9 = df['low'].rolling(9).min()
        features['ichimoku_conversion'] = (high_9 + low_9) / 2
        
        high_26 = df['high'].rolling(26).max()
        low_26 = df['low'].rolling(26).min()
        features['ichimoku_base'] = (high_26 + low_26) / 2
        features['ichimoku_a'] = (features['ichimoku_conversion'] + features['ichimoku_base']) / 2
        features['ichimoku_b'] = (df['high'].rolling(52).max() + df['low'].rolling(52).min()) / 2
        
        # Stochastic (упрощенный)
        lowest_low = df['low'].rolling(14).min()
        highest_high = df['high'].rolling(14).max()
        features['stoch_k'] = 100 * (df['close'] - lowest_low) / (highest_high - lowest_low)
        features['stoch_d'] = features['stoch_k'].rolling(3).mean()
        
        # ADX (упрощенный)
        tr = self._calculate_atr(df, 1)  # True Range
        plus_dm = df['high'].diff().clip(lower=0)
        minus_dm = (-df['low'].diff()).clip(lower=0)
        
        features['adx_pos'] = plus_dm.rolling(14).mean() / tr.rolling(14).mean() * 100
        features['adx_neg'] = minus_dm.rolling(14).mean() / tr.rolling(14).mean() * 100
        features['adx'] = abs(features['adx_pos'] - features['adx_neg']) / (features['adx_pos'] + features['adx_neg']) * 100
        
        # VWAP (упрощенный)
        features['vwap'] = (df['close'] * df['volume']).cumsum() / df['volume'].cumsum()
        features['price_vs_vwap'] = (df['close'] - features['vwap']) / features['vwap']
        
        # Volume Price Trend
        features['volume_price_trend'] = df['volume'] * (df['close'] - df['close'].shift(1)) / df['close'].shift(1)
        
        return features
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Расчет RSI индикатора"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).fillna(0)
        loss = (-delta.where(delta < 0, 0)).fillna(0)
        
        avg_gain = gain.rolling(window=period, min_periods=1).mean()
        avg_loss = loss.rolling(window=period, min_periods=1).mean()
        
        # Избегаем деления на ноль
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        
        return rsi.fillna(50)  # Заполняем NaN нейтральным значением
    
    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Расчет Average True Range"""
        high_low = df['high'] - df['low']
        high_close_prev = abs(df['high'] - df['close'].shift(1))
        low_close_prev = abs(df['low'] - df['close'].shift(1))
        
        true_range = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
        atr = true_range.rolling(window=period, min_periods=1).mean()
        
        return atr
    
    def _calculate_obv(self, df: pd.DataFrame) -> pd.Series:
        """Расчет On-Balance Volume"""
        obv = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()
        return obv

# Функция для быстрого тестирования
def test_feature_engineering():
    """Тестирует создание признаков"""
    try:
        # Создаем тестовые данные
        dates = pd.date_range(end=pd.Timestamp.now(), periods=100, freq='1h')
        test_data = pd.DataFrame({
            'open': np.random.uniform(3000, 4000, 100),
            'high': np.random.uniform(4000, 4500, 100),
            'low': np.random.uniform(2500, 3000, 100),
            'close': np.random.uniform(3000, 4000, 100),
            'volume': np.random.uniform(1000, 10000, 100)
        }, index=dates)
        
        engineer = FeatureEngineer()
        features = engineer.create_features(test_data)
        
        print(f"✅ Тест пройден! Создано {len(features.columns)} признаков")
        print(f"Исходных колонок: 5, финальных колонок: {len(features.columns)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Тест не пройден: {e}")
        return False

if __name__ == "__main__":
    test_feature_engineering()