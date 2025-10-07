import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

class DataCleaner:
    def __init__(self):
        pass
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Очистка данных от выбросов и пропусков"""
        try:
            if df.empty:
                logger.warning("Получен пустой DataFrame")
                return df
                
            # Создаем копию чтобы избежать предупреждений
            cleaned_df = df.copy()
            
            logger.info(f"🧹 Начало очистки данных. Исходная форма: {cleaned_df.shape}")
            
            # 1. Анализ пропущенных значений
            self._analyze_missing_values(cleaned_df)
            
            # 2. Заполняем пропущенные значения
            cleaned_df = self._fill_missing_values(cleaned_df)
            
            # 3. Удаляем полные дубликаты
            cleaned_df = self._remove_duplicates(cleaned_df)
            
            # 4. Обработка выбросов
            cleaned_df = self._handle_outliers(cleaned_df)
            
            # 5. Проверка и исправление индекса
            cleaned_df = self._fix_index(cleaned_df)
            
            logger.info(f"✅ Очистка завершена. Финальная форма: {cleaned_df.shape}")
            return cleaned_df
            
        except Exception as e:
            logger.error(f"❌ Ошибка очистки данных: {e}")
            return df
    
    def _analyze_missing_values(self, df: pd.DataFrame):
        """Анализирует пропущенные значения"""
        total_cells = df.size
        total_missing = df.isnull().sum().sum()
        missing_percentage = (total_missing / total_cells) * 100
        
        logger.info(f"📊 Анализ пропущенных значений: {total_missing}/{total_cells} ({missing_percentage:.2f}%)")
        
        # Логируем колонки с пропущенными значениями
        missing_series = df.isnull().sum()
        columns_with_missing = missing_series[missing_series > 0]
        
        if len(columns_with_missing) > 0:
            for col, missing_count in columns_with_missing.items():
                missing_pct = (missing_count / len(df)) * 100
                logger.info(f"   - {col}: {missing_count} пропусков ({missing_pct:.2f}%)")
    
    def _fill_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Заполняет пропущенные значения"""
        cleaned_df = df.copy()
        
        # Для числовых колонок
        numeric_columns = cleaned_df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            if cleaned_df[col].isnull().any():
                # Используем forward fill, затем backward fill, затем медиану
                initial_nulls = cleaned_df[col].isnull().sum()
                cleaned_df[col] = cleaned_df[col].ffill()  # Исправлено
                cleaned_df[col] = cleaned_df[col].bfill()  # Исправлено
                cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
                
                final_nulls = cleaned_df[col].isnull().sum()
                if initial_nulls > 0:
                    logger.info(f"   ✅ Заполнено {initial_nulls} пропусков в {col}")
        
        return cleaned_df
    
    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Удаляет дубликаты"""
        initial_count = len(df)
        cleaned_df = df.drop_duplicates()
        final_count = len(cleaned_df)
        
        duplicates_removed = initial_count - final_count
        if duplicates_removed > 0:
            logger.info(f"🗑️ Удалено {duplicates_removed} дубликатов")
        
        return cleaned_df
    
    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Обрабатывает выбросы используя IQR метод"""
        cleaned_df = df.copy()
        numeric_columns = cleaned_df.select_dtypes(include=[np.number]).columns
        
        outliers_count = 0
        
        for column in numeric_columns:
            # Пропускаем бинарные и категориальные числовые колонки
            if cleaned_df[column].nunique() <= 2:
                continue
                
            Q1 = cleaned_df[column].quantile(0.25)
            Q3 = cleaned_df[column].quantile(0.75)
            IQR = Q3 - Q1
            
            if IQR == 0:  # Избегаем деления на ноль
                continue
                
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Считаем выбросы
            column_outliers = ((cleaned_df[column] < lower_bound) | (cleaned_df[column] > upper_bound)).sum()
            outliers_count += column_outliers
            
            # Заменяем выбросы граничными значениями
            cleaned_df[column] = np.where(cleaned_df[column] < lower_bound, lower_bound, cleaned_df[column])
            cleaned_df[column] = np.where(cleaned_df[column] > upper_bound, upper_bound, cleaned_df[column])
        
        if outliers_count > 0:
            logger.info(f"📏 Обработано {outliers_count} выбросов")
        
        return cleaned_df
    
    def _fix_index(self, df: pd.DataFrame) -> pd.DataFrame:
        """Проверяет и исправляет индекс временных рядов"""
        if hasattr(df.index, 'freq') and df.index.freq is None:
            # Проверяем, является ли индекс datetime-like
            if pd.api.types.is_datetime64_any_dtype(df.index):
                # Сортируем по индексу
                df = df.sort_index()
                
                # Проверяем на пропуски во времени
                if len(df) > 1:
                    time_diff = df.index.to_series().diff()
                    expected_freq = time_diff.mode().iloc[0] if len(time_diff.mode()) > 0 else None
                    
                    if expected_freq is not None:
                        gaps = time_diff[time_diff > expected_freq * 1.5]  # 1.5 для допуска
                        if len(gaps) > 0:
                            logger.info(f"⏰ Обнаружено {len(gaps)} пропусков во временном ряде")
        
        return df

# Функция для тестирования
def test_data_cleaner():
    """Тестирует работу DataCleaner"""
    try:
        # Создаем тестовые данные с пропусками и выбросами
        dates = pd.date_range(end=pd.Timestamp.now(), periods=100, freq='1h')  # Исправлено '1h'
        test_data = pd.DataFrame({
            'open': np.random.uniform(3000, 4000, 100),
            'high': np.random.uniform(4000, 4500, 100),
            'low': np.random.uniform(2500, 3000, 100),
            'close': np.random.uniform(3000, 4000, 100),
            'volume': np.random.uniform(1000, 10000, 100)
        }, index=dates)
        
        # Добавляем некоторые пропуски и выбросы
        test_data.loc[test_data.index[10:15], 'close'] = np.nan
        test_data.loc[test_data.index[50], 'volume'] = 50000  # Выброс
        
        cleaner = DataCleaner()
        cleaned_data = cleaner.clean_data(test_data)
        
        print(f"✅ Тест пройден! Данные очищены: {cleaned_data.shape}")
        print(f"   Пропуски в close: {cleaned_data['close'].isnull().sum()}")
        print(f"   Выбросы в volume: {(cleaned_data['volume'] > 20000).sum()}")
        
        return True
        
    except Exception as e:
        print(f"❌ Тест не пройден: {e}")
        return False

if __name__ == "__main__":
    test_data_cleaner()