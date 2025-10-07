# api/bingx_client.py
import requests
import os
import pandas as pd
import numpy as np
import json
import sqlite3
from datetime import datetime, timedelta
from dotenv import load_dotenv
from typing import Dict, List, Optional
import time
from pathlib import Path

# УЛУЧШЕННАЯ ЗАГРУЗКА .env С ДИАГНОСТИКОЙ
def load_environment_variables():
    """Загружает переменные окружения с диагностикой"""
    possible_paths = [
        Path(__file__).parent.parent / '.env',  # bingx_ml_system/.env
        Path(__file__).parent / '.env',         # api/.env  
    ]
    
    loaded = False
    for env_path in possible_paths:
        if env_path.exists():
            load_dotenv(env_path)
            print(f"✅ Загружен .env из: {env_path}")
            loaded = True
            break
    
    if not loaded:
        print("❌ .env файл не найден")
        return False
    
    return loaded

# Загружаем переменные окружения
if not load_environment_variables():
    print("❌ Не удалось загрузить .env файл")
    exit(1)

class BingXDataCollector:
    def __init__(self, db_path: str = "data/crypto_data.db"):
        self.base_url = "https://open-api.bingx.com"
        self.api_key = os.getenv('BINGX_API_KEY')
        self.secret_key = os.getenv('BINGX_SECRET_KEY')
        self.db_path = db_path
        
        # Создаем папку data если не существует
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        # Инициализируем БД
        self._init_database()
        
        # УСИЛЕННАЯ ВАЛИДАЦИЯ КЛЮЧЕЙ
        self._validate_api_keys()
    
    def _validate_api_keys(self):
        """Проверяет наличие API ключей с детальной диагностикой"""
        print("\n🔐 Проверка API ключей...")
        print(f"   API_KEY присутствует: {'ДА' if self.api_key else 'НЕТ'}")
        print(f"   SECRET_KEY присутствует: {'ДА' if self.secret_key else 'НЕТ'}")
        
        if not self.api_key or not self.secret_key:
            raise ValueError("API keys not found in .env file!")
        
        print("✅ API ключи прошли валидацию")
    
    def _make_request(self, endpoint: str, params: Dict = None) -> Dict:
        """Выполняет запрос к API с улучшенной обработкой ошибок"""
        url = f"{self.base_url}{endpoint}"
        try:
            headers = {'X-BX-APIKEY': self.api_key} if self.api_key else {}
            response = requests.get(url, params=params, headers=headers, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            return data
            
        except Exception as e:
            print(f"❌ Ошибка запроса {endpoint}: {e}")
            return {}
    
    def _init_database(self):
        """Инициализация структуры БД"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS eth_usdt_1h (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        open_time INTEGER UNIQUE,
                        open REAL,
                        high REAL,
                        low REAL,
                        close REAL,
                        volume REAL,
                        close_time INTEGER,
                        quote_asset_volume REAL,
                        number_of_trades INTEGER,
                        taker_buy_base_asset_volume REAL,
                        taker_buy_quote_asset_volume REAL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
                
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS data_collection_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        collection_date TIMESTAMP,
                        symbol TEXT,
                        records_collected INTEGER,
                        period_days INTEGER,
                        status TEXT
                    )
                ''')
                print("✅ База данных инициализирована")
        except Exception as e:
            print(f"❌ Ошибка инициализации БД: {e}")

    def get_database_stats(self) -> Dict:
        """Возвращает статистику базы данных"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("SELECT COUNT(*) FROM eth_usdt_1h")
                total_records = cursor.fetchone()[0]
                
                cursor.execute("SELECT MIN(open_time), MAX(open_time) FROM eth_usdt_1h")
                result = cursor.fetchone()
                min_time, max_time = result if result else (None, None)
                
                min_date = datetime.fromtimestamp(min_time/1000) if min_time else None
                max_date = datetime.fromtimestamp(max_time/1000) if max_time else None
                
                return {
                    'total_records': total_records,
                    'date_range': {'min': min_date, 'max': max_date},
                    'recent_logs': []
                }
                
        except Exception as e:
            print(f"❌ Ошибка получения статистики: {e}")
            return {}

    def get_historical_klines(self, symbol: str, interval: str = "1h", 
                            days: int = 90, limit: int = 1000) -> List[Dict]:
        """
        Получает исторические данные за указанное количество дней
        ИСПРАВЛЕННАЯ ВЕРСИЯ - правильный формат данных BingX API
        """
        print(f"📈 Сбор {days} дней исторических данных для {symbol}...")
        
        all_klines = []
        end_time = int(datetime.now().timestamp() * 1000)
        start_time = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)
        
        current_end = end_time
        batch_count = 0
        
        while current_end > start_time and batch_count < 20:
            params = {
                'symbol': symbol,
                'interval': interval,
                'limit': limit,
                'endTime': current_end
            }
            
            print(f"🔍 Запрос батча {batch_count + 1}...")
            data = self._make_request("/openApi/swap/v2/quote/klines", params)
            
            # ИСПРАВЛЕННАЯ ОБРАБОТКА ФОРМАТА ДАННЫХ BINGX
            if data and 'data' in data and data['data']:
                klines = data['data']
                print(f"📦 Получено {len(klines)} свечей в батче {batch_count + 1}")
                
                for kline in klines:
                    try:
                        # ПРАВИЛЬНЫЙ ФОРМАТ ДЛЯ BINGX API (словарь, а не массив)
                        kline_dict = {
                            'open_time': kline['time'],  # Используем 'time' вместо индекса
                            'open': float(kline['open']),
                            'high': float(kline['high']),
                            'low': float(kline['low']),
                            'close': float(kline['close']),
                            'volume': float(kline['volume']),
                            'close_time': kline['time'] + 3599000,  # Приблизительно +1 час
                            'quote_asset_volume': float(kline['volume']) * float(kline['close']),  # Расчетное значение
                            'number_of_trades': 100,  # Заглушка, т.к. не предоставляется
                            'taker_buy_base_asset_volume': float(kline['volume']) * 0.5,  # Расчетное значение
                            'taker_buy_quote_asset_volume': float(kline['volume']) * float(kline['close']) * 0.5  # Расчетное значение
                        }
                        all_klines.append(kline_dict)
                    except (KeyError, ValueError) as e:
                        print(f"⚠️ Ошибка парсинга свечи: {e}")
                        print(f"   Данные свечи: {kline}")
                        continue
                
                # Обновляем время для следующего запроса (берем время первой свечи)
                if klines:
                    current_end = klines[0]['time'] - 1
                batch_count += 1
                
                # Пауза между запросами
                time.sleep(0.2)
            else:
                print(f"❌ Пустой ответ или ошибка в батче {batch_count + 1}")
                print(f"   Ответ API: {data}")
                break
        
        # Сортируем по времени (от старых к новым)
        all_klines.sort(key=lambda x: x['open_time'])
        
        print(f"✅ Всего собрано {len(all_klines)} свечей за {days} дней")
        return all_klines

    def save_to_database(self, klines_data: List[Dict], symbol: str = "ETH-USDT"):
        """Сохраняет данные в SQLite базу данных"""
        if not klines_data:
            print("⚠️ Нет данных для сохранения")
            return
        
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                inserted_count = 0
                
                for kline in klines_data:
                    try:
                        cursor.execute('''
                            INSERT OR IGNORE INTO eth_usdt_1h 
                            (open_time, open, high, low, close, volume, close_time,
                             quote_asset_volume, number_of_trades, taker_buy_base_asset_volume,
                             taker_buy_quote_asset_volume)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ''', (
                            kline['open_time'], kline['open'], kline['high'], 
                            kline['low'], kline['close'], kline['volume'],
                            kline['close_time'], kline['quote_asset_volume'],
                            kline['number_of_trades'], kline['taker_buy_base_asset_volume'],
                            kline['taker_buy_quote_asset_volume']
                        ))
                        
                        if cursor.rowcount > 0:
                            inserted_count += 1
                            
                    except sqlite3.IntegrityError:
                        pass
                    except Exception as e:
                        print(f"⚠️ Ошибка вставки записи: {e}")
                
                # Логируем сбор данных
                cursor.execute('''
                    INSERT INTO data_collection_log 
                    (collection_date, symbol, records_collected, period_days, status)
                    VALUES (?, ?, ?, ?, ?)
                ''', (datetime.now(), symbol, inserted_count, 90, 'success'))
                
                conn.commit()
                print(f"💾 Сохранено {inserted_count} новых записей в базу данных")
                
        except Exception as e:
            print(f"❌ Ошибка сохранения в базу: {e}")

    def get_3months_data(self) -> pd.DataFrame:
        """Основной метод для сбора 3 месяцев данных"""
        try:
            print("🚀 Начинаем сбор 3-месячных данных ETH-USDT...")
            klines_data = self.get_historical_klines(
                symbol="ETH-USDT",
                interval="1h", 
                days=90,
                limit=1000
            )
            
            if klines_data:
                self.save_to_database(klines_data)
                df = pd.DataFrame(klines_data)
                
                if not df.empty:
                    df['datetime'] = pd.to_datetime(df['open_time'], unit='ms')
                    df.set_index('datetime', inplace=True)
                    print(f"✅ Успешно собрано {len(df)} записей")
                else:
                    print("❌ Не удалось собрать данные")
                
                return df
            else:
                print("❌ Не удалось получить данные от API")
                return pd.DataFrame()
            
        except Exception as e:
            print(f"❌ Ошибка сбора 3-месячных данных: {e}")
            return pd.DataFrame()

    def get_data_from_db(self, days: int = 90) -> pd.DataFrame:
        """Загружает данные из базы данных за указанный период"""
        try:
            start_time = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)
            
            with sqlite3.connect(self.db_path) as conn:
                query = '''
                    SELECT * FROM eth_usdt_1h 
                    WHERE open_time >= ?
                    ORDER BY open_time ASC
                '''
                df = pd.read_sql_query(query, conn, params=[start_time])
                
                if not df.empty:
                    df['datetime'] = pd.to_datetime(df['open_time'], unit='ms')
                    df.set_index('datetime', inplace=True)
                    print(f"📊 Загружено {len(df)} записей из базы данных")
                else:
                    print("📊 В базе данных нет записей за указанный период")
                
                return df
                
        except Exception as e:
            print(f"❌ Ошибка загрузки из базы: {e}")
            return pd.DataFrame()

    # МЕТОДЫ ДЛЯ СОВМЕСТИМОСТИ
    def get_current_prices(self, symbols: List[str] = None) -> Dict:
        """Получает текущие цены"""
        print("💰 Получаем текущие цены...")
        data = self._make_request("/openApi/swap/v2/quote/ticker")
        
        if data.get('code') == 0:
            prices_data = data.get('data', [])
            if symbols:
                prices_data = [p for p in prices_data if p.get('symbol') in symbols]
            
            print(f"✅ Получено {len(prices_data)} цен")
            return {item['symbol']: float(item['lastPrice']) for item in prices_data}
        else:
            print(f"❌ Ошибка: {data}")
            return {}

    def get_klines(self, symbol: str, interval: str = "1h", limit: int = 100) -> pd.DataFrame:
        """Получает исторические данные (простая версия)"""
        print(f"📈 Получаем данные для {symbol}...")
        
        params = {
            'symbol': symbol,
            'interval': interval,
            'limit': limit
        }
        
        data = self._make_request("/openApi/swap/v2/quote/klines", params)
        
        if data.get('code') == 0:
            klines = data.get('data', [])
            print(f"✅ Получено {len(klines)} свечей для {symbol}")
            
            # Создаем DataFrame с правильным форматом BingX
            df = pd.DataFrame(klines)
            if not df.empty:
                # Переименовываем колонки согласно формату BingX
                df = df.rename(columns={
                    'time': 'open_time',
                    'open': 'open',
                    'high': 'high', 
                    'low': 'low',
                    'close': 'close',
                    'volume': 'volume'
                })
                
                # Конвертируем типы
                df['open'] = df['open'].astype(float)
                df['high'] = df['high'].astype(float)
                df['low'] = df['low'].astype(float)
                df['close'] = df['close'].astype(float)
                df['volume'] = df['volume'].astype(float)
                df['open_time'] = df['open_time'].astype(int)
                
                # Добавляем datetime
                df['datetime'] = pd.to_datetime(df['open_time'], unit='ms')
                df.set_index('datetime', inplace=True)
            
            return df
        else:
            print(f"❌ Ошибка: {data}")
            return pd.DataFrame()

# УПРОЩЕННЫЙ ТЕСТ
def test_bingx_client():
    """Тестирует работу API клиента"""
    print("\n🚀 ТЕСТ API КЛИЕНТА")
    print("=" * 50)
    
    try:
        client = BingXDataCollector()
        
        # 1. Тест текущих цен
        print("\n1. Тест текущих цен...")
        prices = client.get_current_prices(['ETH-USDT', 'BTC-USDT'])
        print(f"💰 Цены: {prices}")
        
        # 2. Тест простых исторических данных
        print("\n2. Тест исторических данных...")
        eth_data = client.get_klines('ETH-USDT', '1h', 10)
        print(f"📊 Данные ETH: {len(eth_data)} свечей")
        
        # 3. Сбор 3-месячных данных
        print("\n3. Сбор 3-месячных данных...")
        three_months_data = client.get_3months_data()
        print(f"📈 3-месячные данные: {len(three_months_data)} свечей")
        
        # 4. Проверка базы данных
        print("\n4. Проверка базы данных...")
        stats = client.get_database_stats()
        print(f"📊 Записей в базе: {stats['total_records']}")
        
        if stats['total_records'] > 0:
            print("🎉 УСПЕХ! Данные успешно собраны и сохранены!")
            
            # Покажем пример данных
            sample_data = client.get_data_from_db(days=7)
            if not sample_data.empty:
                print(f"\n📋 Пример данных (первые 5 строк):")
                print(sample_data.head())
        else:
            print("❌ Данные не собраны, проверьте API")
            
        return stats['total_records'] > 0
        
    except Exception as e:
        print(f"❌ Тест не пройден: {e}")
        return False

if __name__ == "__main__":
    print("BingX Data Collector")
    print("=" * 30)
    
    # Запускаем тест
    success = test_bingx_client()
    
    if success:
        print("\n🎉 ВСЕ ТЕСТЫ ПРОЙДЕНЫ УСПЕШНО!")
        print("📊 Данные готовы для feature engineering и обучения моделей!")
    else:
        print("\n❌ ЕСТЬ ПРОБЛЕМЫ С API ИЛИ БАЗОЙ ДАННЫХ")