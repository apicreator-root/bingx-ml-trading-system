# database/scheduled_updater.py
import schedule
import asyncio
import time
from datetime import datetime
from api.bingx_client import BingXDataCollector

class DataUpdater:
    def __init__(self):
        self.client = BingXDataCollector()
    
    def weekly_update(self):
        """Еженедельное обновление по понедельникам 00:00"""
        print(f"\n🔄 {datetime.now()}: Запуск еженедельного обновления...")
        
        try:
            # Получаем последнюю дату из базы
            stats = self.client.get_database_stats()
            last_date = stats.get('date_range', {}).get('max')
            
            if last_date:
                print(f"📅 Последняя запись в базе: {last_date}")
                
                # Собираем данные с последней даты
                days_since_last = (datetime.now() - last_date).days
                if days_since_last > 0:
                    new_data = self.client.get_historical_klines(
                        symbol="ETH-USDT",
                        interval="1h",
                        days=min(days_since_last, 7)  # Макс 7 дней для обновления
                    )
                    self.client.save_to_database(new_data)
                    print(f"✅ Добавлено {len(new_data)} новых записей")
                else:
                    print("✅ База данных уже актуальна")
            else:
                print("ℹ️ База данных пуста, требуется первоначальное заполнение")
                
        except Exception as e:
            print(f"❌ Ошибка при обновлении: {e}")
    
    def setup_scheduler(self):
        """Настройка расписания"""
        schedule.every().monday.at("00:00").do(self.weekly_update)
        print("⏰ Планировщик обновлений настроен (каждый понедельник в 00:00)")
        
        # Также обновляем каждые 24 часа для тестирования
        schedule.every(24).hours.do(self.weekly_update)
        
        # Бесконечный цикл для планировщика
        while True:
            schedule.run_pending()
            time.sleep(60)  # Проверка каждую минуту

def start_scheduler():
    """Запуск планировщика обновлений"""
    updater = DataUpdater()
    updater.setup_scheduler()

if __name__ == "__main__":
    # Для тестирования можно запустить сразу обновление
    updater = DataUpdater()
    updater.weekly_update()