# profitable_backtesting.py
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import logging

class ProfitableBacktester:
    """Бэктестинг с прибыльными стратегиями"""
    
    def __init__(self, initial_capital=10000, transaction_cost=0.001):
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.logger = logging.getLogger(__name__)
    
    def backtest_direction_strategy(self, results_file):
        """Стратегия на основе ПРАВИЛЬНОГО предсказания направления"""
        try:
            with open(results_file, 'rb') as f:
                weekly_results = pickle.load(f)
            
            self.logger.info(f"📊 Загружено {len(weekly_results)} недель")
            
            portfolio = {
                'cash': self.initial_capital,
                'position': 0.0,
                'total_value': self.initial_capital,
                'trades': []
            }
            
            all_trades = []
            portfolio_history = [self.initial_capital]
            
            for week_result in weekly_results:
                try:
                    if 'predictions' not in week_result or 'actual' not in week_result:
                        continue
                    
                    predictions = week_result['predictions']
                    actual_prices = week_result['actual']
                    
                    # Выравнивание данных
                    aligned_data = pd.DataFrame({
                        'predicted': predictions,
                        'actual': actual_prices
                    }).dropna()
                    
                    if len(aligned_data) < 10:
                        continue
                    
                    week_trades = self.trade_on_direction(aligned_data, portfolio, week_result['week_number'])
                    all_trades.extend(week_trades)
                    
                    # Обновление стоимости портфеля
                    current_value = portfolio['cash'] + portfolio['position'] * aligned_data['actual'].iloc[-1]
                    portfolio_history.append(current_value)
                    
                    week_pnl = sum(trade['pnl'] for trade in week_trades)
                    direction_accuracy = week_result.get('forecast_metrics', {}).get('direction_accuracy', 0)
                    
                    self.logger.info(f"📈 Неделя {week_result['week_number']}: {len(week_trades)} сделок, PnL: ${week_pnl:+.2f}, Direction: {direction_accuracy:.2%}")
                    
                except Exception as e:
                    self.logger.warning(f"⚠️ Ошибка в неделе: {e}")
                    continue
            
            # Расчет метрик
            stats = self.calculate_profitable_metrics(portfolio, all_trades, portfolio_history)
            
            return {
                'portfolio': portfolio,
                'trades': all_trades,
                'portfolio_history': portfolio_history,
                'statistics': stats
            }
            
        except Exception as e:
            self.logger.error(f"❌ Ошибка бэктестинга: {e}")
            return None
    
    def trade_on_direction(self, data, portfolio, week_number):
        """Торговля на основе предсказания направления"""
        trades = []
        
        for i in range(len(data) - 1):
            current_price = data['actual'].iloc[i]
            next_price = data['actual'].iloc[i + 1]
            predicted_price = data['predicted'].iloc[i]
            
            # Предсказание направления
            predicted_direction = predicted_price > current_price
            actual_direction = next_price > current_price
            
            # Торгуем только если уверены в направлении
            price_change_pct = abs(predicted_price - current_price) / current_price
            
            if price_change_pct > 0.003:  # Порог 0.3%
                if predicted_direction and portfolio['cash'] > 100:  # BUY
                    trade_pnl = self.execute_simple_trade(portfolio, 'BUY', current_price, next_price)
                    if trade_pnl is not None:
                        trades.append({
                            'week': week_number,
                            'action': 'BUY',
                            'entry_price': current_price,
                            'exit_price': next_price,
                            'pnl': trade_pnl,
                            'predicted_direction': predicted_direction,
                            'actual_direction': actual_direction,
                            'correct': predicted_direction == actual_direction
                        })
                
                elif not predicted_direction and portfolio['position'] > 0:  # SELL
                    trade_pnl = self.execute_simple_trade(portfolio, 'SELL', current_price, next_price)
                    if trade_pnl is not None:
                        trades.append({
                            'week': week_number,
                            'action': 'SELL', 
                            'entry_price': current_price,
                            'exit_price': next_price,
                            'pnl': trade_pnl,
                            'predicted_direction': predicted_direction,
                            'actual_direction': actual_direction,
                            'correct': predicted_direction == actual_direction
                        })
        
        return trades
    
    def execute_simple_trade(self, portfolio, action, entry_price, exit_price):
        """Простое исполнение сделки"""
        try:
            position_size = portfolio['total_value'] * 0.05  # 5% портфеля
            
            if action == 'BUY':
                quantity = position_size / entry_price
                cost = quantity * entry_price * (1 + self.transaction_cost)
                
                if portfolio['cash'] >= cost:
                    portfolio['position'] += quantity
                    portfolio['cash'] -= cost
                    
                    # Продажа на следующем шаге
                    exit_value = quantity * exit_price * (1 - self.transaction_cost)
                    pnl = exit_value - cost
                    
                    # Возврат в кэш
                    portfolio['position'] -= quantity
                    portfolio['cash'] += exit_value
                    
                    return pnl
            
            elif action == 'SELL':
                quantity = min(portfolio['position'], position_size / entry_price)
                if quantity > 0:
                    proceeds = quantity * entry_price * (1 - self.transaction_cost)
                    portfolio['position'] -= quantity
                    portfolio['cash'] += proceeds
                    
                    # Покупка на следующем шаге  
                    cover_cost = quantity * exit_price * (1 + self.transaction_cost)
                    pnl = proceeds - cover_cost
                    
                    portfolio['position'] += quantity
                    portfolio['cash'] -= cover_cost
                    
                    return pnl
                    
        except Exception as e:
            self.logger.warning(f"Ошибка сделки: {e}")
        
        return None
    
    def calculate_profitable_metrics(self, portfolio, trades, portfolio_history):
        """Расчет метрик прибыльности"""
        final_value = portfolio['total_value']
        total_return = (final_value - self.initial_capital) / self.initial_capital
        
        if not trades:
            return {'total_return': 0, 'total_trades': 0, 'win_rate': 0}
        
        pnls = [trade['pnl'] for trade in trades]
        total_pnl = sum(pnls)
        
        profitable_trades = len([p for p in pnls if p > 0])
        win_rate = profitable_trades / len(trades)
        
        # Анализ правильности направления
        correct_directions = len([t for t in trades if t.get('correct', False)])
        direction_accuracy = correct_directions / len(trades) if trades else 0
        
        return {
            'initial_capital': self.initial_capital,
            'final_portfolio_value': final_value,
            'total_return': total_return,
            'total_pnl': total_pnl,
            'total_trades': len(trades),
            'profitable_trades': profitable_trades,
            'win_rate': win_rate,
            'direction_accuracy': direction_accuracy,
            'avg_trade_pnl': np.mean(pnls) if pnls else 0
        }

def main():
    """Главная функция прибыльного бэктестинга"""
    try:
        logging.basicConfig(level=logging.INFO)
        
        backtester = ProfitableBacktester(initial_capital=10000)
        
        # Тестируем на последних результатах
        results_files = [
            "weekly_results_with_predictions/results_20251007_1111.pkl",
            "weekly_results_modern_fixed/results_modern_fixed_*.pkl"  # Будем искать новые
        ]
        
        for results_file in results_files:
            if '*' in results_file:
                # Ищем последний файл
                import glob
                files = glob.glob(results_file)
                if files:
                    results_file = max(files, key=os.path.getctime)
                else:
                    continue
            
            if os.path.exists(results_file):
                print(f"\n🎯 ТЕСТИРОВАНИЕ СТРАТЕГИИ НА ОСНОВЕ НАПРАВЛЕНИЯ")
                print(f"📁 Файл: {results_file}")
                print("="*50)
                
                results = backtester.backtest_direction_strategy(results_file)
                
                if results and results['statistics']:
                    stats = results['statistics']
                    
                    print(f"📊 РЕЗУЛЬТАТЫ:")
                    print(f"   Доходность: {stats['total_return']:+.2%}")
                    print(f"   PnL: ${stats['total_pnl']:+,.2f}")
                    print(f"   Сделок: {stats['total_trades']}")
                    print(f"   Win Rate: {stats['win_rate']:.2%}")
                    print(f"   Точность направления: {stats['direction_accuracy']:.2%}")
                    print(f"   Средний PnL сделки: ${stats['avg_trade_pnl']:+.2f}")
                    
                    if stats['total_return'] > 0:
                        print("🎉 СТРАТЕГИЯ ПРИБЫЛЬНА!")
                    else:
                        print("💥 СТРАТЕГИЯ УБЫТОЧНА")
                
                break
        else:
            print("❌ Файлы результатов не найдены")
            print("Сначала запустите weekly_expanding_modern_fixed_final.py")
            
    except Exception as e:
        print(f"❌ Ошибка бэктестинга: {e}")
        import traceback
        print(traceback.format_exc())

if __name__ == "__main__":
    main()