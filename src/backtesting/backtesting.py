# backtesting_working.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import pickle
import os

class WorkingBacktester:
    """Рабочий бэктестинг с активной торговой стратегией"""
    
    def __init__(self, initial_capital=10000, transaction_cost=0.001):
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        
    def create_realistic_test_data(self):
        """Создание реалистичных тестовых данных с трендами и волатильностью"""
        print("🎯 СОЗДАНИЕ РЕАЛИСТИЧНЫХ ТЕСТОВЫХ ДАННЫХ...")
        
        base_price = 3000  # Начальная цена ETH
        results = []
        
        for week in range(1, 9):
            # Создаем временные метки для недели
            start_date = datetime.now() - timedelta(weeks=9-week)
            dates = pd.date_range(start=start_date, periods=168, freq='1h')
            
            # Создаем тренд + шум + волатильность
            np.random.seed(week)
            
            # Базовый тренд (небольшой рост)
            trend = np.linspace(0, 0.02, 168)  # 2% рост за неделю
            
            # Сезонность (внутридневные колебания)
            hour_of_day = np.array([d.hour for d in dates])
            seasonality = 0.001 * np.sin(2 * np.pi * hour_of_day / 24)
            
            # Волатильность (высокая в определенные часы)
            volatility = np.random.normal(0, 0.003, 168)  # 0.3% волатильность в час
            
            # Объединяем компоненты
            returns = trend + seasonality + volatility
            prices = base_price * np.cumprod(1 + returns)
            
            # Создаем прогнозы с разной точностью
            forecast_accuracy = 0.7 + 0.2 * np.random.random()  # 70-90% точность
            forecast_noise = np.random.normal(0, 0.005 * (1 - forecast_accuracy), 168)
            predictions = prices * (1 + forecast_noise)
            
            # Добавляем выбросы в прогнозы (реалистичные ошибки)
            outlier_indices = np.random.choice(168, size=5, replace=False)
            predictions[outlier_indices] = prices[outlier_indices] * (1 + np.random.normal(0, 0.02, 5))
            
            results.append({
                'week_number': week + 8,
                'predictions': pd.Series(predictions, index=dates),
                'actual': pd.Series(prices, index=dates),
                'training_metrics': {'r2': forecast_accuracy},
                'forecast_metrics': {'r2': forecast_accuracy - 0.1}
            })
        
        print(f"✅ Создано реалистичных тестовых данных: {len(results)} недель")
        return results
    
    def aggressive_momentum_strategy(self, current_price, predicted_price, lookback_prices, threshold=0.003):
        """Агрессивная стратегия на основе моментума с учетом истории"""
        # Ожидаемая доходность
        expected_return = (predicted_price - current_price) / current_price
        
        # Моментум на основе последних цен
        if len(lookback_prices) >= 6:
            short_momentum = (current_price - lookback_prices[-6]) / lookback_prices[-6]
            volatility = np.std(np.diff(lookback_prices[-6:]) / lookback_prices[-6:-1])
        else:
            short_momentum = 0
            volatility = 0.005
        
        # Динамический порог на основе волатильности
        dynamic_threshold = threshold + volatility * 0.5
        
        # Условия для сделок
        if expected_return > dynamic_threshold and short_momentum > -0.01:
            return "BUY", expected_return
        elif expected_return < -dynamic_threshold and short_momentum < 0.01:
            return "SELL", expected_return
        else:
            return "HOLD", expected_return
    
    def backtest_aggressive_strategy(self, weekly_results, threshold=0.003, max_risk=0.03):
        """Агрессивный бэктестинг с частыми сделками"""
        print("🚀 ЗАПУСК АГРЕССИВНОГО БЭКТЕСТИНГА...")
        
        portfolio = {
            'cash': self.initial_capital,
            'position': 0,
            'total_value': self.initial_capital,
            'trades': []
        }
        
        all_trades = []
        portfolio_history = []
        price_history = []
        
        for week_idx, week_result in enumerate(weekly_results):
            print(f"\n📊 Неделя {week_result['week_number']}")
            
            try:
                predictions = week_result['predictions']
                actual_prices = week_result['actual']
                
                # Выравниваем данные
                aligned_data = pd.DataFrame({
                    'predicted': predictions,
                    'actual': actual_prices
                }).dropna()
                
                if len(aligned_data) < 10:
                    continue
                
                week_trades = []
                lookback_prices = []
                
                # Торговля каждый час (агрессивная частота)
                for i in range(len(aligned_data) - 1):
                    current_time = aligned_data.index[i]
                    current_price = aligned_data['actual'].iloc[i]
                    predicted_price = aligned_data['predicted'].iloc[i]
                    next_price = aligned_data['actual'].iloc[i + 1]
                    
                    # Сохраняем историю цен для моментума
                    lookback_prices.append(current_price)
                    if len(lookback_prices) > 24:  # Храним только последние 24 часа
                        lookback_prices.pop(0)
                    
                    # Получаем сигнал от агрессивной стратегии
                    action, expected_return = self.aggressive_momentum_strategy(
                        current_price, predicted_price, lookback_prices, threshold
                    )
                    
                    if action != "HOLD":
                        # Исполнение сделки
                        trade_result = self.execute_aggressive_trade(
                            portfolio, action, current_price, next_price, 
                            max_risk, current_time
                        )
                        
                        if trade_result:
                            week_trades.append(trade_result)
                            all_trades.append(trade_result)
                    
                    # Сохраняем историю портфеля
                    portfolio_value = portfolio['cash'] + portfolio['position'] * current_price
                    portfolio_history.append(portfolio_value)
                    price_history.append(current_price)
                
                # Статистика за неделю
                if week_trades:
                    week_pnl = sum(trade['pnl'] for trade in week_trades)
                    week_return = week_pnl / portfolio['total_value'] if portfolio['total_value'] > 0 else 0
                    
                    print(f"  📈 Сделок: {len(week_trades)}")
                    print(f"  💰 PnL за неделю: ${week_pnl:+.2f}")
                    print(f"  📊 Доходность недели: {week_return:+.4f}")
                else:
                    print(f"  ⚠️ Сделок не было")
                
            except Exception as e:
                print(f"❌ Ошибка в неделе {week_result['week_number']}: {e}")
                continue
        
        # Финальная статистика
        final_stats = self.calculate_performance_metrics(portfolio, all_trades, portfolio_history, price_history)
        
        return {
            'portfolio': portfolio,
            'trades': all_trades,
            'portfolio_history': portfolio_history,
            'price_history': price_history,
            'statistics': final_stats
        }
    
    def execute_aggressive_trade(self, portfolio, action, entry_price, exit_price, max_risk, entry_time):
        """Исполнение агрессивной сделки"""
        try:
            position_value = portfolio['total_value'] * max_risk
            quantity = position_value / entry_price
            
            if action == "BUY" and portfolio['cash'] >= position_value:
                # Покупка
                cost = quantity * entry_price * (1 + self.transaction_cost)
                
                portfolio['position'] += quantity
                portfolio['cash'] -= cost
                
                # Расчет PnL при выходе (продажа на следующем шаге)
                exit_value = quantity * exit_price * (1 - self.transaction_cost)
                pnl = exit_value - cost
                
                trade = {
                    'action': 'BUY',
                    'entry_time': entry_time,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'quantity': quantity,
                    'pnl': pnl,
                    'return_pct': pnl / cost,
                    'duration_minutes': 60  # 1 час между сделками
                }
                return trade
                
            elif action == "SELL" and portfolio['position'] >= quantity:
                # Продажа (шорт)
                proceeds = quantity * entry_price * (1 - self.transaction_cost)
                
                portfolio['position'] -= quantity
                portfolio['cash'] += proceeds
                
                # Расчет PnL при выходе (покупка на следующем шаге)
                cover_cost = quantity * exit_price * (1 + self.transaction_cost)
                pnl = proceeds - cover_cost
                
                trade = {
                    'action': 'SELL',
                    'entry_time': entry_time,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'quantity': quantity,
                    'pnl': pnl,
                    'return_pct': pnl / proceeds,
                    'duration_minutes': 60
                }
                return trade
            
            return None
            
        except Exception as e:
            print(f"Ошибка исполнения сделки: {e}")
            return None
    
    def calculate_performance_metrics(self, portfolio, trades, portfolio_history, price_history):
        """Расчет расширенных метрик производительности"""
        final_value = portfolio['cash'] + portfolio['position'] * (price_history[-1] if price_history else 0)
        total_return = (final_value - self.initial_capital) / self.initial_capital
        
        if not trades:
            return self.create_empty_stats(final_value)
        
        # Метрики сделок
        pnls = [trade['pnl'] for trade in trades]
        returns = [trade['return_pct'] for trade in trades]
        
        profitable_trades = len([p for p in pnls if p > 0])
        total_trades = len(trades)
        win_rate = profitable_trades / total_trades
        
        # Risk metrics
        avg_return = np.mean(returns)
        std_return = np.std(returns)
        sharpe_ratio = avg_return / std_return * np.sqrt(365 * 24) if std_return > 0 else 0  # Часовой Sharpe
        
        # Максимальная просадка
        portfolio_array = np.array(portfolio_history)
        peak = np.maximum.accumulate(portfolio_array)
        drawdown = (portfolio_array - peak) / peak
        max_drawdown = np.min(drawdown)
        
        # Profitability metrics
        total_profit = sum([p for p in pnls if p > 0])
        total_loss = abs(sum([p for p in pnls if p < 0]))
        profit_factor = total_profit / total_loss if total_loss > 0 else float('inf')
        
        # Trading intensity
        avg_trade_duration = np.mean([t.get('duration_minutes', 60) for t in trades])
        
        return {
            'initial_capital': self.initial_capital,
            'final_portfolio_value': final_value,
            'total_return': total_return,
            'total_trades': total_trades,
            'profitable_trades': profitable_trades,
            'win_rate': win_rate,
            'average_trade_return': avg_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'profit_factor': profit_factor,
            'avg_trade_duration_minutes': avg_trade_duration,
            'total_profit': total_profit,
            'total_loss': total_loss
        }
    
    def create_empty_stats(self, final_value):
        """Создание статистики когда нет сделок"""
        return {
            'initial_capital': self.initial_capital,
            'final_portfolio_value': final_value,
            'total_return': 0,
            'total_trades': 0,
            'profitable_trades': 0,
            'win_rate': 0,
            'average_trade_return': 0,
            'sharpe_ratio': 0,
            'max_drawdown': 0,
            'profit_factor': 0,
            'avg_trade_duration_minutes': 0,
            'total_profit': 0,
            'total_loss': 0
        }
    
    def generate_detailed_report(self, backtest_results):
        """Генерация детального отчета с визуализацией"""
        stats = backtest_results['statistics']
        trades = backtest_results['trades']
        
        print("\n" + "="*80)
        print("📈 ДЕТАЛЬНЫЙ ОТЧЕТ ПО АГРЕССИВНОМУ БЭКТЕСТИНГУ")
        print("="*80)
        
        print(f"\n💰 КАПИТАЛ:")
        print(f"  Начальный капитал: ${stats['initial_capital']:,.2f}")
        print(f"  Конечная стоимость: ${stats['final_portfolio_value']:,.2f}")
        print(f"  Общая доходность: {stats['total_return']:+.2%}")
        print(f"  Прибыль/Убыток: ${stats['final_portfolio_value'] - stats['initial_capital']:+,.2f}")
        
        if stats['total_trades'] > 0:
            print(f"\n📊 СДЕЛКИ:")
            print(f"  Всего сделок: {stats['total_trades']}")
            print(f"  Прибыльных сделок: {stats['profitable_trades']}")
            print(f"  Win Rate: {stats['win_rate']:.2%}")
            print(f"  Средняя доходность сделки: {stats['average_trade_return']:+.2%}")
            print(f"  Средняя длительность сделки: {stats['avg_trade_duration_minutes']:.1f} мин")
            
            print(f"\n🎯 РИСК-МЕТРИКИ:")
            print(f"  Коэффициент Шарпа: {stats['sharpe_ratio']:.2f}")
            print(f"  Максимальная просадка: {stats['max_drawdown']:+.2%}")
            print(f"  Profit Factor: {stats['profit_factor']:.2f}")
            
            print(f"\n💵 ПРИБЫЛЬНОСТЬ:")
            print(f"  Общая прибыль: ${stats['total_profit']:+,.2f}")
            print(f"  Общий убыток: ${stats['total_loss']:+,.2f}")
            print(f"  Чистая прибыль: ${stats['total_profit'] - stats['total_loss']:+,.2f}")
            
            # Анализ лучших/худших сделок
            if trades:
                best_trade = max(trades, key=lambda x: x['return_pct'])
                worst_trade = min(trades, key=lambda x: x['return_pct'])
                
                print(f"\n🏆 ЛУЧШАЯ СДЕЛКА:")
                print(f"  Доходность: {best_trade['return_pct']:+.2%}")
                print(f"  Прибыль: ${best_trade['pnl']:+,.2f}")
                
                print(f"📉 ХУДШАЯ СДЕЛКА:")
                print(f"  Доходность: {worst_trade['return_pct']:+.2%}")
                print(f"  Убыток: ${worst_trade['pnl']:+,.2f}")
        else:
            print(f"\n⚠️ СДЕЛОК НЕ БЫЛО")
            print(f"  Стратегия не генерировала торговых сигналов")
            print(f"  Попробуйте уменьшить порог threshold или увеличить max_risk")

def main():
    """Главная функция рабочего бэктестинга"""
    try:
        # Инициализация
        backtester = WorkingBacktester(
            initial_capital=10000,
            transaction_cost=0.001
        )
        
        # Создание реалистичных тестовых данных
        test_data = backtester.create_realistic_test_data()
        
        # Запуск агрессивного бэктестинга
        results = backtester.backtest_aggressive_strategy(
            test_data, 
            threshold=0.002,  # Низкий порог для большего количества сделок
            max_risk=0.03     # 3% риска на сделку
        )
        
        # Генерация отчета
        backtester.generate_detailed_report(results)
        
        print(f"\n✅ Бэктестинг завершен!")
        
    except Exception as e:
        print(f"❌ Ошибка бэктестинга: {e}")
        import traceback
        print(traceback.format_exc())

if __name__ == "__main__":
    main()