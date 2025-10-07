# profitable_strategy_backtesting.py
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import logging

class ProfitableStrategyBacktester:
    """ПРИБЫЛЬНЫЙ бэктестинг с умной стратегией"""
    
    def __init__(self, initial_capital=10000, transaction_cost=0.001):
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.logger = logging.getLogger(__name__)
    
    def backtest_smart_strategy(self, results_file):
        """УМНАЯ стратегия на основе КАЧЕСТВА прогнозов"""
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
            weekly_stats = []
            
            for week_result in weekly_results:
                try:
                    if 'predictions' not in week_result or 'actual' not in week_result:
                        continue
                    
                    predictions = week_result['predictions']
                    actual_prices = week_result['actual']
                    week_number = week_result['week_number']
                    r2_score = week_result.get('forecast_metrics', {}).get('r2', 0)
                    direction_accuracy = week_result.get('forecast_metrics', {}).get('direction_accuracy', 0)
                    
                    # ВЫБОР СТРАТЕГИИ на основе качества прогнозов
                    if r2_score > 0.7 and direction_accuracy > 0.52:
                        strategy = 'aggressive'
                    elif r2_score > 0.5 and direction_accuracy > 0.50:
                        strategy = 'moderate' 
                    else:
                        strategy = 'conservative'
                    
                    # Выравнивание данных
                    aligned_data = pd.DataFrame({
                        'predicted': predictions,
                        'actual': actual_prices
                    }).dropna()
                    
                    if len(aligned_data) < 10:
                        continue
                    
                    week_trades, week_pnl = self.execute_smart_week_trading(
                        aligned_data, portfolio, strategy, week_number, r2_score, direction_accuracy
                    )
                    
                    all_trades.extend(week_trades)
                    
                    # Обновление стоимости портфеля
                    current_value = portfolio['cash'] + portfolio['position'] * aligned_data['actual'].iloc[-1]
                    portfolio_history.append(current_value)
                    
                    weekly_stats.append({
                        'week': week_number,
                        'strategy': strategy,
                        'trades': len(week_trades),
                        'pnl': week_pnl,
                        'r2': r2_score,
                        'direction_accuracy': direction_accuracy,
                        'portfolio_value': current_value
                    })
                    
                    self.logger.info(f"📈 Неделя {week_number} ({strategy}): {len(week_trades)} сделок, PnL: ${week_pnl:+.2f}, R²: {r2_score:.3f}, Direction: {direction_accuracy:.2%}")
                    
                except Exception as e:
                    self.logger.warning(f"⚠️ Ошибка в неделе {week_result.get('week_number', 'N/A')}: {e}")
                    continue
            
            # Расчет метрик
            stats = self.calculate_smart_metrics(portfolio, all_trades, portfolio_history, weekly_stats)
            
            return {
                'portfolio': portfolio,
                'trades': all_trades,
                'portfolio_history': portfolio_history,
                'weekly_stats': weekly_stats,
                'statistics': stats
            }
            
        except Exception as e:
            self.logger.error(f"❌ Ошибка бэктестинга: {e}")
            return None
    
    def execute_smart_week_trading(self, data, portfolio, strategy, week_number, r2_score, direction_accuracy):
        """УМНОЕ исполнение торговли за неделю на основе качества прогнозов"""
        trades = []
        total_week_pnl = 0
        
        # НАСТРОЙКИ СТРАТЕГИИ на основе качества
        if strategy == 'aggressive':
            threshold = 0.004  # 0.4%
            position_size = 0.08  # 8% портфеля
            min_confidence = 0.6
        elif strategy == 'moderate':
            threshold = 0.006  # 0.6%
            position_size = 0.05  # 5% портфеля
            min_confidence = 0.55
        else:  # conservative
            threshold = 0.008  # 0.8%
            position_size = 0.03  # 3% портфеля
            min_confidence = 0.52
        
        for i in range(len(data) - 1):
            current_price = data['actual'].iloc[i]
            next_price = data['actual'].iloc[i + 1]
            predicted_price = data['predicted'].iloc[i]
            
            # Расчет ожидаемой доходности и уверенности
            expected_return = (predicted_price - current_price) / current_price
            confidence = min(abs(expected_return) / threshold, 1.0)
            
            # УСЛОВИЯ ДЛЯ СДЕЛКИ
            if confidence > min_confidence and abs(expected_return) > threshold:
                if expected_return > 0 and portfolio['cash'] > 100:  # BUY
                    trade_pnl = self.execute_confident_trade(
                        portfolio, 'BUY', current_price, next_price, position_size, confidence
                    )
                    if trade_pnl is not None:
                        trades.append({
                            'week': week_number,
                            'action': 'BUY',
                            'entry_price': current_price,
                            'exit_price': next_price,
                            'pnl': trade_pnl,
                            'confidence': confidence,
                            'expected_return': expected_return,
                            'strategy': strategy
                        })
                        total_week_pnl += trade_pnl
                
                elif expected_return < 0 and portfolio['position'] > 0:  # SELL
                    trade_pnl = self.execute_confident_trade(
                        portfolio, 'SELL', current_price, next_price, position_size, confidence
                    )
                    if trade_pnl is not None:
                        trades.append({
                            'week': week_number,
                            'action': 'SELL',
                            'entry_price': current_price,
                            'exit_price': next_price, 
                            'pnl': trade_pnl,
                            'confidence': confidence,
                            'expected_return': expected_return,
                            'strategy': strategy
                        })
                        total_week_pnl += trade_pnl
        
        return trades, total_week_pnl
    
    def execute_confident_trade(self, portfolio, action, entry_price, exit_price, position_size, confidence):
        """Исполнение УВЕРЕННОЙ сделки"""
        try:
            # Размер позиции с учетом уверенности
            adjusted_position_size = position_size * confidence
            trade_amount = portfolio['total_value'] * adjusted_position_size
            
            if action == 'BUY':
                quantity = trade_amount / entry_price
                cost = quantity * entry_price
                fee = cost * self.transaction_cost
                total_cost = cost + fee
                
                if portfolio['cash'] >= total_cost:
                    # ПОКУПКА
                    portfolio['position'] += quantity
                    portfolio['cash'] -= total_cost
                    
                    # ПРОДАЖА на следующем шаге
                    exit_value = quantity * exit_price
                    exit_fee = exit_value * self.transaction_cost
                    net_proceeds = exit_value - exit_fee
                    
                    # Расчет PnL
                    pnl = net_proceeds - cost - fee - exit_fee
                    
                    # Возврат в кэш
                    portfolio['position'] -= quantity
                    portfolio['cash'] += net_proceeds
                    
                    return pnl
            
            elif action == 'SELL':
                quantity = min(portfolio['position'], trade_amount / entry_price)
                if quantity > 0:
                    # ПРОДАЖА
                    proceeds = quantity * entry_price
                    fee = proceeds * self.transaction_cost
                    net_proceeds = proceeds - fee
                    
                    portfolio['position'] -= quantity
                    portfolio['cash'] += net_proceeds
                    
                    # ПОКУПКА на следующем шаге
                    cover_cost = quantity * exit_price
                    cover_fee = cover_cost * self.transaction_cost
                    total_cover_cost = cover_cost + cover_fee
                    
                    # Расчет PnL
                    pnl = net_proceeds - cover_cost - fee - cover_fee
                    
                    # Возврат позиции
                    portfolio['position'] += quantity
                    portfolio['cash'] -= total_cover_cost
                    
                    return pnl
                    
        except Exception as e:
            self.logger.warning(f"Ошибка уверенной сделки: {e}")
        
        return None
    
    def calculate_smart_metrics(self, portfolio, trades, portfolio_history, weekly_stats):
        """Расчет УМНЫХ метрик"""
        final_value = portfolio['total_value']
        total_return = (final_value - self.initial_capital) / self.initial_capital
        
        if not trades:
            return self.create_smart_empty_stats(final_value)
        
        # Метрики сделок
        pnls = [trade['pnl'] for trade in trades]
        total_pnl = sum(pnls)
        
        profitable_trades = len([p for p in pnls if p > 0])
        win_rate = profitable_trades / len(trades)
        
        # Анализ по стратегиям
        aggressive_trades = [t for t in trades if t.get('strategy') == 'aggressive']
        moderate_trades = [t for t in trades if t.get('strategy') == 'moderate']
        conservative_trades = [t for t in trades if t.get('strategy') == 'conservative']
        
        # Risk metrics
        returns = [trade['pnl'] / (portfolio['total_value'] * 0.05) for trade in trades]  # Нормализованная доходность
        avg_return = np.mean(returns) if returns else 0
        std_return = np.std(returns) if returns else 0
        sharpe_ratio = avg_return / std_return * np.sqrt(365 * 24) if std_return > 0 else 0
        
        # Максимальная просадка
        portfolio_array = np.array(portfolio_history)
        if len(portfolio_array) > 0:
            peak = np.maximum.accumulate(portfolio_array)
            drawdown = (portfolio_array - peak) / peak
            max_drawdown = np.min(drawdown) if len(drawdown) > 0 else 0
        else:
            max_drawdown = 0
        
        # Profitability
        total_profit = sum([p for p in pnls if p > 0])
        total_loss = abs(sum([p for p in pnls if p < 0]))
        profit_factor = total_profit / total_loss if total_loss > 0 else float('inf')
        
        # Анализ уверенности
        confidences = [t.get('confidence', 0) for t in trades]
        avg_confidence = np.mean(confidences) if confidences else 0
        
        return {
            'initial_capital': self.initial_capital,
            'final_portfolio_value': final_value,
            'total_return': total_return,
            'total_pnl': total_pnl,
            'total_trades': len(trades),
            'aggressive_trades': len(aggressive_trades),
            'moderate_trades': len(moderate_trades),
            'conservative_trades': len(conservative_trades),
            'profitable_trades': profitable_trades,
            'win_rate': win_rate,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'profit_factor': profit_factor,
            'avg_trade_return': avg_return,
            'avg_confidence': avg_confidence,
            'total_profit': total_profit,
            'total_loss': total_loss
        }
    
    def create_smart_empty_stats(self, final_value):
        """Создание пустой статистики"""
        return {
            'initial_capital': self.initial_capital,
            'final_portfolio_value': final_value,
            'total_return': 0,
            'total_pnl': 0,
            'total_trades': 0,
            'aggressive_trades': 0,
            'moderate_trades': 0,
            'conservative_trades': 0,
            'profitable_trades': 0,
            'win_rate': 0,
            'sharpe_ratio': 0,
            'max_drawdown': 0,
            'profit_factor': 0,
            'avg_trade_return': 0,
            'avg_confidence': 0,
            'total_profit': 0,
            'total_loss': 0
        }

def main():
    """Главная функция прибыльного бэктестинга"""
    try:
        logging.basicConfig(level=logging.INFO)
        
        backtester = ProfitableStrategyBacktester(initial_capital=10000)
        
        # Тестируем на последних результатах
        results_files = [
            "weekly_results_final_fixed/results_final_20251007_1209.pkl",
            "weekly_results_with_predictions/results_20251007_1111.pkl"
        ]
        
        for results_file in results_files:
            if os.path.exists(results_file):
                print(f"\n🎯 ЗАПУСК УМНОЙ СТРАТЕГИИ БЭКТЕСТИНГА")
                print(f"📁 Файл: {results_file}")
                print("="*60)
                
                results = backtester.backtest_smart_strategy(results_file)
                
                if results and results['statistics']:
                    stats = results['statistics']
                    weekly_stats = results.get('weekly_stats', [])
                    
                    print(f"📊 ОБЩИЕ РЕЗУЛЬТАТЫ:")
                    print(f"   💰 Доходность: {stats['total_return']:+.2%}")
                    print(f"   💵 PnL: ${stats['total_pnl']:+,.2f}")
                    print(f"   📈 Сделок: {stats['total_trades']}")
                    print(f"   🎯 Win Rate: {stats['win_rate']:.2%}")
                    print(f"   📊 Sharpe Ratio: {stats['sharpe_ratio']:.2f}")
                    print(f"   📉 Макс. просадка: {stats['max_drawdown']:+.2%}")
                    print(f"   🔧 Profit Factor: {stats['profit_factor']:.2f}")
                    print(f"   💪 Средняя уверенность: {stats['avg_confidence']:.2f}")
                    
                    # Анализ по стратегиям
                    print(f"\n🎯 АНАЛИЗ ПО СТРАТЕГИЯМ:")
                    print(f"   🚀 Агрессивных сделок: {stats['aggressive_trades']}")
                    print(f"   ⚖️ Умеренных сделок: {stats['moderate_trades']}")
                    print(f"   🛡️ Консервативных сделок: {stats['conservative_trades']}")
                    
                    # Анализ недель
                    if weekly_stats:
                        print(f"\n📅 АНАЛИЗ НЕДЕЛЬ:")
                        for week in weekly_stats:
                            symbol = "🟢" if week['pnl'] > 0 else "🔴"
                            print(f"   {symbol} Неделя {week['week']} ({week['strategy']}): PnL ${week['pnl']:+.2f}, R²: {week['r2']:.3f}")
                    
                    # ИТОГ
                    if stats['total_return'] > 0:
                        print(f"\n🎉 СТРАТЕГИЯ ПРИБЫЛЬНА! 🎉")
                        print(f"💰 Общая прибыль: ${stats['total_pnl']:+,.2f}")
                    else:
                        print(f"\n💥 СТРАТЕГИЯ УБЫТОЧНА")
                        print(f"📉 Общий убыток: ${stats['total_pnl']:+,.2f}")
                    
                    # Рекомендации
                    print(f"\n💡 РЕКОМЕНДАЦИИ:")
                    if stats['win_rate'] < 0.4:
                        print("   • Увеличить пороги для сделок")
                        print("   • Торговать только в недели с R² > 0.7")
                    if stats['avg_confidence'] < 0.6:
                        print("   • Повысить минимальную уверенность для сделок")
                    if stats['aggressive_trades'] == 0:
                        print("   • Не было агрессивных сделок - возможно, пороги слишком высоки")
                
                break
        else:
            print("❌ Файлы результатов не найдены")
            print("Сначала запустите weekly_expanding_modern_bayesian.py")
            
    except Exception as e:
        print(f"❌ Ошибка бэктестинга: {e}")
        import traceback
        print(traceback.format_exc())

if __name__ == "__main__":
    main()