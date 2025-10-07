# direction_based_backtesting_final.py
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import logging

class FinalDirectionBacktester:
    """ФИНАЛЬНЫЙ бэктестинг с исправлениями для совместимости признаков"""
    
    def __init__(self, initial_capital=10000, transaction_cost=0.001):
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.logger = logging.getLogger(__name__)
    
    def load_final_predictor(self, model_file='direction_models_enhanced.pkl'):
        """Загрузка модели с исправлениями для совместимости"""
        try:
            with open(model_file, 'rb') as f:
                model_data = pickle.load(f)
            
            self.direction_predictor = model_data
            
            # Определяем лучшую модель
            best_model = None
            best_accuracy = 0
            for name, model_info in model_data['models'].items():
                if model_info['accuracy'] > best_accuracy:
                    best_accuracy = model_info['accuracy']
                    best_model = name
            
            self.best_model_name = best_model
            self.logger.info(f"✅ Модель загружена. Используем: {best_model} (accuracy: {best_accuracy:.4f})")
            
            # СОЗДАЕМ МАППИНГ ПРИЗНАКОВ для совместимости
            self.feature_mapping = self.create_feature_mapping(model_data['feature_names'])
            self.logger.info(f"📊 Создано маппингов признаков: {len(self.feature_mapping)}")
            
            return True
        except Exception as e:
            self.logger.error(f"❌ Ошибка загрузки модели: {e}")
            return False
    
    def create_feature_mapping(self, original_features):
        """Создает маппинг между оригинальными признаками и теми, что можем вычислить"""
        mapping = {}
        
        # Базовые признаки, которые мы можем вычислить
        computable_features = {
            'momentum_1h': 'momentum_1h',
            'momentum_6h': 'momentum_6h', 
            'momentum_12h': 'momentum_12h',
            'rsi_14': 'rsi_14',
            'rsi_7': 'rsi_7',
            'rsi_21': 'rsi_21',
            'price_vs_ma_20': 'price_vs_ma_20',
            'price_vs_ma_50': 'price_vs_ma_50',
            'body_size': 'body_size',
            'high_low_ratio': 'high_low_ratio',
            'hour': 'hour',
            'is_weekend': 'is_weekend',
            'hour_sin': 'hour_sin',
            'hour_cos': 'hour_cos'
        }
        
        # Создаем маппинг для каждого оригинального признака
        for feature in original_features:
            if feature in computable_features:
                mapping[feature] = computable_features[feature]
            else:
                # Для отсутствующих признаков используем ближайший аналог или создаем заглушку
                if 'volume' in feature:
                    mapping[feature] = 'volume_placeholder'
                elif 'bb_' in feature:
                    mapping[feature] = 'volatility_placeholder'
                elif 'macd' in feature:
                    mapping[feature] = 'momentum_6h'  # Используем моментум как приближение
                else:
                    mapping[feature] = 'default_placeholder'
        
        return mapping
    
    def create_comprehensive_features(self, data):
        """Создание всеобъемлющих признаков, совместимых с моделью"""
        try:
            features = data.copy()
            
            # 1. Базовые ценовые признаки
            features['momentum_1h'] = features['actual'].pct_change(1)
            features['momentum_6h'] = features['actual'].pct_change(6)
            features['momentum_12h'] = features['actual'].pct_change(12)
            
            # 2. RSI
            features['rsi_14'] = self.calculate_rsi(features['actual'], 14)
            features['rsi_7'] = self.calculate_rsi(features['actual'], 7)
            features['rsi_21'] = self.calculate_rsi(features['actual'], 21)
            
            # 3. Подвижные средние
            features['price_vs_ma_20'] = (features['actual'] - features['actual'].rolling(20).mean()) / features['actual'].rolling(20).mean()
            features['price_vs_ma_50'] = (features['actual'] - features['actual'].rolling(50).mean()) / features['actual'].rolling(50).mean()
            
            # 4. Волатильность (заменитель BB, ATR и т.д.)
            features['volatility_10h'] = features['actual'].pct_change().rolling(10).std()
            features['volatility_20h'] = features['actual'].pct_change().rolling(20).std()
            
            # 5. Свечные паттерны
            if 'open' in features.columns and 'high' in features.columns and 'low' in features.columns:
                features['body_size'] = (features['actual'] - features['open']).abs() / features['actual']
                features['high_low_ratio'] = features['high'] / features['low']
            else:
                # Приближения если данных нет
                features['body_size'] = abs(features['actual'].pct_change(1))
                features['high_low_ratio'] = 1.0 + abs(features['actual'].pct_change(1)) * 2
            
            # 6. Временные признаки
            if hasattr(features.index, 'hour'):
                features['hour'] = features.index.hour
                features['is_weekend'] = (features.index.dayofweek >= 5).astype(int)
                features['hour_sin'] = np.sin(2 * np.pi * features['hour'] / 24)
                features['hour_cos'] = np.cos(2 * np.pi * features['hour'] / 24)
            else:
                # Заглушки для временных признаков
                features['hour'] = 12
                features['is_weekend'] = 0
                features['hour_sin'] = 0.0
                features['hour_cos'] = 1.0
            
            # 7. Заглушки для отсутствующих признаков
            features['volume_placeholder'] = 1.0  # Заменитель объемных признаков
            features['volatility_placeholder'] = features['volatility_10h']  # Заменитель волатильности
            features['default_placeholder'] = 0.0  # Общая заглушка
            
            # 8. Дополнительные признаки на основе прогнозов
            features['prediction_error'] = (features['predicted'] - features['actual']) / features['actual']
            features['prediction_trend'] = features['predicted'].pct_change(3)
            
            # Заполняем NaN
            features = features.fillna(0)
            
            # Ограничиваем экстремальные значения
            for col in features.select_dtypes(include=[np.number]).columns:
                features[col] = features[col].clip(-10, 10)
            
            self.logger.info(f"📊 Создано признаков: {len(features.columns)}")
            return features
            
        except Exception as e:
            self.logger.error(f"❌ Ошибка создания признаков: {e}")
            return pd.DataFrame()
    
    def calculate_rsi(self, prices, period=14):
        """Расчет RSI"""
        try:
            delta = prices.diff()
            gain = (delta.where(delta > 0, 0)).fillna(0)
            loss = (-delta.where(delta < 0, 0)).fillna(0)
            
            avg_gain = gain.rolling(window=period, min_periods=1).mean()
            avg_loss = loss.rolling(window=period, min_periods=1).mean()
            
            rs = avg_gain / avg_loss.replace(0, 0.001)
            rsi = 100 - (100 / (1 + rs))
            return rsi.fillna(50)
        except:
            return pd.Series([50] * len(prices), index=prices.index)
    
    def predict_with_mapped_features(self, features_df):
        """Предсказание с использованием маппинга признаков"""
        try:
            model_info = self.direction_predictor['models'][self.best_model_name]
            model = model_info['model']
            original_features = self.direction_predictor['feature_names']
            
            # СОЗДАЕМ СОВМЕСТИМЫЙ НАБОР ПРИЗНАКОВ
            compatible_features = pd.DataFrame(index=features_df.index)
            
            for original_feature in original_features:
                mapped_feature = self.feature_mapping[original_feature]
                
                if mapped_feature in features_df.columns:
                    compatible_features[original_feature] = features_df[mapped_feature]
                else:
                    # Если признак все еще отсутствует, используем заглушку
                    compatible_features[original_feature] = 0.0
            
            # Для logistic regression используем scaler если он есть
            if self.best_model_name == 'logistic_regression' and 'scaler' in self.direction_predictor:
                scaler = self.direction_predictor['scaler']
                try:
                    X_scaled = scaler.transform(compatible_features)
                    probabilities = model.predict_proba(X_scaled)[:, 1]
                except:
                    # Если scaler не работает, используем модель без масштабирования
                    self.logger.warning("⚠️ Scaler не работает, используем модель без масштабирования")
                    probabilities = model.predict_proba(compatible_features)[:, 1]
            else:
                # Для других моделей масштабирование не требуется
                probabilities = model.predict_proba(compatible_features)[:, 1]
            
            # Преобразование в направление и уверенность
            directions = (probabilities > 0.5).astype(int)
            confidences = np.where(directions == 1, probabilities, 1 - probabilities)
            
            self.logger.info(f"✅ Успешное предсказание: {len(directions)} направлений")
            return directions, confidences, probabilities
            
        except Exception as e:
            self.logger.error(f"❌ Ошибка предсказания: {e}")
            return None, None, None
    
    def backtest_final_strategy(self, results_file, min_confidence=0.6):
        """Финальный бэктестинг с исправленной совместимостью"""
        try:
            with open(results_file, 'rb') as f:
                weekly_results = pickle.load(f)
            
            self.logger.info(f"📊 Загружено {len(weekly_results)} недель")
            
            # Загрузка модели
            if not hasattr(self, 'direction_predictor'):
                if not self.load_final_predictor():
                    return None
            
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
                    week_number = week_result['week_number']
                    
                    # Создаем DataFrame
                    aligned_data = pd.DataFrame({
                        'predicted': predictions,
                        'actual': actual_prices
                    }).dropna()
                    
                    if len(aligned_data) < 10:
                        continue
                    
                    # Добавляем дополнительные колонки если есть
                    for col in ['open', 'high', 'low']:
                        if col in week_result:
                            aligned_data[col] = week_result[col][:len(aligned_data)]
                    
                    # Создаем всеобъемлющие признаки
                    features_df = self.create_comprehensive_features(aligned_data)
                    
                    if features_df.empty:
                        continue
                    
                    # Предсказание направления с маппингом признаков
                    directions, confidences, probabilities = self.predict_with_mapped_features(features_df)
                    
                    if directions is None:
                        continue
                    
                    # Торговля
                    week_trades, week_pnl = self.execute_final_trading(
                        aligned_data, directions, confidences, portfolio, week_number, min_confidence
                    )
                    
                    all_trades.extend(week_trades)
                    
                    # Обновление стоимости портфеля
                    current_value = portfolio['cash'] + portfolio['position'] * aligned_data['actual'].iloc[-1]
                    portfolio_history.append(current_value)
                    
                    self.logger.info(f"📈 Неделя {week_number}: {len(week_trades)} сделок, PnL: ${week_pnl:+.2f}")
                    
                except Exception as e:
                    self.logger.warning(f"⚠️ Ошибка в неделе {week_result.get('week_number', 'N/A')}: {e}")
                    continue
            
            # Расчет метрик
            stats = self.calculate_final_metrics(portfolio, all_trades, portfolio_history)
            
            return {
                'portfolio': portfolio,
                'trades': all_trades,
                'portfolio_history': portfolio_history,
                'statistics': stats
            }
            
        except Exception as e:
            self.logger.error(f"❌ Ошибка бэктестинга: {e}")
            return None
    
    def execute_final_trading(self, data, directions, confidences, portfolio, week_number, min_confidence):
        """Финальная торговля с улучшенной логикой"""
        trades = []
        total_week_pnl = 0
        
        for i in range(min(len(data) - 1, len(directions))):
            current_price = data['actual'].iloc[i]
            next_price = data['actual'].iloc[i + 1]
            
            predicted_direction = directions[i]
            confidence = confidences[i]
            
            # ТОРГУЕМ ТОЛЬКО ПРИ ВЫСОКОЙ УВЕРЕННОСТИ
            if confidence > min_confidence:
                actual_direction = 1 if next_price > current_price else 0
                
                # АДАПТИВНЫЙ РАЗМЕР ПОЗИЦИИ на основе уверенности
                base_size = 0.05  # 5% базовый размер
                
                if confidence > 0.8:
                    position_size = base_size * 1.5  # 7.5% при очень высокой уверенности
                elif confidence > 0.7:
                    position_size = base_size * 1.2  # 6% при высокой уверенности
                elif confidence > 0.6:
                    position_size = base_size        # 5% при средней уверенности
                else:
                    position_size = base_size * 0.8  # 4% при низкой уверенности
                
                # Ограничиваем максимальный размер
                position_size = min(position_size, 0.1)  # Максимум 10%
                
                trade_amount = portfolio['total_value'] * position_size
                
                if predicted_direction == 1 and portfolio['cash'] > trade_amount:  # BUY
                    trade_pnl = self.execute_trade_with_size(
                        portfolio, 'BUY', current_price, next_price, trade_amount
                    )
                    if trade_pnl is not None:
                        trade_info = {
                            'week': week_number,
                            'action': 'BUY',
                            'entry_price': current_price,
                            'exit_price': next_price,
                            'pnl': trade_pnl,
                            'confidence': confidence,
                            'position_size': position_size,
                            'predicted_direction': predicted_direction,
                            'actual_direction': actual_direction,
                            'correct': predicted_direction == actual_direction
                        }
                        trades.append(trade_info)
                        total_week_pnl += trade_pnl
                
                elif predicted_direction == 0 and portfolio['position'] > 0:  # SELL
                    trade_pnl = self.execute_trade_with_size(
                        portfolio, 'SELL', current_price, next_price, trade_amount
                    )
                    if trade_pnl is not None:
                        trade_info = {
                            'week': week_number,
                            'action': 'SELL',
                            'entry_price': current_price,
                            'exit_price': next_price,
                            'pnl': trade_pnl,
                            'confidence': confidence,
                            'position_size': position_size,
                            'predicted_direction': predicted_direction,
                            'actual_direction': actual_direction,
                            'correct': predicted_direction == actual_direction
                        }
                        trades.append(trade_info)
                        total_week_pnl += trade_pnl
        
        return trades, total_week_pnl
    
    def execute_trade_with_size(self, portfolio, action, entry_price, exit_price, trade_amount):
        """Сделка с указанным размером"""
        try:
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
                    pnl = net_proceeds - total_cost
                    
                    # Возврат в кэш
                    portfolio['position'] -= quantity
                    portfolio['cash'] += net_proceeds
                    
                    return pnl
            
            elif action == 'SELL':
                max_quantity = portfolio['position']
                quantity = min(max_quantity, trade_amount / entry_price)
                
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
                    pnl = net_proceeds - total_cover_cost
                    
                    # Возврат позиции
                    portfolio['position'] += quantity
                    portfolio['cash'] -= total_cover_cost
                    
                    return pnl
                    
        except Exception as e:
            self.logger.warning(f"Ошибка сделки: {e}")
        
        return None
    
    def calculate_final_metrics(self, portfolio, trades, portfolio_history):
        """Финальные метрики"""
        final_value = portfolio['cash'] + (portfolio['position'] * portfolio_history[-1] if portfolio_history else self.initial_capital)
        total_return = (final_value - self.initial_capital) / self.initial_capital
        
        base_stats = {
            'initial_capital': self.initial_capital,
            'final_portfolio_value': final_value,
            'total_return': total_return,
            'model_used': getattr(self, 'best_model_name', 'unknown')
        }
        
        if not trades:
            base_stats.update({
                'total_pnl': 0,
                'total_trades': 0,
                'win_rate': 0,
                'direction_accuracy': 0,
                'avg_confidence': 0,
                'avg_position_size': 0
            })
            return base_stats
        
        pnls = [trade['pnl'] for trade in trades]
        total_pnl = sum(pnls)
        profitable_trades = len([p for p in pnls if p > 0])
        win_rate = profitable_trades / len(trades)
        
        correct_predictions = len([t for t in trades if t.get('correct', False)])
        direction_accuracy = correct_predictions / len(trades)
        
        avg_confidence = np.mean([t.get('confidence', 0) for t in trades])
        avg_position_size = np.mean([t.get('position_size', 0) for t in trades])
        
        base_stats.update({
            'total_pnl': total_pnl,
            'total_trades': len(trades),
            'win_rate': win_rate,
            'direction_accuracy': direction_accuracy,
            'avg_confidence': avg_confidence,
            'avg_position_size': avg_position_size
        })
        
        return base_stats

def main():
    """Главная функция финального бэктестинга"""
    try:
        logging.basicConfig(level=logging.INFO)
        
        backtester = FinalDirectionBacktester(initial_capital=10000)
        
        # Тестируем на последних результатах
        results_file = "weekly_results_final_fixed/results_final_20251007_1209.pkl"
        
        if os.path.exists(results_file):
            confidence_levels = [0.6, 0.65, 0.7, 0.75]
            
            for min_confidence in confidence_levels:
                print(f"\n🎯 ФИНАЛЬНЫЙ ТЕСТ С МАППИНГОМ ПРИЗНАКОВ - MIN CONFIDENCE = {min_confidence}")
                print("="*60)
                
                results = backtester.backtest_final_strategy(results_file, min_confidence)
                
                if results and results['statistics']:
                    stats = results['statistics']
                    
                    print(f"📊 РЕЗУЛЬТАТЫ:")
                    print(f"   🎯 Модель: {stats['model_used']}")
                    print(f"   💰 Доходность: {stats['total_return']:+.2%}")
                    print(f"   💵 PnL: ${stats['total_pnl']:+,.2f}")
                    print(f"   📈 Сделок: {stats['total_trades']}")
                    print(f"   🎯 Win Rate: {stats['win_rate']:.2%}")
                    print(f"   📊 Точность направления: {stats['direction_accuracy']:.2%}")
                    print(f"   💪 Средняя уверенность: {stats['avg_confidence']:.2%}")
                    print(f"   📦 Средний размер позиции: {stats['avg_position_size']:.2%}")
                    
                    if stats['total_return'] > 0:
                        print("🎉 СТРАТЕГИЯ ПРИБЫЛЬНА! 🎉")
                    else:
                        print("💥 СТРАТЕГИЯ УБЫТОЧНА")
                else:
                    print("❌ Нет результатов для отображения")
        else:
            print("❌ Файл результатов не найден")
            
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        print(traceback.format_exc())

if __name__ == "__main__":
    main()