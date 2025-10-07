# monitoring/performance_tracker.py
import pandas as pd
import numpy as np
import json
from datetime import datetime
from typing import Dict, List

class PerformanceTracker:
    """Трекер производительности моделей"""
    
    def __init__(self, tracking_file="model_performance.json"):
        self.tracking_file = tracking_file
        self.history = self.load_history()
    
    def load_history(self) -> List[Dict]:
        """Загружает историю производительности"""
        try:
            with open(self.tracking_file, 'r') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return []
    
    def track_training(self, metrics: Dict, version: str, data_info: Dict):
        """Сохраняет результаты обучения"""
        training_record = {
            'timestamp': datetime.now().isoformat(),
            'version': version,
            'metrics': metrics,
            'data_info': data_info,
            'best_model': max(metrics.items(), key=lambda x: x[1]['r2'])[0],
            'best_r2': max(m['r2'] for m in metrics.values())
        }
        
        self.history.append(training_record)
        
        # Сохраняем только последние 50 записей
        if len(self.history) > 50:
            self.history = self.history[-50:]
        
        self.save_history()
    
    def get_performance_trend(self) -> Dict:
        """Анализирует тренд производительности"""
        if len(self.history) < 2:
            return {'trend': 'insufficient_data'}
        
        recent_r2 = [record['best_r2'] for record in self.history[-5:]]
        trend = 'improving' if recent_r2[-1] > recent_r2[0] else 'declining'
        
        return {
            'trend': trend,
            'current_r2': recent_r2[-1],
            'average_r2': np.mean(recent_r2),
            'r2_std': np.std(recent_r2)
        }
    
    def save_history(self):
        """Сохраняет историю в файл"""
        with open(self.tracking_file, 'w') as f:
            json.dump(self.history, f, indent=2)