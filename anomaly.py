"""
Anomaly Detection Module for Fraud Detection
Unsupervised methods to identify unusual transactions
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope


class AnomalyDetector:
    """
    Unsupervised anomaly detection for transactions.
    
    Uses multiple methods to identify unusual patterns
    that may indicate fraudulent activity.
    """
    
    def __init__(
        self,
        method: str = 'isolation_forest',
        contamination: float = 0.01
    ):
        """
        Initialize anomaly detector.
        
        Args:
            method: Detection method ('isolation_forest', 'lof', 'elliptic')
            contamination: Expected proportion of anomalies
        """
        self.method = method
        self.contamination = contamination
        self.model = None
        self.is_fitted = False
        
    def fit(self, X: np.ndarray):
        """
        Fit the anomaly detector on normal data.
        
        Args:
            X: Feature array (should be mostly normal transactions)
        """
        if self.method == 'isolation_forest':
            self.model = IsolationForest(
                contamination=self.contamination,
                random_state=42,
                n_estimators=100
            )
        elif self.method == 'lof':
            self.model = LocalOutlierFactor(
                contamination=self.contamination,
                novelty=True,
                n_neighbors=20
            )
        elif self.method == 'elliptic':
            self.model = EllipticEnvelope(
                contamination=self.contamination,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown method: {self.method}")
        
        self.model.fit(X)
        self.is_fitted = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomaly labels.
        
        Args:
            X: Feature array
            
        Returns:
            Array of labels (1 for normal, -1 for anomaly)
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        return self.model.predict(X)
    
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Get anomaly scores for samples.
        
        Args:
            X: Feature array
            
        Returns:
            Array of anomaly scores (lower = more anomalous)
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if hasattr(self.model, 'score_samples'):
            return self.model.score_samples(X)
        elif hasattr(self.model, 'decision_function'):
            return self.model.decision_function(X)
        else:
            # Return predictions as scores
            return self.model.predict(X).astype(float)
    
    def get_anomaly_probability(self, X: np.ndarray) -> np.ndarray:
        """
        Convert anomaly scores to probabilities.
        
        Args:
            X: Feature array
            
        Returns:
            Array of anomaly probabilities (0-1)
        """
        scores = self.score_samples(X)
        
        # Normalize scores to 0-1 range (lower score = higher probability)
        min_score = scores.min()
        max_score = scores.max()
        
        if max_score == min_score:
            return np.zeros(len(scores))
        
        # Invert so higher = more anomalous
        probs = 1 - (scores - min_score) / (max_score - min_score)
        
        return probs


class VelocityAnomalyDetector:
    """
    Detect anomalies based on transaction velocity.
    
    Identifies unusual patterns in transaction frequency
    and amounts over time windows.
    """
    
    def __init__(
        self,
        time_windows: List[int] = [1, 6, 24],  # hours
        amount_threshold: float = 3.0,
        count_threshold: float = 3.0
    ):
        """
        Initialize velocity detector.
        
        Args:
            time_windows: Time windows in hours
            amount_threshold: Std devs for amount anomaly
            count_threshold: Std devs for count anomaly
        """
        self.time_windows = time_windows
        self.amount_threshold = amount_threshold
        self.count_threshold = count_threshold
        
        self.customer_baselines = {}
    
    def fit(self, transactions: List[Dict]):
        """
        Fit velocity baselines from historical data.
        
        Args:
            transactions: List of transaction dictionaries
        """
        # Group by customer
        customer_txns = {}
        for txn in transactions:
            cust_id = txn.get('customer_id')
            if cust_id:
                if cust_id not in customer_txns:
                    customer_txns[cust_id] = []
                customer_txns[cust_id].append(txn)
        
        # Calculate baselines
        for cust_id, txns in customer_txns.items():
            amounts = [t['amount'] for t in txns if 'amount' in t]
            
            self.customer_baselines[cust_id] = {
                'avg_amount': np.mean(amounts) if amounts else 0,
                'std_amount': np.std(amounts) if amounts else 1,
                'avg_daily_count': len(txns) / 30,  # Assuming 30 days
                'avg_daily_amount': sum(amounts) / 30 if amounts else 0
            }
    
    def check_velocity(
        self,
        transaction: Dict,
        recent_transactions: List[Dict]
    ) -> Dict:
        """
        Check for velocity anomalies.
        
        Args:
            transaction: Current transaction
            recent_transactions: Recent transactions for same customer
            
        Returns:
            Dictionary with anomaly flags and details
        """
        cust_id = transaction.get('customer_id')
        baseline = self.customer_baselines.get(cust_id, {})
        
        result = {
            'is_velocity_anomaly': False,
            'flags': []
        }
        
        # Check amount deviation
        amount = transaction.get('amount', 0)
        avg_amount = baseline.get('avg_amount', amount)
        std_amount = baseline.get('std_amount', 1)
        
        if std_amount > 0:
            amount_zscore = (amount - avg_amount) / std_amount
            if abs(amount_zscore) > self.amount_threshold:
                result['is_velocity_anomaly'] = True
                result['flags'].append({
                    'type': 'amount_deviation',
                    'zscore': amount_zscore,
                    'message': f'Amount {amount_zscore:.1f}x std from average'
                })
        
        # Check transaction count
        recent_count = len(recent_transactions)
        avg_daily = baseline.get('avg_daily_count', recent_count)
        
        if avg_daily > 0 and recent_count > avg_daily * self.count_threshold:
            result['is_velocity_anomaly'] = True
            result['flags'].append({
                'type': 'high_frequency',
                'count': recent_count,
                'message': f'Transaction count {recent_count}x higher than average'
            })
        
        return result


class PatternAnomalyDetector:
    """
    Detect anomalies based on behavioral patterns.
    
    Identifies deviations from normal customer behavior
    including timing, location, and merchant patterns.
    """
    
    def __init__(self):
        """Initialize pattern detector."""
        self.customer_patterns = {}
    
    def fit(self, transactions: List[Dict]):
        """
        Learn customer behavior patterns.
        
        Args:
            transactions: List of transaction dictionaries
        """
        # Group by customer
        customer_txns = {}
        for txn in transactions:
            cust_id = txn.get('customer_id')
            if cust_id:
                if cust_id not in customer_txns:
                    customer_txns[cust_id] = []
                customer_txns[cust_id].append(txn)
        
        # Learn patterns
        for cust_id, txns in customer_txns.items():
            hours = [t.get('hour', 12) for t in txns]
            categories = [t.get('merchant_category', 'unknown') for t in txns]
            
            self.customer_patterns[cust_id] = {
                'typical_hours': set(hours),
                'typical_categories': set(categories),
                'avg_hour': np.mean(hours),
                'std_hour': np.std(hours) if len(hours) > 1 else 4
            }
    
    def check_pattern(self, transaction: Dict) -> Dict:
        """
        Check for pattern anomalies.
        
        Args:
            transaction: Transaction dictionary
            
        Returns:
            Dictionary with anomaly flags
        """
        cust_id = transaction.get('customer_id')
        pattern = self.customer_patterns.get(cust_id, {})
        
        result = {
            'is_pattern_anomaly': False,
            'flags': []
        }
        
        # Check hour
        hour = transaction.get('hour', 12)
        typical_hours = pattern.get('typical_hours', set())
        
        if typical_hours and hour not in typical_hours:
            avg_hour = pattern.get('avg_hour', 12)
            std_hour = pattern.get('std_hour', 4)
            
            hour_diff = min(abs(hour - avg_hour), 24 - abs(hour - avg_hour))
            if hour_diff > 2 * std_hour:
                result['is_pattern_anomaly'] = True
                result['flags'].append({
                    'type': 'unusual_hour',
                    'hour': hour,
                    'message': f'Transaction at unusual hour ({hour}:00)'
                })
        
        # Check merchant category
        category = transaction.get('merchant_category', 'unknown')
        typical_categories = pattern.get('typical_categories', set())
        
        if typical_categories and category not in typical_categories:
            result['is_pattern_anomaly'] = True
            result['flags'].append({
                'type': 'new_category',
                'category': category,
                'message': f'First transaction in category: {category}'
            })
        
        return result
