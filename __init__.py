"""
PayGuard AI - Real-time Fraud Detection
Protecting merchants from payment fraud
"""

from .detector import FraudDetector, FraudPrediction
from .features import TransactionFeatureEngineer
from .anomaly import AnomalyDetector, VelocityAnomalyDetector, PatternAnomalyDetector

__version__ = "1.0.0"
__all__ = [
    "FraudDetector",
    "FraudPrediction",
    "TransactionFeatureEngineer",
    "AnomalyDetector",
    "VelocityAnomalyDetector",
    "PatternAnomalyDetector"
]
