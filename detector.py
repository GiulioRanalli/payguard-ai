"""
PayGuard AI - Main Fraud Detection Module
Real-time fraud detection for payment transactions
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix
)
import joblib

from .features import TransactionFeatureEngineer
from .anomaly import AnomalyDetector


@dataclass
class FraudPrediction:
    """Container for fraud prediction result."""
    transaction_id: str
    score: float
    risk_level: str
    recommendation: str
    top_risk_factors: List[Dict]
    is_anomaly: bool


class FraudDetector:
    """
    Main class for fraud detection.
    
    Uses ensemble machine learning models to score transactions
    and identify potentially fraudulent activity in real-time.
    
    Attributes:
        model: Trained classification model
        feature_engineer: Feature engineering pipeline
        anomaly_detector: Unsupervised anomaly detection
        scaler: Feature scaler
    """
    
    def __init__(
        self,
        low_risk_threshold: float = 0.30,
        high_risk_threshold: float = 0.70
    ):
        """
        Initialize the fraud detector.
        
        Args:
            low_risk_threshold: Score below this is low risk
            high_risk_threshold: Score above this is high risk
        """
        self.low_risk_threshold = low_risk_threshold
        self.high_risk_threshold = high_risk_threshold
        
        self.model = None
        self.feature_engineer = TransactionFeatureEngineer()
        self.anomaly_detector = AnomalyDetector()
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
        self.is_trained = False
        self.feature_names = None
        self.feature_importance = None
        
    def train(
        self,
        data: Union[str, pd.DataFrame],
        target_col: str = 'is_fraud',
        test_size: float = 0.2
    ) -> Dict:
        """
        Train the fraud detection model.
        
        Args:
            data: Path to CSV or DataFrame with transaction data
            target_col: Name of target column
            test_size: Proportion of data for testing
            
        Returns:
            Dictionary with training metrics
        """
        # Load data
        if isinstance(data, str):
            df = pd.read_csv(data)
        else:
            df = data.copy()
        
        print(f"🔄 Training on {len(df)} transactions...")
        
        # Engineer features
        X, feature_names = self.feature_engineer.transform(df)
        y = df[target_col].values
        
        self.feature_names = feature_names
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, 
            stratify=y, random_state=42
        )
        
        # Train Random Forest
        print("  Training Random Forest...")
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=10,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        self.model.fit(X_train, y_train)
        
        # Train anomaly detector
        print("  Training Anomaly Detector...")
        self.anomaly_detector.fit(X_train[y_train == 0])  # Train on legitimate only
        
        # Store feature importance
        self.feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'auc_roc': roc_auc_score(y_test, y_prob)
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        metrics['false_positive_rate'] = cm[0, 1] / (cm[0, 0] + cm[0, 1])
        
        self.is_trained = True
        
        print(f"✓ Training complete!")
        print(f"  Precision: {metrics['precision']:.3f}")
        print(f"  Recall: {metrics['recall']:.3f}")
        print(f"  AUC-ROC: {metrics['auc_roc']:.3f}")
        
        return metrics
    
    def predict(
        self,
        transaction: Dict,
        return_explanation: bool = True
    ) -> FraudPrediction:
        """
        Score a single transaction for fraud risk.
        
        Args:
            transaction: Dictionary with transaction details
            return_explanation: Whether to include risk factors
            
        Returns:
            FraudPrediction with score and details
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Convert to DataFrame
        df = pd.DataFrame([transaction])
        
        # Engineer features
        X, _ = self.feature_engineer.transform(df)
        X_scaled = self.scaler.transform(X)
        
        # Get fraud probability
        fraud_prob = self.model.predict_proba(X_scaled)[0, 1]
        
        # Check for anomaly
        is_anomaly = self.anomaly_detector.predict(X_scaled)[0] == -1
        
        # Determine risk level
        if fraud_prob < self.low_risk_threshold:
            risk_level = 'low'
            recommendation = 'approve'
        elif fraud_prob < self.high_risk_threshold:
            risk_level = 'medium'
            recommendation = 'verify'
        else:
            risk_level = 'high'
            recommendation = 'review'
        
        # Boost score if anomaly detected
        if is_anomaly and risk_level == 'low':
            risk_level = 'medium'
            recommendation = 'verify'
            fraud_prob = max(fraud_prob, self.low_risk_threshold + 0.1)
        
        # Get risk factors
        risk_factors = []
        if return_explanation:
            risk_factors = self._get_risk_factors(X_scaled[0], transaction)
        
        return FraudPrediction(
            transaction_id=transaction.get('transaction_id', 'unknown'),
            score=round(fraud_prob * 100, 2),
            risk_level=risk_level,
            recommendation=recommendation,
            top_risk_factors=risk_factors,
            is_anomaly=is_anomaly
        )
    
    def predict_batch(
        self,
        transactions: List[Dict]
    ) -> List[FraudPrediction]:
        """
        Score multiple transactions.
        
        Args:
            transactions: List of transaction dictionaries
            
        Returns:
            List of FraudPrediction objects
        """
        return [self.predict(t) for t in transactions]
    
    def _get_risk_factors(
        self,
        features: np.ndarray,
        transaction: Dict,
        top_n: int = 5
    ) -> List[Dict]:
        """
        Get top risk factors for a prediction.
        
        Args:
            features: Scaled feature values
            transaction: Original transaction data
            top_n: Number of factors to return
            
        Returns:
            List of risk factor dictionaries
        """
        # Get feature contributions (simplified SHAP-like)
        contributions = features * self.model.feature_importances_
        
        # Get top contributors
        top_indices = np.argsort(np.abs(contributions))[-top_n:][::-1]
        
        risk_factors = []
        for idx in top_indices:
            feature_name = self.feature_names[idx]
            contribution = contributions[idx]
            
            risk_factors.append({
                'feature': feature_name,
                'contribution': round(float(contribution), 3),
                'direction': 'increases risk' if contribution > 0 else 'decreases risk'
            })
        
        return risk_factors
    
    def explain(self, transaction: Dict) -> str:
        """
        Generate human-readable explanation for a prediction.
        
        Args:
            transaction: Transaction dictionary
            
        Returns:
            Formatted explanation string
        """
        prediction = self.predict(transaction, return_explanation=True)
        
        explanation = []
        explanation.append(f"Transaction Risk Analysis")
        explanation.append("=" * 40)
        explanation.append(f"Risk Score: {prediction.score}/100")
        explanation.append(f"Risk Level: {prediction.risk_level.upper()}")
        explanation.append(f"Recommendation: {prediction.recommendation.upper()}")
        
        if prediction.is_anomaly:
            explanation.append("\n⚠️ ANOMALY DETECTED: Unusual transaction pattern")
        
        explanation.append("\nTop Risk Factors:")
        for i, factor in enumerate(prediction.top_risk_factors, 1):
            explanation.append(
                f"  {i}. {factor['feature']}: {factor['direction']} "
                f"(contribution: {factor['contribution']:.3f})"
            )
        
        return "\n".join(explanation)
    
    def get_feature_importance(self, top_n: int = 10) -> pd.DataFrame:
        """
        Get top N most important features.
        
        Args:
            top_n: Number of features to return
            
        Returns:
            DataFrame with feature importance
        """
        if self.feature_importance is None:
            raise ValueError("Model not trained.")
        
        return self.feature_importance.head(top_n)
    
    def save_model(self, filepath: str):
        """Save trained model to disk."""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'feature_engineer': self.feature_engineer,
            'anomaly_detector': self.anomaly_detector,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance
        }, filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model from disk."""
        data = joblib.load(filepath)
        self.model = data['model']
        self.scaler = data['scaler']
        self.feature_engineer = data['feature_engineer']
        self.anomaly_detector = data['anomaly_detector']
        self.feature_names = data['feature_names']
        self.feature_importance = data['feature_importance']
        self.is_trained = True
        print(f"✓ Model loaded from {filepath}")


def main():
    """Example usage of FraudDetector."""
    detector = FraudDetector()
    
    # Train on sample data
    detector.train('data/sample_transactions.csv')
    
    # Score a transaction
    transaction = {
        'transaction_id': 'TXN123456',
        'amount': 250.00,
        'merchant_category': 'electronics',
        'card_present': False,
        'hour': 3,
        'day_of_week': 6,
        'customer_id': 'C12345',
        'merchant_id': 'M98765'
    }
    
    result = detector.predict(transaction)
    print(f"\n📊 Fraud Detection Result:")
    print(f"Score: {result.score}")
    print(f"Risk Level: {result.risk_level}")
    print(f"Recommendation: {result.recommendation}")
    
    # Get explanation
    print("\n" + detector.explain(transaction))


if __name__ == "__main__":
    main()
