"""
Feature Engineering Module for Fraud Detection
Transforms raw transaction data into ML-ready features
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from sklearn.preprocessing import LabelEncoder


class TransactionFeatureEngineer:
    """
    Feature engineering pipeline for transaction data.
    
    Creates features that capture fraud patterns including
    transaction characteristics, velocity, and behavioral signals.
    """
    
    def __init__(self):
        """Initialize feature engineer."""
        self.label_encoders = {}
        self.customer_stats = {}
        self.merchant_stats = {}
        self.is_fitted = False
        
        # Categorical columns to encode
        self.categorical_cols = [
            'merchant_category', 'card_type', 'channel'
        ]
    
    def fit(self, df: pd.DataFrame):
        """
        Fit the feature engineer on training data.
        
        Args:
            df: Training DataFrame
        """
        # Fit label encoders
        for col in self.categorical_cols:
            if col in df.columns:
                self.label_encoders[col] = LabelEncoder()
                self.label_encoders[col].fit(df[col].fillna('unknown'))
        
        # Calculate customer statistics
        if 'customer_id' in df.columns:
            self.customer_stats = self._calculate_customer_stats(df)
        
        # Calculate merchant statistics
        if 'merchant_id' in df.columns:
            self.merchant_stats = self._calculate_merchant_stats(df)
        
        self.is_fitted = True
    
    def transform(
        self, 
        df: pd.DataFrame,
        fit: bool = True
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Transform transaction data into features.
        
        Args:
            df: DataFrame with transaction data
            fit: Whether to fit on this data
            
        Returns:
            Tuple of (feature_array, feature_names)
        """
        if fit and not self.is_fitted:
            self.fit(df)
        
        features = []
        feature_names = []
        
        # Amount features
        amount_features, amount_names = self._create_amount_features(df)
        features.append(amount_features)
        feature_names.extend(amount_names)
        
        # Time features
        time_features, time_names = self._create_time_features(df)
        features.append(time_features)
        feature_names.extend(time_names)
        
        # Categorical features
        cat_features, cat_names = self._create_categorical_features(df)
        features.append(cat_features)
        feature_names.extend(cat_names)
        
        # Velocity features
        velocity_features, velocity_names = self._create_velocity_features(df)
        features.append(velocity_features)
        feature_names.extend(velocity_names)
        
        # Behavioral features
        behavior_features, behavior_names = self._create_behavioral_features(df)
        features.append(behavior_features)
        feature_names.extend(behavior_names)
        
        # Combine all features
        X = np.hstack(features)
        
        return X, feature_names
    
    def _create_amount_features(
        self, 
        df: pd.DataFrame
    ) -> Tuple[np.ndarray, List[str]]:
        """Create amount-based features."""
        features = []
        names = []
        
        # Raw amount
        amount = df['amount'].values if 'amount' in df.columns else np.zeros(len(df))
        features.append(amount.reshape(-1, 1))
        names.append('amount')
        
        # Log amount
        log_amount = np.log1p(amount)
        features.append(log_amount.reshape(-1, 1))
        names.append('log_amount')
        
        # Amount bins
        amount_bins = np.digitize(amount, bins=[10, 50, 100, 500, 1000, 5000])
        features.append(amount_bins.reshape(-1, 1))
        names.append('amount_bin')
        
        # Is round amount
        is_round = ((amount % 10) == 0).astype(int)
        features.append(is_round.reshape(-1, 1))
        names.append('is_round_amount')
        
        return np.hstack(features), names
    
    def _create_time_features(
        self, 
        df: pd.DataFrame
    ) -> Tuple[np.ndarray, List[str]]:
        """Create time-based features."""
        features = []
        names = []
        
        # Hour of day
        if 'hour' in df.columns:
            hour = df['hour'].values
        elif 'timestamp' in df.columns:
            hour = pd.to_datetime(df['timestamp']).dt.hour.values
        else:
            hour = np.zeros(len(df))
        
        features.append(hour.reshape(-1, 1))
        names.append('hour')
        
        # Cyclical hour encoding
        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)
        features.append(hour_sin.reshape(-1, 1))
        features.append(hour_cos.reshape(-1, 1))
        names.extend(['hour_sin', 'hour_cos'])
        
        # Day of week
        if 'day_of_week' in df.columns:
            dow = df['day_of_week'].values
        elif 'timestamp' in df.columns:
            dow = pd.to_datetime(df['timestamp']).dt.dayofweek.values
        else:
            dow = np.zeros(len(df))
        
        features.append(dow.reshape(-1, 1))
        names.append('day_of_week')
        
        # Is weekend
        is_weekend = (dow >= 5).astype(int)
        features.append(is_weekend.reshape(-1, 1))
        names.append('is_weekend')
        
        # Is night (10pm - 6am)
        is_night = ((hour >= 22) | (hour <= 6)).astype(int)
        features.append(is_night.reshape(-1, 1))
        names.append('is_night')
        
        return np.hstack(features), names
    
    def _create_categorical_features(
        self, 
        df: pd.DataFrame
    ) -> Tuple[np.ndarray, List[str]]:
        """Create categorical features."""
        features = []
        names = []
        
        for col in self.categorical_cols:
            if col in df.columns and col in self.label_encoders:
                # Handle unseen categories
                values = df[col].fillna('unknown')
                encoded = []
                for v in values:
                    try:
                        encoded.append(self.label_encoders[col].transform([v])[0])
                    except ValueError:
                        encoded.append(-1)  # Unknown category
                
                features.append(np.array(encoded).reshape(-1, 1))
                names.append(f'{col}_encoded')
        
        # Card present indicator
        if 'card_present' in df.columns:
            card_present = df['card_present'].astype(int).values
            features.append(card_present.reshape(-1, 1))
            names.append('card_present')
        
        # Online transaction
        if 'channel' in df.columns:
            is_online = (df['channel'] == 'online').astype(int).values
            features.append(is_online.reshape(-1, 1))
            names.append('is_online')
        
        if not features:
            return np.zeros((len(df), 1)), ['placeholder_cat']
        
        return np.hstack(features), names
    
    def _create_velocity_features(
        self, 
        df: pd.DataFrame
    ) -> Tuple[np.ndarray, List[str]]:
        """Create velocity-based features."""
        features = []
        names = []
        
        # These would typically be calculated from historical data
        # Using placeholders for single transaction scoring
        
        # Transaction count in last hour (placeholder)
        txn_count_1h = np.ones(len(df))
        features.append(txn_count_1h.reshape(-1, 1))
        names.append('txn_count_1h')
        
        # Transaction count in last 24h (placeholder)
        txn_count_24h = np.ones(len(df)) * 3
        features.append(txn_count_24h.reshape(-1, 1))
        names.append('txn_count_24h')
        
        # Amount in last 24h (placeholder)
        amount_24h = df['amount'].values if 'amount' in df.columns else np.zeros(len(df))
        features.append(amount_24h.reshape(-1, 1))
        names.append('amount_sum_24h')
        
        return np.hstack(features), names
    
    def _create_behavioral_features(
        self, 
        df: pd.DataFrame
    ) -> Tuple[np.ndarray, List[str]]:
        """Create behavioral deviation features."""
        features = []
        names = []
        
        # Amount deviation from customer average
        if 'customer_id' in df.columns and 'amount' in df.columns:
            amount_deviation = []
            for _, row in df.iterrows():
                cust_id = row['customer_id']
                amount = row['amount']
                
                if cust_id in self.customer_stats:
                    avg = self.customer_stats[cust_id].get('avg_amount', amount)
                    std = self.customer_stats[cust_id].get('std_amount', 1)
                    deviation = (amount - avg) / std if std > 0 else 0
                else:
                    deviation = 0
                
                amount_deviation.append(deviation)
            
            features.append(np.array(amount_deviation).reshape(-1, 1))
            names.append('amount_deviation')
        else:
            features.append(np.zeros((len(df), 1)))
            names.append('amount_deviation')
        
        # Merchant risk score
        if 'merchant_id' in df.columns:
            merchant_risk = []
            for _, row in df.iterrows():
                merch_id = row['merchant_id']
                risk = self.merchant_stats.get(merch_id, {}).get('risk_score', 0.5)
                merchant_risk.append(risk)
            
            features.append(np.array(merchant_risk).reshape(-1, 1))
            names.append('merchant_risk_score')
        else:
            features.append(np.ones((len(df), 1)) * 0.5)
            names.append('merchant_risk_score')
        
        return np.hstack(features), names
    
    def _calculate_customer_stats(self, df: pd.DataFrame) -> Dict:
        """Calculate customer-level statistics."""
        stats = {}
        
        for cust_id, group in df.groupby('customer_id'):
            stats[cust_id] = {
                'avg_amount': group['amount'].mean(),
                'std_amount': group['amount'].std(),
                'txn_count': len(group),
                'max_amount': group['amount'].max()
            }
        
        return stats
    
    def _calculate_merchant_stats(self, df: pd.DataFrame) -> Dict:
        """Calculate merchant-level statistics."""
        stats = {}
        
        if 'is_fraud' in df.columns:
            for merch_id, group in df.groupby('merchant_id'):
                fraud_rate = group['is_fraud'].mean()
                stats[merch_id] = {
                    'risk_score': fraud_rate,
                    'txn_count': len(group)
                }
        
        return stats
