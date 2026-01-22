"""Feature engineering for ticket price forecasting."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import Dict, List, Optional, Tuple


class FeatureEngineer:
    """Handles feature engineering for both qualitative and quantitative features."""
    
    # Qualitative feature categories
    EVENT_TYPES = ["concert", "sports", "theater", "comedy", "festival", "other"]
    POPULARITY_TIERS = ["unknown", "emerging", "established", "popular", "superstar"]
    VENUE_PRESTIGE = ["basic", "standard", "premium", "elite"]
    DAYS_OF_WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    SEASONS = ["winter", "spring", "summer", "fall"]
    
    def __init__(self):
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.scaler = StandardScaler()
        self.quantitative_cols: List[str] = []
        self.qualitative_cols: List[str] = []
        self._fitted = False
    
    def fit(self, df: pd.DataFrame) -> "FeatureEngineer":
        """Fit the feature engineer on training data."""
        self._identify_columns(df)
        
        # Fit label encoders for qualitative features
        for col in self.qualitative_cols:
            le = LabelEncoder()
            le.fit(df[col].astype(str))
            self.label_encoders[col] = le
        
        # Fit scaler on quantitative features
        if self.quantitative_cols:
            self.scaler.fit(df[self.quantitative_cols])
        
        self._fitted = True
        return self
    
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform features for model input."""
        if not self._fitted:
            raise ValueError("FeatureEngineer must be fitted before transform")
        
        result_parts = []
        
        # Encode qualitative features
        for col in self.qualitative_cols:
            encoded = self.label_encoders[col].transform(df[col].astype(str))
            result_parts.append(encoded.reshape(-1, 1))
        
        # Scale quantitative features
        if self.quantitative_cols:
            scaled = self.scaler.transform(df[self.quantitative_cols])
            result_parts.append(scaled)
        
        return np.hstack(result_parts) if result_parts else np.array([])
    
    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(df)
        return self.transform(df)
    
    def _identify_columns(self, df: pd.DataFrame) -> None:
        """Identify qualitative vs quantitative columns."""
        self.qualitative_cols = []
        self.quantitative_cols = []
        
        for col in df.columns:
            if df[col].dtype == "object" or df[col].dtype.name == "category":
                self.qualitative_cols.append(col)
            elif np.issubdtype(df[col].dtype, np.number):
                self.quantitative_cols.append(col)
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature names in order."""
        return self.qualitative_cols + self.quantitative_cols


def create_sample_data(n_samples: int = 1000, random_state: int = 42) -> Tuple[pd.DataFrame, np.ndarray]:
    """Generate synthetic ticket pricing data for demonstration."""
    np.random.seed(random_state)
    
    # Qualitative features
    event_types = np.random.choice(FeatureEngineer.EVENT_TYPES, n_samples)
    popularity_tiers = np.random.choice(FeatureEngineer.POPULARITY_TIERS, n_samples)
    venue_prestige = np.random.choice(FeatureEngineer.VENUE_PRESTIGE, n_samples)
    day_of_week = np.random.choice(FeatureEngineer.DAYS_OF_WEEK, n_samples)
    season = np.random.choice(FeatureEngineer.SEASONS, n_samples)
    
    # Quantitative features
    days_until_event = np.random.randint(1, 180, n_samples)
    venue_capacity = np.random.choice([500, 1000, 5000, 10000, 20000, 50000], n_samples)
    historical_avg_price = np.random.uniform(25, 500, n_samples)
    demand_index = np.random.uniform(0.1, 1.0, n_samples)
    tickets_remaining_pct = np.random.uniform(0.05, 1.0, n_samples)
    
    # Create DataFrame
    df = pd.DataFrame({
        "event_type": event_types,
        "popularity_tier": popularity_tiers,
        "venue_prestige": venue_prestige,
        "day_of_week": day_of_week,
        "season": season,
        "days_until_event": days_until_event,
        "venue_capacity": venue_capacity,
        "historical_avg_price": historical_avg_price,
        "demand_index": demand_index,
        "tickets_remaining_pct": tickets_remaining_pct,
    })
    
    # Generate target prices based on features (with realistic relationships)
    base_price = historical_avg_price.copy()
    
    # Event type multipliers
    event_multipliers = {"concert": 1.2, "sports": 1.1, "theater": 1.0, "comedy": 0.9, "festival": 1.3, "other": 0.8}
    for event, mult in event_multipliers.items():
        base_price = np.where(event_types == event, base_price * mult, base_price)
    
    # Popularity multipliers
    pop_multipliers = {"unknown": 0.6, "emerging": 0.8, "established": 1.0, "popular": 1.4, "superstar": 2.0}
    for pop, mult in pop_multipliers.items():
        base_price = np.where(popularity_tiers == pop, base_price * mult, base_price)
    
    # Venue prestige
    prestige_mult = {"basic": 0.8, "standard": 1.0, "premium": 1.3, "elite": 1.6}
    for pres, mult in prestige_mult.items():
        base_price = np.where(venue_prestige == pres, base_price * mult, base_price)
    
    # Time-based adjustments
    base_price *= (1 + (1 - days_until_event / 180) * 0.3)  # Prices increase closer to event
    base_price *= (1 + (1 - tickets_remaining_pct) * 0.5)   # Scarcity increases price
    base_price *= (0.8 + demand_index * 0.4)                 # Demand adjustment
    
    # Weekend premium
    weekend_mask = np.isin(day_of_week, ["Friday", "Saturday", "Sunday"])
    base_price = np.where(weekend_mask, base_price * 1.15, base_price)
    
    # Add noise
    noise = np.random.normal(1.0, 0.1, n_samples)
    target_prices = base_price * noise
    target_prices = np.clip(target_prices, 10, 2000)  # Reasonable price bounds
    
    return df, target_prices
