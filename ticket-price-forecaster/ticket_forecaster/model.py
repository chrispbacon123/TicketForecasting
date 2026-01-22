"""Core ML models for ticket price forecasting."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, train_test_split
from typing import Dict, Optional, Tuple, Union
import joblib

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from .features import FeatureEngineer
from .utils import calculate_metrics


class TicketPriceForecaster:
    """
    Ensemble ML model for ticket price forecasting.
    
    Combines Random Forest and XGBoost (if available) for robust predictions.
    Handles both qualitative (categorical) and quantitative (numerical) features.
    """
    
    def __init__(
        self,
        rf_params: Optional[Dict] = None,
        xgb_params: Optional[Dict] = None,
        ensemble_weights: Tuple[float, float] = (0.4, 0.6),
        random_state: int = 42
    ):
        """
        Initialize the forecaster.
        
        Args:
            rf_params: Parameters for Random Forest model
            xgb_params: Parameters for XGBoost model
            ensemble_weights: Weights for (RF, XGB) ensemble. Must sum to 1.0
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.ensemble_weights = ensemble_weights
        self.feature_engineer = FeatureEngineer()
        
        # Default RF parameters optimized for ticket pricing
        default_rf_params = {
            "n_estimators": 200,
            "max_depth": 15,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "random_state": random_state,
            "n_jobs": -1,
        }
        self.rf_params = {**default_rf_params, **(rf_params or {})}
        
        # Default XGBoost parameters
        default_xgb_params = {
            "n_estimators": 200,
            "max_depth": 8,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": random_state,
        }
        self.xgb_params = {**default_xgb_params, **(xgb_params or {})}
        
        # Initialize models
        self.rf_model = RandomForestRegressor(**self.rf_params)
        self.xgb_model = XGBRegressor(**self.xgb_params) if XGBOOST_AVAILABLE else None
        
        self._fitted = False
    
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: np.ndarray,
        validation_split: float = 0.0
    ) -> "TicketPriceForecaster":
        """
        Fit the forecaster on training data.
        
        Args:
            X: Feature matrix (DataFrame with named columns preferred)
            y: Target prices
            validation_split: If > 0, hold out this fraction for validation
            
        Returns:
            Self for method chaining
        """
        # Convert to DataFrame if needed
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
        
        # Optional validation split
        if validation_split > 0:
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=validation_split, random_state=self.random_state
            )
        else:
            X_train, y_train = X, y
            X_val, y_val = None, None
        
        # Feature engineering
        X_transformed = self.feature_engineer.fit_transform(X_train)
        
        # Fit Random Forest
        self.rf_model.fit(X_transformed, y_train)
        
        # Fit XGBoost if available
        if self.xgb_model is not None:
            self.xgb_model.fit(X_transformed, y_train)
        
        self._fitted = True
        
        # Print validation metrics if split was used
        if X_val is not None:
            val_preds = self.predict(X_val)
            metrics = calculate_metrics(y_val, val_preds)
            print(f"Validation Metrics - RMSE: ${metrics['rmse']:.2f}, R²: {metrics['r2']:.4f}")
        
        return self
    
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Predict ticket prices.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted prices
        """
        if not self._fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
        
        X_transformed = self.feature_engineer.transform(X)
        
        # Get predictions from each model
        rf_preds = self.rf_model.predict(X_transformed)
        
        if self.xgb_model is not None:
            xgb_preds = self.xgb_model.predict(X_transformed)
            # Weighted ensemble
            predictions = (
                self.ensemble_weights[0] * rf_preds +
                self.ensemble_weights[1] * xgb_preds
            )
        else:
            predictions = rf_preds
        
        # Ensure non-negative prices
        return np.maximum(predictions, 0)
    
    def predict_with_confidence(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        confidence_level: float = 0.95
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict with confidence intervals using RF tree variance.
        
        Args:
            X: Feature matrix
            confidence_level: Confidence level for intervals (default 0.95)
            
        Returns:
            Tuple of (predictions, lower_bound, upper_bound)
        """
        if not self._fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
        
        X_transformed = self.feature_engineer.transform(X)
        
        # Get predictions from all RF trees
        all_tree_preds = np.array([
            tree.predict(X_transformed) for tree in self.rf_model.estimators_
        ])
        
        predictions = self.predict(X)
        std = np.std(all_tree_preds, axis=0)
        
        # Calculate z-score for confidence level
        from scipy import stats
        z = stats.norm.ppf((1 + confidence_level) / 2)
        
        lower = np.maximum(predictions - z * std, 0)
        upper = predictions + z * std
        
        return predictions, lower, upper
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from the Random Forest model."""
        if not self._fitted:
            raise ValueError("Model must be fitted first")
        
        feature_names = self.feature_engineer.get_feature_names()
        importances = self.rf_model.feature_importances_
        
        return dict(zip(feature_names, importances))
    
    def cross_validate(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: np.ndarray,
        cv: int = 5
    ) -> Dict[str, float]:
        """
        Perform cross-validation.
        
        Args:
            X: Feature matrix
            y: Target prices
            cv: Number of folds
            
        Returns:
            Dictionary with mean and std of scores
        """
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
        
        X_transformed = self.feature_engineer.fit_transform(X)
        
        scores = cross_val_score(
            self.rf_model, X_transformed, y,
            cv=cv, scoring="neg_root_mean_squared_error"
        )
        
        return {
            "rmse_mean": -scores.mean(),
            "rmse_std": scores.std(),
            "cv_folds": cv,
        }
    
    def save(self, filepath: str) -> None:
        """Save model to disk."""
        joblib.dump({
            "rf_model": self.rf_model,
            "xgb_model": self.xgb_model,
            "feature_engineer": self.feature_engineer,
            "ensemble_weights": self.ensemble_weights,
            "fitted": self._fitted,
        }, filepath)
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> "TicketPriceForecaster":
        """Load model from disk."""
        data = joblib.load(filepath)
        
        forecaster = cls()
        forecaster.rf_model = data["rf_model"]
        forecaster.xgb_model = data["xgb_model"]
        forecaster.feature_engineer = data["feature_engineer"]
        forecaster.ensemble_weights = data["ensemble_weights"]
        forecaster._fitted = data["fitted"]
        
        return forecaster
