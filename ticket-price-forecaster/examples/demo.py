"""
Ticket Price Forecaster Demo

This script demonstrates the full workflow of training and using
the ticket price forecasting model.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.model_selection import train_test_split

from ticket_forecaster import TicketPriceForecaster
from ticket_forecaster.features import create_sample_data
from ticket_forecaster.utils import (
    calculate_metrics,
    print_metrics_report,
    plot_predictions,
    plot_feature_importance,
)


def main():
    print("=" * 60)
    print("Ticket Price Forecaster - Demo")
    print("=" * 60)
    
    # Generate sample data
    print("\n[1] Generating synthetic ticket pricing data...")
    X, y = create_sample_data(n_samples=5000, random_state=42)
    print(f"    Dataset size: {len(X)} samples")
    print(f"    Features: {list(X.columns)}")
    print(f"    Price range: ${y.min():.2f} - ${y.max():.2f}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\n    Training set: {len(X_train)} samples")
    print(f"    Test set: {len(X_test)} samples")
    
    # Initialize and train the model
    print("\n[2] Training the ensemble model...")
    forecaster = TicketPriceForecaster(
        ensemble_weights=(0.4, 0.6),  # 40% RF, 60% XGBoost
        random_state=42
    )
    forecaster.fit(X_train, y_train, validation_split=0.1)
    
    # Cross-validation
    print("\n[3] Performing cross-validation...")
    cv_results = forecaster.cross_validate(X_train, y_train, cv=5)
    print(f"    5-Fold CV RMSE: ${cv_results['rmse_mean']:.2f} (+/- ${cv_results['rmse_std']:.2f})")
    
    # Test predictions
    print("\n[4] Evaluating on test set...")
    y_pred = forecaster.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    print_metrics_report(metrics, "Ensemble Model")
    
    # Predictions with confidence intervals
    print("\n[5] Sample predictions with 95% confidence intervals:")
    sample_indices = np.random.choice(len(X_test), 5, replace=False)
    X_sample = X_test.iloc[sample_indices]
    y_sample = y_test[sample_indices]
    
    preds, lower, upper = forecaster.predict_with_confidence(X_sample)
    
    print("\n    Event Type       | Popularity  | Actual    | Predicted | 95% CI")
    print("    " + "-" * 72)
    for i in range(len(sample_indices)):
        print(f"    {X_sample.iloc[i]['event_type']:<16} | "
              f"{X_sample.iloc[i]['popularity_tier']:<11} | "
              f"${y_sample[i]:>7.2f} | "
              f"${preds[i]:>7.2f}  | "
              f"[${lower[i]:.2f} - ${upper[i]:.2f}]")
    
    # Feature importance
    print("\n[6] Feature Importance:")
    importance = forecaster.get_feature_importance()
    sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    for name, imp in sorted_importance[:5]:
        print(f"    {name:<25}: {imp:.4f}")
    
    # Save model
    print("\n[7] Saving model...")
    model_path = "ticket_forecaster_model.joblib"
    forecaster.save(model_path)
    
    # Load and verify
    print("\n[8] Loading saved model and verifying...")
    loaded_forecaster = TicketPriceForecaster.load(model_path)
    loaded_preds = loaded_forecaster.predict(X_test)
    assert np.allclose(y_pred, loaded_preds), "Loaded model predictions don't match!"
    print("    Model loaded successfully - predictions verified!")
    
    # Clean up
    os.remove(model_path)
    
    print("\n" + "=" * 60)
    print("Demo completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
