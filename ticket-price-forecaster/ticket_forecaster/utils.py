"""Utility functions for ticket price forecasting."""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
import matplotlib.pyplot as plt
import seaborn as sns


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate regression metrics."""
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    
    # R-squared
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    # Mean Absolute Percentage Error
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-10, None))) * 100
    
    return {
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "mape": round(mape, 2),
    }


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Predicted vs Actual Prices",
    save_path: Optional[str] = None
) -> None:
    """Plot predicted vs actual values."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Scatter plot
    ax1 = axes[0]
    ax1.scatter(y_true, y_pred, alpha=0.5, edgecolors="none")
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Perfect Prediction")
    
    ax1.set_xlabel("Actual Price ($)")
    ax1.set_ylabel("Predicted Price ($)")
    ax1.set_title(title)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Residuals distribution
    ax2 = axes[1]
    residuals = y_pred - y_true
    ax2.hist(residuals, bins=50, edgecolor="black", alpha=0.7)
    ax2.axvline(x=0, color="r", linestyle="--", lw=2)
    ax2.set_xlabel("Residual ($)")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Residuals Distribution")
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_feature_importance(
    feature_names: list,
    importances: np.ndarray,
    title: str = "Feature Importance",
    top_n: int = 15,
    save_path: Optional[str] = None
) -> None:
    """Plot feature importance."""
    # Sort by importance
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(10, 6))
    plt.barh(
        range(len(indices)),
        importances[indices],
        align="center",
        color="steelblue"
    )
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel("Importance")
    plt.title(title)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def format_currency(value: float) -> str:
    """Format a number as currency."""
    return f"${value:,.2f}"


def print_metrics_report(metrics: Dict[str, float], model_name: str = "Model") -> None:
    """Print a formatted metrics report."""
    print(f"\n{'=' * 50}")
    print(f"{model_name} Performance Metrics")
    print("=" * 50)
    print(f"  RMSE:  {format_currency(metrics['rmse'])}")
    print(f"  MAE:   {format_currency(metrics['mae'])}")
    print(f"  R²:    {metrics['r2']:.4f}")
    print(f"  MAPE:  {metrics['mape']:.2f}%")
    print("=" * 50)
