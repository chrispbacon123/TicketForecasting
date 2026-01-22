# Ticket Price Forecaster

A machine learning system for forecasting ticket prices across different event types (concerts, sports, theater, etc.).

## Features

- **Quantitative Features**: Historical prices, venue capacity, days until event, demand indicators
- **Qualitative Features**: Event type, artist/team popularity tier, venue prestige, day of week, seasonality

## Models

- **Random Forest Regressor**: Handles mixed feature types well, robust to outliers
- **XGBoost Regressor**: Gradient boosting for improved accuracy
- **Ensemble**: Weighted combination of both models

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```python
from ticket_forecaster import TicketPriceForecaster

# Initialize and train
forecaster = TicketPriceForecaster()
forecaster.fit(X_train, y_train)

# Predict
predictions = forecaster.predict(X_test)
```

## Project Structure

```
ticket-price-forecaster/
├── ticket_forecaster/
│   ├── __init__.py
│   ├── model.py          # Core ML models
│   ├── features.py       # Feature engineering
│   └── utils.py          # Utility functions
├── examples/
│   └── demo.py           # Usage demonstration
├── requirements.txt
└── README.md
```

## License

MIT
