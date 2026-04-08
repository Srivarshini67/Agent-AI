import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

class ForecastingEngine:
    def __init__(self):
        try:
            from prophet import Prophet
            self.model_class = Prophet
            self.use_prophet = True
            logger.info("ForecastingEngine: Prophet is available and will be used.")
        except ImportError:
            self.model_class = None
            self.use_prophet = False
            logger.warning("ForecastingEngine: Prophet not found. Falling back to Moving Average model.")

    def predict_next_workload(self, historical_data_df: pd.DataFrame) -> float:
        """
        Takes historical CPU/workload data and predicts the workload for the next cycle.
        historical_data_df should have ['ds', 'y'] where ds is datetime and y is workload.
        """
        if len(historical_data_df) < 5:
            # Not enough data, return the latest or a default
            return historical_data_df['y'].iloc[-1] if not historical_data_df.empty else 50.0

        if self.use_prophet and len(historical_data_df) >= 10:
            try:
                model = self.model_class()
                model.fit(historical_data_df)
                future = model.make_future_dataframe(periods=1, freq='S') # Predict 1 second ahead for simulation
                forecast = model.predict(future)
                predicted_val = forecast['yhat'].iloc[-1]
                # Bound prediction between 0 and 100 for CPU %
                return max(0.0, min(100.0, predicted_val))
            except Exception as e:
                logger.error(f"Prophet prediction failed: {e}. Falling back to Moving Average.")
                return self._moving_average_predict(historical_data_df)
        else:
            return self._moving_average_predict(historical_data_df)

    def _moving_average_predict(self, df: pd.DataFrame) -> float:
        # Simple moving average of the last 3 data points
        window_size = min(3, len(df))
        ma = df['y'].tail(window_size).mean()
        # Add a tiny bit of random noise for realism
        noise = np.random.normal(0, 2)
        return max(0.0, min(100.0, ma + noise))

