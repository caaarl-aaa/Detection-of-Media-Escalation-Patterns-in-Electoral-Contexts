import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.stattools import adfuller

from sklearn.metrics import mean_absolute_error

warnings.filterwarnings('ignore')


print("Loading data from CSV...")
df = pd.read_csv('/Users/ivk/Downloads/Honduras_Elections_GDELT_2025_RAW_DATA_2000_FULL_FEATURES (1).csv')

print("Sample DATE values:", df['DATE'].head(3))
if df['DATE'].dtype in ['int64', 'float64']:
    df['DATE'] = pd.to_datetime(df['DATE'].astype(str), format='%Y%m%d%H%M%S', errors='coerce')
else:
    df['DATE'] = pd.to_datetime(df['DATE'], format='%Y%m%d%H%M%S', errors='coerce')
df = df.dropna(subset=['DATE'])

df['date'] = df['DATE'].dt.date
df['date'] = pd.to_datetime(df['date'])

print(f"Data loaded: {len(df)} articles from {df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}")


print("\nAggregating to daily level...")

daily = df.groupby('date').agg({
    'DocumentIdentifier': 'nunique',  # num_articles 
    'SourceCommonName': 'nunique',    # num_sources
    'article_tone_score': ['mean', 'std', 'min', 'max'],  # tone metrics
    'is_protest_article': 'sum',      # num_protests
    'is_violence_article': 'sum',     # num_violence
    'is_corruption_article': 'sum',   # num_corruption
    'is_hr_article': 'sum',           # num_hr (human rights)
    'is_death_article': 'sum',        # num_deaths
    'is_foreign_source': 'sum'        # num_foreign_sources
}).reset_index()

daily.columns = [
    'date', 'num_articles', 'num_sources','avg_tone', 'tone_std', 'tone_min', 'tone_max','num_protests','num_violence','num_corruption','num_hr','num_deaths','num_foreign_sources'
]
daily['tone_std'] = daily['tone_std'].fillna(0)

# MODULE 3: EARLY-WARNING SYSTEM

class EarlyWarningSystem:
    """Early-warning system using time-series forecasting."""
    
    def __init__(self, data, target_column, train_days=120, forecast_days=10, alert_threshold=1.5,forecast_start=None):
        self.data = data.copy()
        self.target_column = target_column
        self.train_days = train_days
        self.forecast_days = forecast_days
        self.alert_threshold = alert_threshold
        self.forecast_start = forecast_start
        
       
        if not isinstance(self.data.index, pd.DatetimeIndex):
            self.data = self.data.set_index('date')
        self.data = self.data.sort_index()
        
        # Extract target series
        self.series = self.data[target_column].dropna()
        
    def check_stationarity(self, series):
        result = adfuller(series.dropna())
        return result[1] <= 0.05  # p-value <= 0.05 indicates stationary
    
    def make_stationary(self, series):
        if not self.check_stationarity(series):
            return series.diff().dropna()
        return series
    
    def forecast_arima(self, train_data, forecast_steps=10):
        """Forecast using ARIMA model."""
        try:
            # For tone scores, use smaller orders
            if self.target_column in ['avg_tone', 'tone_std', 'tone_min', 'tone_max']:
                model = ARIMA(train_data, order=(1, 0, 1))  
            else:
                d = 0 if self.check_stationarity(train_data) else 1
                model = ARIMA(train_data, order=(2, d, 1))
            
            model_fit = model.fit()
            forecast = model_fit.forecast(steps=forecast_steps)
            return forecast
        except Exception as e:
            print(f"ARIMA forecast failed: {e}. Using simple moving average.")
            # Fallback use moving average
            return pd.Series([train_data.iloc[-30:].mean()] * forecast_steps, 
                        index=pd.date_range(start=train_data.index[-1] + pd.Timedelta(days=1), 
                                            periods=forecast_steps))
    
    def forecast_autoreg(self, train_data, forecast_steps=10):
        """Forecast using AutoReg model."""
        try:
            # Use last 30 days as lags
            lags = min(30, len(train_data) - 10)
            model = AutoReg(train_data, lags=lags)
            model_fit = model.fit()
            forecast = model_fit.predict(start=len(train_data), 
                                        end=len(train_data) + forecast_steps - 1)
            return forecast
        except Exception as e:
            print(f"AutoReg forecast failed: {e}")
            return None
    
    def generate_forecasts(self):
        """Generate forecasts for specified period"""
        if self.forecast_start is not None:
            # Find the training data that ends right before forecast_start
            training_end = self.forecast_start - pd.Timedelta(days=1)
            available_dates = self.series.index[self.series.index <= training_end]
            
            if len(available_dates) < self.train_days:
                print(f"Warning: Only {len(available_dates)} days available for training, need {self.train_days}")
                train_data = self.series.loc[available_dates]
            else:
                train_start = available_dates[-self.train_days]
                train_data = self.series.loc[train_start:training_end]
        else:
            # use first train_days for training
            if len(self.series) < self.train_days + self.forecast_days:
                print(f"Warning: Need at least {self.train_days + self.forecast_days} days, have {len(self.series)}")
                return None
            
            # Train on first `train_days`
            train_data = self.series.iloc[:self.train_days]

        print(f"\n=== TRAINING DATA STATS ===")
        print(f"Training data mean: {train_data.mean():.2f}")
        print(f"Training data std: {train_data.std():.2f}")
        print(f"Training data min: {train_data.min():.2f}")
        print(f"Training data max: {train_data.max():.2f}")
        print(f"Last 10 training values: {train_data.iloc[-10:].values}")

        # Forecast next `forecast_days`
        print(f"\n=== ARIMA FORECAST ===")
        arima_forecast = self.forecast_arima(train_data, self.forecast_days)
        print(f"ARIMA forecast values: {arima_forecast.values}")
        
        print(f"\n=== AUTOREG FORECAST ===")
        autoreg_forecast = self.forecast_autoreg(train_data, self.forecast_days)
        if autoreg_forecast is not None:
            print(f"AutoReg forecast values: {autoreg_forecast.values}")

        if autoreg_forecast is not None:
            forecast = (arima_forecast + autoreg_forecast) / 2
            print(f"Combined forecast values: {forecast.values}")
        else:
            forecast = arima_forecast

        # Forecast dates
        if self.forecast_start is not None:
            forecast_dates = pd.date_range(start=self.forecast_start,periods=self.forecast_days,freq='D')
        else:
            forecast_dates = pd.date_range(start=train_data.index[-1] + pd.Timedelta(days=1),periods=self.forecast_days,freq='D')

        forecast_series = pd.Series(forecast.values, index=forecast_dates)
        return forecast_series

    def evaluate_forecast_accuracy(self, forecasts, actuals):
        """Evaluate forecast accuracy and calculate MAE."""
        if len(forecasts) != len(actuals):
            print("Warning: Forecast and actual lengths don't match")
            return None
        mae = mean_absolute_error(actuals, forecasts)
        with np.errstate(divide='ignore', invalid='ignore'):
            mape = np.mean(np.abs((actuals - forecasts) / actuals)) * 100
            if np.isnan(mape) or np.isinf(mape):
                mape = 0.0
        
        return {
            'mae': mae,
            'mape': mape,
            'forecasts': forecasts,
            'actuals': actuals
        }
    
    def detect_anomalies(self, forecast_eval):
        """Detect anomalies where actual deviates significantly from forecast."""
        if forecast_eval is None:
            return []
        forecasts = forecast_eval['forecasts']
        actuals = forecast_eval['actuals']
        historical_mae = forecast_eval['mae']
        alerts = []
        for date, forecast_val in forecasts.items():
            if date in actuals.index:
                actual_val = actuals.loc[date]
                deviation = abs(actual_val - forecast_val)
                # Check if deviation exceeds threshold
                if deviation > self.alert_threshold * historical_mae:
                    alert = {
                        'date': date,
                        'forecast': forecast_val,
                        'actual': actual_val,
                        'deviation': deviation,
                        'threshold': self.alert_threshold * historical_mae,
                        'alert_type': 'HIGH_DEVIATION'
                    }
                    if self.target_column == 'num_articles':
                        ratio = actual_val / forecast_val if forecast_val > 0 else float('inf')
                        alert['ratio'] = ratio
                        alert['message'] = f"Volume {ratio:.1f}x expected → Possible crisis event"
                    elif self.target_column == 'avg_tone':
                        diff = actual_val - forecast_val
                        alert['difference'] = diff
                        
                        if diff > 1.0:  # Tone improved significantly
                            alert['message'] = f"Tone improved by {diff:.1f} points → Positive sentiment surge"
                        elif diff < -1.0:  # Tone worsened significantly
                            alert['message'] = f"Tone worsened by {abs(diff):.1f} points → Negative sentiment spike"
                        else:
                            alert['message'] = f"Tone {diff:.1f} points different than expected"
                    
                    else:
                        direction = "higher" if actual_val > forecast_val else "lower"
                        alert['message'] = (
                            f"{self.target_column} {direction} than expected "
                            f"(deviation {deviation:.1f} > {self.alert_threshold * historical_mae:.1f})"
                        )
                    
                    alerts.append(alert)
        
        return alerts

    
    def run_early_warning(self, visualize=True):
        """Run the complete early warning pipeline."""
        print(f"\n{'='*60}")
        print(f"EARLY WARNING SYSTEM: {self.target_column}")
        print(f"{'='*60}")
        
        # Generate forecasts
        forecasts = self.generate_forecasts()
        
        if forecasts is None:
            print("Insufficient data for forecasting")
            return None
        
        # Get actual values for forecast period
        actual_start = forecasts.index[0]
        actual_end = forecasts.index[-1]
        actuals = self.series.loc[actual_start:actual_end]
    
        # Add this right before evaluating forecast accuracy in run_early_warning()
        print(f"\n=== DETAILED FORECAST vs ACTUAL COMPARISON ===")
        for date in forecasts.index:
            if date in actuals.index:
                forecast_val = forecasts[date]
                actual_val = actuals[date]
                error = abs(forecast_val - actual_val)
                pct_error = abs(forecast_val - actual_val) / max(abs(actual_val), 0.001) * 100
                
                print(f"{date.date()}: Forecast={forecast_val:.1f}, Actual={actual_val:.1f}, "
                    f"AbsError={error:.1f}, PctError={pct_error:.0f}%")
        available_dates = self.series.index.intersection(forecasts.index)
        actuals = self.series.loc[available_dates]

        if len(actuals) < len(forecasts):
            print(f"Warning: Only {len(actuals)} actual values available out of {len(forecasts)} forecast days")
            if len(actuals) > 0:
                forecasts = forecasts.loc[available_dates]
            else:
                print("No actual values available for evaluation")
                return None
        
        eval_results = self.evaluate_forecast_accuracy(forecasts, actuals)
        if eval_results is None:
            print("Could not evaluate forecast accuracy")
            return None
        
        # Detect anomalies
        alerts = self.detect_anomalies(eval_results)
        
        # Print results
        print(f"\nForecast Period: {actual_start.date()} to {actual_end.date()}")
        print(f"Historical MAE: {eval_results['mae']:.2f}")
        print(f"MAPE: {eval_results['mape']:.1f}%")
        print(f"Alert Threshold: {self.alert_threshold * eval_results['mae']:.2f}")
        
        
        if alerts:
            print(f"\n🚨 ALERTS DETECTED: {len(alerts)}")
            for alert in alerts[:5]:  # Show first 5 alerts
                print(f"\nDate: {alert['date'].date()}")
                print(f"  Forecast: {alert['forecast']:.1f}")
                print(f"  Actual: {alert['actual']:.1f}")
                print(f"  Deviation: {alert['deviation']:.1f}")
                print(f"  Message: {alert['message']}")
            
            if len(alerts) > 5:
                print(f"\n... and {len(alerts) - 5} more alerts")
        else:
            print("\n✅ No alerts detected")
        
        # Visualize
        if visualize:
            self.visualize_results(forecasts, actuals, alerts, eval_results['mae'])
        
        return {
            'forecasts': forecasts,
            'actuals': actuals,
            'alerts': alerts,
            'metrics': eval_results
        }
    
    def visualize_results(self, forecasts, actuals, alerts, historical_mae):
        """Visualize forecasts, actuals, and alerts."""
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # Forecast vs Actual
        ax1 = axes[0]
        
        # Plot training data
        train_end = forecasts.index[0] - pd.Timedelta(days=1)
        train_start = train_end - pd.Timedelta(days=90)
        train_data = self.series.loc[train_start:train_end]
        
        ax1.plot(train_data.index, train_data.values, 'b-', alpha=0.7, label='Historical')
        ax1.plot(forecasts.index, forecasts.values, 'r--', label='Forecast', linewidth=2)
        ax1.plot(actuals.index, actuals.values, 'g-', label='Actual', linewidth=2)
        
        # Highlight alerts
        alert_dates = [alert['date'] for alert in alerts]
        alert_values = [actuals.loc[date] for date in alert_dates if date in actuals.index]
        
        if alert_dates:
            ax1.scatter(alert_dates, alert_values, color='red', s=100, 
                    zorder=5, label='Alerts', edgecolors='black')
        upper_band = forecasts + (self.alert_threshold * historical_mae)
        lower_band = forecasts - (self.alert_threshold * historical_mae)
        if self.target_column in ['num_articles', 'num_sources', 'num_protests', 
                                'num_violence', 'num_corruption', 'num_hr', 
                                'num_deaths', 'num_foreign_sources']:
            lower_band = lower_band.clip(lower=0)
        ax1.fill_between(forecasts.index, lower_band, upper_band, 
                        alpha=0.2, color='gray', label='Alert Threshold Band')
        ax1.set_title(f'Early Warning: {self.target_column} Forecast vs Actual')
        ax1.set_xlabel('Date')
        ax1.set_ylabel(self.target_column)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        if self.target_column in ['num_articles', 'num_sources', 'num_protests', 
                                'num_violence', 'num_corruption', 'num_hr', 
                                'num_deaths', 'num_foreign_sources']:
            ax1.set_ylim(bottom=0)
        
        # Plot deviation from forecast
        ax2 = axes[1]
        
        common_dates = forecasts.index.intersection(actuals.index)
        if len(common_dates) > 0:
            deviations = pd.Series(index=common_dates)
            for date in common_dates:
                deviations.loc[date] = abs(actuals.loc[date] - forecasts.loc[date])
            
            ax2.bar(deviations.index, deviations.values, alpha=0.7, label='Deviation')
            ax2.axhline(y=self.alert_threshold * historical_mae, color='red', 
                    linestyle='--', label=f'Alert Threshold ({self.alert_threshold}×MAE)')
            alert_deviations = [deviations.loc[date] for date in alert_dates if date in deviations.index]
            if alert_deviations:
                ax2.scatter(alert_dates[:len(alert_deviations)], alert_deviations, 
                        color='red', s=100, zorder=5, edgecolors='black')
        ax2.set_title('Deviation from Forecast')
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Absolute Deviation')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'early_warning_{self.target_column}.png', dpi=300, bbox_inches='tight')
        print(f"\n✓ Visualization saved as 'early_warning_{self.target_column}.png'")
        plt.show()

if __name__ == "__main__":
    min_required_days = 210  # Need at least 180 training + 30 forecast days
    
    if len(daily) >= min_required_days:
        # Fill any missing dates to ensure continuous time series
        daily.set_index('date', inplace=True)
        full_date_range = pd.date_range(start=daily.index.min(), 
                                        end=daily.index.max(), 
                                        freq='D')
        daily = daily.reindex(full_date_range)

        # Fill article counts with ZERO 
        count_cols = [
            'num_articles', 'num_sources', 'num_protests',
            'num_violence', 'num_corruption', 'num_hr',
            'num_deaths', 'num_foreign_sources'
        ]
        daily[count_cols] = daily[count_cols].fillna(0)

        # Tone metrics should be interpolate
        tone_cols = ['avg_tone', 'tone_std', 'tone_min', 'tone_max']
        daily[tone_cols] = daily[tone_cols].interpolate(method='linear').bfill()

        
        print(f"\n✓ Time series prepared: {len(daily)} days with filled gaps")
        
        last_date = daily.index.max()
        print(f"\nData available up to: {last_date}")
        
        forecast_start = pd.Timestamp("2025-11-02")
        
        training_end = forecast_start - pd.Timedelta(days=1)
        training_start = training_end - pd.Timedelta(days=179)  # 180 training days
        
        print(f"Training period: {training_start.date()} to {training_end.date()}")
        print(f"Forecast period: {forecast_start.date()} to {(forecast_start + pd.Timedelta(days=9)).date()}")
        
        if training_start < daily.index.min():
            print(f"⚠️ Warning: Training start date {training_start.date()} is before data start {daily.index.min().date()}")
            training_end = daily.index.max() - pd.Timedelta(days=10)  # Leave 10 days for validation
            training_start = training_end - pd.Timedelta(days=179)
            forecast_start = training_end + pd.Timedelta(days=1)
            print(f"Adjusted training period: {training_start.date()} to {training_end.date()}")
            print(f"Adjusted forecast period: {forecast_start.date()} to {(forecast_start + pd.Timedelta(days=9)).date()}")
        
        # 1. Early Warning for Article Volume
        print("\n" + "="*60)
        print("MODULE 3: EARLY-WARNING SYSTEM - ARTICLE VOLUME")
        print("="*60)
        
        ew_volume = EarlyWarningSystem(data=daily,target_column='num_articles',train_days=180,forecast_days=10,alert_threshold=2.0,  # Increased threshold for more stabilityforecast_start=forecast_start  # Use the calculated forecast start
        )
        volume_results = ew_volume.run_early_warning(visualize=True)
        
        # 2. Early Warning for Average Tone
        print("\n" + "="*60)
        print("MODULE 3: EARLY-WARNING SYSTEM - AVERAGE TONE")
        print("="*60)
        ew_tone = EarlyWarningSystem(
            data=daily,
            target_column='avg_tone',
            train_days=180,
            forecast_days=10,
            alert_threshold=1.5,
            forecast_start=forecast_start
        )
        tone_results = ew_tone.run_early_warning(visualize=True)
        
        # 3. Early Warning for Violence Coverage
        print("\n" + "="*60)
        print("MODULE 3: EARLY-WARNING SYSTEM - VIOLENCE COVERAGE")
        print("="*60)
        ew_violence = EarlyWarningSystem(
            data=daily,
            target_column='num_violence',
            train_days=180,
            forecast_days=10,
            alert_threshold=2.0,  # Higher threshold for count data
            forecast_start=forecast_start
        )
        violence_results = ew_violence.run_early_warning(visualize=True)
       

        
        # 4. Generate combined alert report
        print("\n" + "="*60)
        print("COMBINED ALERT REPORT")
        print("="*60)
        
        all_alerts = []
        if volume_results and volume_results['alerts']:
            all_alerts.extend([{'metric': 'num_articles', **a} for a in volume_results['alerts']])
        if tone_results and tone_results['alerts']:
            all_alerts.extend([{'metric': 'avg_tone', **a} for a in tone_results['alerts']])
        if violence_results and violence_results['alerts']:
            all_alerts.extend([{'metric': 'num_violence', **a} for a in violence_results['alerts']])
        
        if all_alerts:
            # Sort alerts by date
            all_alerts.sort(key=lambda x: x['date'])
            print(f"\nTotal Alerts: {len(all_alerts)}")
            print("\nDate          Metric          Forecast  Actual  Deviation  Alert")
            print("-" * 80)
            for alert in all_alerts:
                date_str = alert['date'].strftime('%Y-%m-%d')
                metric = alert['metric']
                forecast = alert.get('forecast', 0)
                actual = alert.get('actual', 0)
                deviation = alert.get('deviation', 0)
                message = alert.get('message', 'Alert')
                print(f"{date_str}  {metric:14}  {forecast:8.1f}  {actual:7.1f}  {deviation:9.1f}  {message[:45]}")
            
            alert_df = pd.DataFrame(all_alerts)
            alert_df.to_csv('combined_early_warning_alerts.csv', index=False)
            print(f"\n✓ Combined alerts saved to 'combined_early_warning_alerts.csv'")
        else:
            print("\n✅ No combined alerts detected")
    else:
        print(f"\n⚠️  Warning: Insufficient data for early warning system.")
        print(f"   Need at least {min_required_days} days, have {len(daily)}")
        print(f"   Try adjusting train_days and forecast_days parameters for shorter datasets.")
        if len(daily) >= 60:
            print(f"\n   Running with reduced parameters (30 training days, 5 forecast days)...")
            
            daily.set_index('date', inplace=True)
            
            ew_volume_short = EarlyWarningSystem(
                data=daily,
                target_column='num_articles',
                train_days=30,
                forecast_days=5,
                alert_threshold=1.5
            )
            
            volume_results = ew_volume_short.run_early_warning(visualize=True)


    