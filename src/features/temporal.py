"""Temporal feature extraction for Sentinel-2 time series (Track B)."""

import numpy as np
import xarray as xr
import pandas as pd
from loguru import logger
from typing import Dict, List, Optional, Tuple, Union
from scipy import signal
from scipy.stats import linregress


def extract_temporal_features(
    time_series: np.ndarray,
    timestamps: np.ndarray,
    freq: str = 'D',  # daily frequency for resampling
) -> Dict[str, np.ndarray]:
    """
    Extract temporal features from a time series per pixel/patch.

    Args:
        time_series: Array of shape (n_timesteps, n_pixels) or (n_timesteps, n_samples)
        timestamps: Datetime array of length n_timesteps
        freq: Resampling frequency

    Returns:
        Dict of temporal features per pixel/sample
    """
    # Ensure 2D: (n_timesteps, n_locations)
    if time_series.ndim == 1:
        time_series = time_series[:, np.newaxis]
    elif time_series.ndim > 2:
        # Flatten spatial dims
        orig_shape = time_series.shape
        time_series = time_series.reshape(orig_shape[0], -1)

    n_timesteps, n_locations = time_series.shape

    # Convert timestamps to pandas DatetimeIndex
    if not isinstance(timestamps, pd.DatetimeIndex):
        timestamps = pd.DatetimeIndex(timestamps)

    # Create DataFrame for easier manipulation
    df = pd.DataFrame(time_series, index=timestamps)
    df.index.name = 'time'

    features = {}

    # 1. Basic temporal statistics
    features['temp_mean'] = df.mean(axis=0).values
    features['temp_std'] = df.std(axis=0).values
    features['temp_min'] = df.min(axis=0).values
    features['temp_max'] = df.max(axis=0).values
    features['temp_median'] = df.median(axis=0).values
    features['temp_range'] = features['temp_max'] - features['temp_min']
    features['temp_cv'] = features['temp_std'] / (features['temp_mean'] + 1e-10)

    # 2. Trend (linear regression slope)
    # Use ordinal dates for regression
    x_ordinal = timestamps.view('int64') / 1e9  # seconds since epoch
    x_ordinal = (x_ordinal - x_ordinal[0]) / (365.25 * 24 * 3600)  # years since start

    slopes = []
    intercepts = []
    r_values = []
    p_values = []

    for loc in range(n_locations):
        y = df.iloc[:, loc].values
        valid = ~np.isnan(y)
        if valid.sum() >= 3:
            slope, intercept, r_val, p_val, _ = linregress(x_ordinal[valid], y[valid])
            slopes.append(slope)
            intercepts.append(intercept)
            r_values.append(r_val)
            p_values.append(p_val)
        else:
            slopes.append(np.nan)
            intercepts.append(np.nan)
            r_values.append(np.nan)
            p_values.append(np.nan)

    features['temp_trend_slope'] = np.array(slopes)
    features['temp_trend_intercept'] = np.array(intercepts)
    features['temp_trend_r'] = np.array(r_values)
    features['temp_trend_p'] = np.array(p_values)

    # 3. Seasonality (if enough data)
    if n_timesteps >= 12:
        # Resample to monthly and compute seasonal decomposition
        df_monthly = df.resample('M').mean()

        # Simple harmonic features: sin/cos of month
        months = df_monthly.index.month.values
        features['seasonal_sin'] = np.sin(2 * np.pi * months / 12).mean()  # single value
        features['seasonal_cos'] = np.cos(2 * np.pi * months / 12).mean()

        # Seasonal amplitude (max - min of monthly means)
        monthly_means = df_monthly.mean(axis=0).values
        features['seasonal_amplitude'] = np.nanmax(monthly_means) - np.nanmin(monthly_means)

        # Peak month
        features['peak_month'] = np.argmax(monthly_means) + 1  # 1-12

    # 4. Autocorrelation (lag-1)
    acf1 = []
    for loc in range(n_locations):
        y = df.iloc[:, loc].values
        valid = ~np.isnan(y)
        if valid.sum() >= 10:
            y_valid = y[valid]
            acf = np.corrcoef(y_valid[:-1], y_valid[1:])[0, 1]
            acf1.append(acf if not np.isnan(acf) else 0)
        else:
            acf1.append(np.nan)
    features['temp_acf1'] = np.array(acf1)

    # 5. Change detection features
    # Number of significant changes (diff > 2*std)
    diff = np.diff(time_series, axis=0)
    diff_std = np.nanstd(diff, axis=0)
    diff_mean = np.nanmean(np.abs(diff), axis=0)
    features['temp_n_changes'] = np.sum(np.abs(diff) > 2 * diff_std, axis=0)
    features['temp_mean_abs_change'] = diff_mean

    # 6. Persistence / anomaly duration
    # For each location, find runs of high values (> mean + std)
    anomaly_duration = []
    for loc in range(n_locations):
        y = df.iloc[:, loc].values
        threshold = np.nanmean(y) + np.nanstd(y)
        is_anomaly = y > threshold
        # Find consecutive runs
        runs = []
        current_run = 0
        for val in is_anomaly:
            if val:
                current_run += 1
            else:
                if current_run > 0:
                    runs.append(current_run)
                current_run = 0
        if current_run > 0:
            runs.append(current_run)
        anomaly_duration.append(np.max(runs) if runs else 0)
    features['temp_max_anomaly_duration'] = np.array(anomaly_duration)

    # 7. Timing features
    # Date of annual maximum
    if n_timesteps > 10:
        # Group by year
        years = timestamps.year
        unique_years = np.unique(years)
        annual_max_dates = []
        for loc in range(n_locations):
            y = df.iloc[:, loc].values
            dates = []
            for yr in unique_years:
                yr_mask = (years == yr)
                if yr_mask.any():
                    yr_data = y[yr_mask]
                    yr_times = timestamps[yr_mask]
                    if not np.all(np.isnan(yr_data)):
                        max_idx = np.nanargmax(yr_data)
                        dates.append(yr_times[max_idx].dayofyear)
            annual_max_dates.append(np.nanmean(dates) if dates else np.nan)
        features['temp_annual_max_doy'] = np.array(annual_max_dates)

    return features


def compute_trend(
    y: np.ndarray,
    x: np.ndarray = None,
) -> Tuple[float, float, float, float]:
    """
    Compute linear trend for a single time series.

    Returns:
        (slope, intercept, r_value, p_value)
    """
    if x is None:
        x = np.arange(len(y))
    valid = ~np.isnan(y)
    if valid.sum() < 3:
        return np.nan, np.nan, np.nan, np.nan
    return linregress(x[valid], y[valid])[:4]


def compute_seasonality(
    ts: np.ndarray,
    period: int = 12,
) -> Dict[str, float]:
    """
    Compute seasonality features using STL decomposition or harmonic fit.

    Args:
        ts: 1D time series
        period: Seasonal period (e.g., 12 for monthly)

    Returns:
        Dict with seasonal strength, peak phase, etc.
    """
    from scipy.signal import periodogram

    valid = ~np.isnan(ts)
    if valid.sum() < period * 2:
        return {'seasonal_strength': np.nan, 'peak_phase': np.nan}

    ts_clean = ts[valid]

    # Periodogram to find dominant frequency
    freqs, power = periodogram(ts_clean, fs=1.0)
    # Find peak in seasonal band
    seasonal_band = (freqs > 0.5/period) & (freqs < 2.0/period)
    if seasonal_band.any():
        peak_idx = np.argmax(power[seasonal_band])
        peak_freq = freqs[seasonal_band][peak_idx]
        seasonal_strength = power[seasonal_band][peak_idx] / np.sum(power)
        peak_phase = 2 * np.pi * peak_freq * np.arange(len(ts_clean))
    else:
        seasonal_strength = 0
        peak_phase = 0

    return {
        'seasonal_strength': seasonal_strength,
        'peak_frequency': peak_freq if seasonal_band.any() else np.nan,
        'peak_phase': peak_phase,
    }


def temporal_aggregations(
    df: pd.DataFrame,
    windows: List[str] = ['7D', '30D', '90D'],
) -> pd.DataFrame:
    """
    Compute rolling window aggregations for time series DataFrame.

    Args:
        df: DataFrame with DatetimeIndex and locations as columns
        windows: List of window strings (pandas offset aliases)

    Returns:
        DataFrame with aggregated features
    """
    features_list = []

    for window in windows:
        # Rolling statistics
        roll = df.rolling(window, min_periods=1)

        for stat_name, stat_func in [
            ('mean', 'mean'),
            ('std', 'std'),
            ('min', 'min'),
            ('max', 'max'),
            ('median', 'median'),
        ]:
            rolled = getattr(roll, stat_func)()
            # Take last value of each window as feature
            last_vals = rolled.iloc[-1].values
            for loc_idx in range(len(last_vals)):
                features_list.append({
                    'location': loc_idx,
                    'window': window,
                    'stat': stat_name,
                    'value': last_vals[loc_idx],
                })

    return pd.DataFrame(features_list)


def anomaly_timing_features(
    anomaly_scores: np.ndarray,
    timestamps: np.ndarray,
    threshold: float = None,
) -> Dict[str, np.ndarray]:
    """
    Extract timing features from anomaly score time series.

    Args:
        anomaly_scores: (n_timesteps, n_locations)
        timestamps: Datetime array
        threshold: Anomaly threshold (default: mean + 2*std)

    Returns:
        Dict of timing features
    """
    if threshold is None:
        threshold = np.nanmean(anomaly_scores, axis=0) + 2 * np.nanstd(anomaly_scores, axis=0)

    n_timesteps, n_locations = anomaly_scores.shape
    features = {}

    # First anomaly date
    first_anomaly = []
    last_anomaly = []
    n_anomalies = []
    total_anomaly_duration = []

    for loc in range(n_locations):
        scores = anomaly_scores[:, loc]
        thresh = threshold[loc] if np.isscalar(threshold) else threshold
        is_anom = scores > thresh

        anomaly_indices = np.where(is_anom)[0]

        if len(anomaly_indices) > 0:
            first_anomaly.append(timestamps[anomaly_indices[0]])
            last_anomaly.append(timestamps[anomaly_indices[-1]])
            n_anomalies.append(len(anomaly_indices))
            total_anomaly_duration.append(len(anomaly_indices))
        else:
            first_anomaly.append(pd.NaT)
            last_anomaly.append(pd.NaT)
            n_anomalies.append(0)
            total_anomaly_duration.append(0)

    features['first_anomaly_date'] = np.array(first_anomaly, dtype='datetime64[ns]')
    features['last_anomaly_date'] = np.array(last_anomaly, dtype='datetime64[ns]')
    features['n_anomalies'] = np.array(n_anomalies)
    features['total_anomaly_duration'] = np.array(total_anomaly_duration)

    # Seasonality of anomalies
    if isinstance(timestamps, pd.DatetimeIndex):
        anomaly_months = []
        for loc in range(n_locations):
            scores = anomaly_scores[:, loc]
            thresh = threshold[loc] if np.isscalar(threshold) else threshold
            is_anom = scores > thresh
            if is_anom.any():
                anomaly_months.append(timestamps[is_anom].month.values)
            else:
                anomaly_months.append(np.array([]))

        features['anomaly_months'] = anomaly_months

    return features


def compute_persistence(
    binary_series: np.ndarray,
    min_duration: int = 1,
) -> np.ndarray:
    """
    Compute persistence (consecutive True runs) for boolean time series.

    Args:
        binary_series: (n_timesteps, n_locations) boolean
        min_duration: Minimum run length to count

    Returns:
        Array of max persistence per location
    """
    n_timesteps, n_locations = binary_series.shape
    max_persistence = np.zeros(n_locations)

    for loc in range(n_locations):
        series = binary_series[:, loc]
        current = 0
        max_run = 0
        for val in series:
            if val:
                current += 1
                max_run = max(max_run, current)
            else:
                current = 0
        max_persistence[loc] = max_run if max_run >= min_duration else 0

    return max_persistence


if __name__ == "__main__":
    # Test
    np.random.seed(42)
    n_timesteps = 50
    n_locations = 20
    dates = pd.date_range('2020-01-01', periods=n_timesteps, freq='M')
    ts = np.random.randn(n_timesteps, n_locations).cumsum(axis=0) + 10
    ts += np.sin(np.arange(n_timesteps) * 2 * np.pi / 12)[:, np.newaxis]  # Seasonal

    print("Testing temporal feature extraction...")
    features = extract_temporal_features(ts, dates)
    for k, v in features.items():
        print(f"  {k}: shape={v.shape}, mean={np.nanmean(v):.4f}")