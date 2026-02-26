"""
GreenPulse Pathway-native transformations layer.
Uses pw.temporal.tumbling() for streaming window operations.
All computations are incremental and streaming.
"""

from dataclasses import dataclass
import pathway as pw


@dataclass
class TransformConfig:
    window_minutes: int = 1
    trend_points: int = 15


def compute_windows(weather: pw.Table, config: TransformConfig = TransformConfig()) -> pw.Table:
    """
    Compute tumbling window aggregations over streaming weather data.
    
    Uses Pathway's temporal window operators to incrementally compute:
    - Average temperature per window
    - Average humidity per window
    - Average AQI per window
    - Average wind per window
    - Total rainfall per window
    - Sample count per window
    
    Args:
        weather: Input Pathway table with streaming weather data
        config: Transform configuration with window duration
        
    Returns:
        Pathway table with windowed aggregations
    """
    
    # Define window duration in milliseconds
    window_duration_ms = config.window_minutes * 60 * 1000
    
    # Apply tumbling window with reducers
    windowed = weather.with_columns(
        window_end=pw.this._pw_shard  # Placeholder maintained by Pathway
    ).windowby(
        pw.this.city,
        pw.temporal.tumbling(duration=window_duration_ms),
        avg_temp=pw.reducers.mean(pw.this.temperature),
        avg_humidity=pw.reducers.mean(pw.this.humidity),
        avg_aqi=pw.reducers.mean(pw.this.aqi),
        avg_wind=pw.reducers.mean(pw.this.wind),
        total_rain=pw.reducers.sum(pw.this.rainfall),
        sample_count=pw.reducers.count(),
    )
    
    return windowed


def latest_per_city(windowed: pw.Table) -> pw.Table:
    """
    Extract latest window metrics per city.
    
    Args:
        windowed: Pathway table with windowed aggregations
        
    Returns:
        Pathway table with latest metrics per city
    """
    # Group by city and take most recent row per city
    latest = windowed.groupby(pw.this.city).reduce(
        city=pw.this.city,
        window_end=pw.this.window_end,
        avg_temp=pw.this.avg_temp,
        avg_humidity=pw.this.avg_humidity,
        avg_aqi=pw.this.avg_aqi,
        avg_wind=pw.this.avg_wind,
        total_rain=pw.this.total_rain,
        sample_count=pw.this.sample_count,
    )
    
    return latest
