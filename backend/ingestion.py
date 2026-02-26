"""
GreenPulse Pathway-native streaming ingestion layer.
Uses pw.io.csv.read() in streaming mode for real-time data acquisition.
"""

import pathway as pw
import json
from pathlib import Path
from datetime import datetime

DATA_PATH = Path("data/weather_stream.csv")

# Schema definition for streamed weather data
class WeatherData(pw.Schema):
    city: str
    temperature: float
    humidity: float
    aqi: float
    rainfall: float
    wind: float
    timestamp: str


def get_weather_stream(path: Path = DATA_PATH) -> pw.Table:
    """
    Ingestion function: reads CSV in streaming mode.
    
    Pathway automatically detects new rows appended to the CSV file.
    No polling loops required.
    
    Args:
        path: Path to weather_stream.csv
        
    Returns:
        A Pathway table with streaming weather data
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Ensure file exists with headers
    if not path.exists():
        path.write_text("city,temperature,humidity,aqi,rainfall,wind,timestamp\n")
    
    # Read CSV in streaming mode - Pathway auto-detects new rows
    weather_table = pw.io.csv.read(
        str(path),
        schema=WeatherData,
        mode="streaming"
    )
    
    return weather_table


def ensure_stream_file(path: Path = DATA_PATH) -> Path:
    """Ensure the stream file exists with proper headers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        path.write_text("city,temperature,humidity,aqi,rainfall,wind,timestamp\n")
    return path


def append_events(events: list, path: Path = DATA_PATH) -> None:
    """
    Append synthetic events to the stream file.
    This is only used by simulator.py to generate test data.
    The Pathway ingestion layer automatically detects these appends.
    
    Args:
        events: List of dicts with weather data
        path: Path to weather_stream.csv
    """
    ensure_stream_file(path)
    if not events:
        return
    
    # Append rows to CSV - Pathway will detect these changes in streaming mode
    with path.open("a", encoding="utf-8") as f:
        for event in events:
            row = ",".join(str(event.get(col, "")) for col in [
                "city", "temperature", "humidity", "aqi", "rainfall", "wind", "timestamp"
            ])
            f.write(row + "\n")


def write_json(path: Path, payload: dict) -> None:
    """Write JSON output to file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def utc_now_iso() -> str:
    """Return current UTC time in ISO format."""
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
