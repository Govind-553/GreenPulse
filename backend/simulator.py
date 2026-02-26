"""
GreenPulse Simulator - Data Generation ONLY.
"""

import argparse
import random
import time
import os
import requests
from dotenv import load_dotenv
from datetime import datetime, timedelta
from pathlib import Path

load_dotenv()
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")

try:
    from backend.ingestion import append_events, ensure_stream_file
except ModuleNotFoundError:
    from ingestion import append_events, ensure_stream_file

DEFAULT_CITIES = [
    "Delhi",
    "Mumbai",
    "Bengaluru",
    "Kolkata",
    "Chennai",
    "Hyderabad",
    "Pune",
    "Ahmedabad",
    "Jaipur",
    "Lucknow",
    "Surat",
    "Bhopal",
]


def synth_event(city: str, ts: datetime) -> dict:
    """Generate a synthetic or real weather event."""
    if WEATHER_API_KEY:
        try:
            url = f"http://api.weatherapi.com/v1/current.json?key={WEATHER_API_KEY}&q={city}&aqi=yes"
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            data = response.json()
            current = data["current"]
            
            aqi_val = 50.0
            if "air_quality" in current:
                aqi_data = current["air_quality"]
                if "pm2_5" in aqi_data:
                    aqi_val = round(aqi_data["pm2_5"] * 2.5, 2)
                    if aqi_val > 500: aqi_val = 500.0
                elif "us-epa-index" in aqi_data:
                    epa = aqi_data["us-epa-index"]
                    mapping = {1: 25, 2: 75, 3: 125, 4: 175, 5: 250, 6: 400}
                    aqi_val = float(mapping.get(epa, 50.0))

            return {
                "city": city,
                "temperature": round(current["temp_c"], 2),
                "humidity": round(current["humidity"], 2),
                "aqi": aqi_val,
                "rainfall": round(current["precip_mm"], 2),
                "wind": round(current["wind_kph"], 2),
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            }
        except Exception as e:
            # Fall back to synthetic data silently to prevent pipeline crashes
            pass

    return {
        "city": city,
        "temperature": round(random.uniform(24, 47), 2),
        "humidity": round(random.uniform(25, 96), 2),
        "aqi": round(random.uniform(35, 420), 2),
        "rainfall": round(max(0.0, random.gauss(2.5, 4.5)), 2),
        "wind": round(random.uniform(3, 60), 2),
        "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
    }


def seed(path: Path, cities: list[str], minutes: int = 120, step_seconds: int = 30) -> int:
    """
    Seed historical data into the stream file.
    
    Creates synthetic weather events over a time range.
    Each event is appended to the CSV, and Pathway will detect them.
    
    Args:
        path: Path to weather_stream.csv
        minutes: Number of historical minutes to generate
        step_seconds: Time step between events (in seconds)
        
    Returns:
        Total number of events created
    """
    ensure_stream_file(path)
    total = 0
    now = datetime.utcnow().replace(microsecond=0)
    start = now - timedelta(minutes=minutes)
    events = []

    current = start
    while current <= now:
        for city in cities:
            events.append(synth_event(city, current))
            total += 1
        current += timedelta(seconds=step_seconds)

    append_events(events, path=path)
    return total


def stream(path: Path, cities: list[str], interval_seconds: int = 2) -> None:
    """
    Continuously stream new events.
    
    In an infinite loop, appends new rows to the CSV.
    Pathway detects these appends and recomputes incrementally.
    
    Args:
        path: Path to weather_stream.csv
        interval_seconds: Time between batches
    """
    ensure_stream_file(path)
    while True:
        ts = datetime.utcnow().replace(microsecond=0)
        events = [synth_event(city, ts) for city in cities]
        append_events(events, path=path)
        print(f"Appended {len(events)} rows at {ts.isoformat()}Z")
        time.sleep(interval_seconds)


def main() -> None:
    """Command-line entry point for simulator."""
    parser = argparse.ArgumentParser(description="Data generator for GreenPulse")
    parser.add_argument("--path", default="data/weather_stream.csv", help="Path to stream CSV")
    parser.add_argument("--seed", action="store_true", help="Seed with historical data")
    parser.add_argument("--seed-minutes", type=int, default=120, help="Minutes of history to generate")
    parser.add_argument("--stream", action="store_true", help="Start continuous stream after optional seed")
    parser.add_argument("--interval", type=int, default=2, help="Interval between batch appends (seconds)")
    parser.add_argument(
        "--cities",
        default=",".join(DEFAULT_CITIES),
        help="Comma-separated city names to simulate (e.g., Delhi,Mumbai,Hyderabad).",
    )
    args = parser.parse_args()

    path = Path(args.path)
    cities = [c.strip() for c in args.cities.split(",") if c.strip()]
    if not cities:
        raise ValueError("No valid cities provided. Use --cities with at least one city.")
    
    if args.seed:
        rows = seed(path, cities=cities, minutes=args.seed_minutes)
        print(f"Seeded {rows} rows to {path}")

    if args.stream:
        print("Starting continuous stream. Press Ctrl+C to stop.")
        stream(path, cities=cities, interval_seconds=args.interval)

if __name__ == "__main__":
    main()
