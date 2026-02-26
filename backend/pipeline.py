"""
GreenPulse Pathway Pipeline Orchestrator.

This is the heart of the system - fully Pathway-native.
All computations live inside the graph, no external polling.
Executes via pw.run() only.

Flow:
1. Ingest weather stream (pw.io.csv.read in streaming mode)
2. Compute windowed metrics (pw.temporal.tumbling)
3. Calculate risk scores (with_columns inside graph)
4. Detect alerts (filter operations on graph)
5. Output via pw.io.print() and file writers
6. Execute with pw.run()
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Any

import pathway as pw

try:
    from backend.ingestion import get_weather_stream, ensure_stream_file, utc_now_iso, write_json, append_events
    from backend.transformations import compute_windows, latest_per_city, TransformConfig
    from backend.risk_engine import compute_risk, RiskConfig
    from backend.alerts import detect_alerts, append_new_alerts
    from backend.rag_module import build_rag, build_advisory
except ModuleNotFoundError:
    from ingestion import get_weather_stream, ensure_stream_file, utc_now_iso, write_json, append_events
    from transformations import compute_windows, latest_per_city, TransformConfig
    from risk_engine import compute_risk, RiskConfig
    from alerts import detect_alerts, append_new_alerts
    from rag_module import build_rag, build_advisory

OUTPUT_DIR = Path("data/outputs")
LATEST_METRICS = OUTPUT_DIR / "latest_metrics.csv"
RISK_SERIES = OUTPUT_DIR / "risk_timeseries.csv"
ALERTS_PATH = OUTPUT_DIR / "alerts.json"
STATUS_FILE = OUTPUT_DIR / "status.json"


class PathwayPipeline:
    """Complete Pathway-native pipeline."""
    
    def __init__(
        self,
        stream_path: Path = Path("data/weather_stream.csv"),
        transform_cfg: TransformConfig = TransformConfig(),
        risk_cfg: RiskConfig = RiskConfig(),
    ):
        self.stream_path = stream_path
        self.transform_cfg = transform_cfg
        self.risk_cfg = risk_cfg
        self.output_dir = OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.weather_table = None
        self.metrics_table = None
        self.risk_table = None
        self.alerts_table = None
        self.latest_table = None
    
    def build_graph(self) -> None:
        """
        Build the complete Pathway computation graph.
        
        All operations are defined here; nothing executes until pw.run().
        """
        # 1. INGESTION: Stream weather data
        self.weather_table = get_weather_stream(self.stream_path)
        
        # 2. TRANSFORMATIONS: Windowed aggregations
        self.metrics_table = compute_windows(self.weather_table, self.transform_cfg)
        
        # 3. RISK ENGINE: Compute risk inside graph
        self.risk_table = compute_risk(self.metrics_table, self.risk_cfg)
        
        # 4. LATEST PER CITY: Reduce to latest per city
        self.latest_table = latest_per_city(self.risk_table)
        
        # 5. ALERTS: Detect high-risk records
        self.alerts_table = detect_alerts(self.risk_table, threshold=self.risk_cfg.high_threshold)
        
        # 6. OUTPUT OPERATIONS: Write results
        # Write full risk timeseries to CSV
        pw.io.csv.write(
            self.risk_table,
            str(RISK_SERIES)
        )
        
        # Write latest metrics to CSV
        pw.io.csv.write(
            self.latest_table,
            str(LATEST_METRICS)
        )
        
        # Print risk table for monitoring
        pw.io.print(self.risk_table, "risk_table")
        
        # Print alerts for monitoring
        pw.io.print(self.alerts_table, "alerts_table")
    
    def execute(self) -> Dict[str, Any]:
        """
        Execute the pipeline via pw.run().
        Returns status information.
        """
        ensure_stream_file(self.stream_path)
        
        # Build the graph
        self.build_graph()
        
        # Execute the graph
        pw.run()
        
        # Post-processing: Generate status
        status = {
            "generated_at": utc_now_iso(),
            "backend": "pathway",
            "stream_path": str(self.stream_path),
            "status": "completed"
        }
        
        write_json(STATUS_FILE, status)
        return status


def run_pipeline(
    stream_path: Path = Path("data/weather_stream.csv"),
    window_minutes: int = 1,
) -> Dict[str, Any]:
    """
    Execute the complete Pathway pipeline.
    
    Args:
        stream_path: Path to weather stream CSV
        window_minutes: Window duration in minutes
        
    Returns:
        Status dictionary
    """
    transform_cfg = TransformConfig(window_minutes=window_minutes)
    risk_cfg = RiskConfig()
    
    pipeline = PathwayPipeline(
        stream_path=stream_path,
        transform_cfg=transform_cfg,
        risk_cfg=risk_cfg,
    )
    
    return pipeline.execute()


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="GreenPulse Pathway Pipeline")
    parser.add_argument("--stream-path", default="data/weather_stream.csv", help="Path to weather stream CSV")
    parser.add_argument("--window-minutes", type=int, default=1, help="Tumbling window duration in minutes")
    args = parser.parse_args()
    
    stream_path = Path(args.stream_path)
    status = run_pipeline(stream_path, window_minutes=args.window_minutes)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()

    print("Starting continuous pipeline loop...")
    last_row_count = -1
    while True:
        raw = load_stream(stream_path)
        if len(raw) != last_row_count:
            status = run_once(stream_path, transform_cfg, risk_cfg, requested_backend=args.backend)
            print(status)
            last_row_count = len(raw)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
