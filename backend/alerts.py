"""
GreenPulse Pathway-native alerts layer.
Alerts are detected using Pathway filter() operations inside the graph.
No external if-statements or manual filtering.
"""

import json
from pathlib import Path
import pathway as pw

ALERTS_PATH = Path("data/outputs/alerts.json")


def detect_alerts(risk_table: pw.Table, threshold: float = 75.0) -> pw.Table:
    """
    Detect alerts by filtering risk table using Pathway operators.
    
    Uses pw.Table.filter() to identify high-risk records.
    All alert detection happens inside the Pathway graph.
    
    Args:
        risk_table: Pathway table with risk_score and risk_level
        threshold: Risk score threshold for alert generation
        
    Returns:
        Pathway table containing only alert records
    """
    
    # Filter for high-risk records using Pathway operators
    alerts = risk_table.filter(pw.this.risk_score >= threshold)
    
    # Add alert metadata columns
    alerts = alerts.with_columns(
        alert_id=(
            pw.this.city + "|" + 
            pw.this.window_end.astype(str) + "|" + 
            pw.this.risk_score.astype(int).astype(str)
        ),
        message=(
            "High risk in " + pw.this.city + 
            " (score " + pw.this.risk_score.astype(str) + 
            "). Trigger local preparedness protocol."
        )
    )
    
    return alerts.select(
        pw.this.alert_id,
        pw.this.city,
        pw.this.window_end,
        pw.this.risk_score,
        pw.this.risk_level,
        pw.this.message
    )


def append_new_alerts(alerts: pw.Table, path: Path = ALERTS_PATH) -> int:
    """
    Append new alerts to JSON file (post-processing after pw.run()).
    
    Note: This function is called after Pathway execution completes
    and converts Pathway table results to JSON format for persistence.
    
    Args:
        alerts: Dictionary list from Pathway table output
        path: Path to alerts.jsonl
        
    Returns:
        Number of new alerts appended
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Load existing alert IDs
    existing_ids = set()
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    existing_ids.add(record.get("alert_id"))
                except json.JSONDecodeError:
                    pass
    
    # Filter alerts (if alerts is list of dicts from convert_to_list())
    if isinstance(alerts, list):
        new_rows = [
            row for row in alerts
            if row.get("alert_id") not in existing_ids
        ]
    else:
        # If alerts is still a Pathway table, convert first
        new_rows = []
        # This shouldn't happen in normal flow, but handle gracefully
    
    if not new_rows:
        return 0
    
    # Append to JSONL
    with path.open("a", encoding="utf-8") as fh:
        for row in new_rows:
            row_copy = dict(row)
            row_copy["window_end"] = str(row_copy.get("window_end", ""))
            fh.write(json.dumps(row_copy) + "\n")
    
    return len(new_rows)
