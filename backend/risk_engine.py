"""
GreenPulse Pathway-native risk engine.
Risk computation is performed inside the Pathway graph using with_columns().
All calculations are streaming and incremental.
"""

from dataclasses import dataclass
import pathway as pw


@dataclass
class RiskConfig:
    heat_weight: float = 0.40
    pollution_weight: float = 0.30
    rain_weight: float = 0.30
    high_threshold: float = 75.0
    medium_threshold: float = 40.0


def compute_risk(windowed: pw.Table, config: RiskConfig = RiskConfig()) -> pw.Table:
    """
    Compute risk score inside Pathway graph.
    
    Risk formula:
    risk_score = (avg_temp / 50 * 100 * heat_weight) +
                 (avg_aqi / 500 * 100 * pollution_weight) +
                 (total_rain / 100 * 100 * rain_weight)
    
    All computation happens within the Pathway graph using with_columns.
    No external calculation required.
    
    Args:
        windowed: Pathway table with windowed metrics
        config: Risk configuration parameters
        
    Returns:
        Pathway table with risk_score and risk_level columns
    """
    
    risk = windowed.with_columns(
        # Normalize each component to 0-100 scale and apply weights
        heat_component=(
            (pw.this.avg_temp / 50.0).clip(min=0.0, max=1.0) * 100.0 * config.heat_weight
        ),
        pollution_component=(
            (pw.this.avg_aqi / 500.0).clip(min=0.0, max=1.0) * 100.0 * config.pollution_weight
        ),
        rain_component=(
            (pw.this.total_rain / 100.0).clip(min=0.0, max=1.0) * 100.0 * config.rain_weight
        ),
    )
    
    # Compute final risk score
    risk = risk.with_columns(
        risk_score=(
            (pw.this.heat_component + 
             pw.this.pollution_component + 
             pw.this.rain_component).round(2)
        )
    )
    
    # Determine risk level based on thresholds
    risk = risk.with_columns(
        risk_level=pw.if_else(
            pw.this.risk_score >= config.high_threshold,
            "HIGH",
            pw.if_else(
                pw.this.risk_score >= config.medium_threshold,
                "MEDIUM",
                "LOW"
            )
        )
    )
    
    return risk
