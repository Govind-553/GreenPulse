# 🌍 GreenPulse AI - Pathway-Native Streaming System

## Overview

**GreenPulse** is a fully Pathway-native streaming AI system for real-time environmental risk assessment. It ingests live weather data, computes rolling risk using temporal windows, generates event-driven alerts, and performs hybrid RAG-based advisory retrieval.

### ✅ Key Highlights

✅ **100% Pathway-Native** - All computation inside Pathway graphs  
✅ **True Streaming** - `pw.io.csv.read()` in streaming mode  
✅ **Temporal Windows** - `pw.temporal.tumbling()` with `pw.reducers`  
✅ **Incremental Risk** - Risk computed inside graph via `with_columns()`  
✅ **Event-Driven Alerts** - Pure `pw.Table.filter()` operations  
✅ **Hybrid RAG** - DocumentStore with SentenceTransformer embeddings  
✅ **Windows Compatible** - Runs on Windows with pip-installed Pathway  
✅ **Single Execution** - `pw.run()` as the only execution driver  

---

## Quick Start

### 1. Install & Setup

```bash
cd GreenPulse
python -m venv green_env
source green_env/bin/activate  # Windows: green_env\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Project

**Terminal 1 - Data Generator:**
```bash
python -m backend.simulator --seed --stream
```

**Terminal 2 - Pathway Pipeline:**
```bash
python -m backend.pipeline
```

**Terminal 3 - Dashboard:**
```bash
streamlit run backend/app.py
```

Visit: `http://localhost:8501`

---

## System Architecture

```
┌──────────────────────────────────────────────────┐
│          PATHWAY COMPUTATION GRAPH              │
├──────────────────────────────────────────────────┤
│                                                  │
│  pw.io.csv.read(..., mode="streaming")         │
│           ↓                                      │
│  pw.temporal.tumbling()  [60s windows]          │
│  ├─ avg_temp, avg_aqi, total_rain              │
│  ├─ via: pw.reducers.mean(), .sum(), .count()  │
│           ↓                                      │
│  with_columns()  [Risk Computation]            │
│  ├─ heat = temp/50 × 100 × 0.4                 │
│  ├─ pollution = aqi/500 × 100 × 0.3            │
│  ├─ rain = rain/100 × 100 × 0.3                │
│  ├─ risk_score = sum                            │
│  ├─ risk_level = HIGH/MEDIUM/LOW               │
│           ↓                                      │
│  pw.Table.filter()  [Alerts]                   │
│  └─ risk_score >= 75.0                          │
│           ↓                                      │
│  pw.io.csv.write()  [Outputs]                  │
│  ├─ latest_metrics.csv                         │
│  ├─ risk_timeseries.csv                        │
│           ↓                                      │
│  pw.run()  ← SINGLE EXECUTION POINT             │
│                                                  │
└──────────────────────────────────────────────────┘
```

---

## Project Structure

```
GREENPULSE/
├── backend/
│   ├── __init__.py              # Package
│   ├── ingestion.py             # 🌊 CSV streaming
│   ├── transformations.py       # 📊 Windowing
│   ├── risk_engine.py           # ⚠️ Risk calc
│   ├── alerts.py                # 🚨 Alert filter
│   ├── rag_module.py            # 🤖 RAG
│   ├── simulator.py             # 💾 Data gen
│   ├── pipeline.py              # 🔗 Main
│   └── app.py                   # 🎨 UI
│
├── data/
│   ├── weather_stream.csv
│   ├── guidelines/
│   │   ├── flood.txt
│   │   ├── heatwave.txt
│   │   └── pollution.txt
│   └── outputs/
│       ├── latest_metrics.csv
│       ├── risk_timeseries.csv
│       ├── alerts.jsonl
│       └── status.json
│
├── requirements.txt
└── README.md
```

## Hack for Green Bharat - Pathway Track ✨

**Requirements Met:**

1. ✅ Pathway ingestion layer
2. ✅ Windowed aggregations
3. ✅ In-graph risk computation
4. ✅ Alert filtering via filter()
5. ✅ DocumentStore for RAG
6. ✅ xpack import
7. ✅ pw.run() execution
8. ✅ No pandas backend
9. ✅ Windows compatible
10. ✅ Fully streaming

---

## License

Educational & research use. Part of Hack for Green Bharat 🌱
