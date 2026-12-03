"""Create sample sensor telemetry JSON inside data/."""

from __future__ import annotations

import json
import random
from pathlib import Path

NUM_RECORDS = 1000


def ensure_sample_data(base_dir: Path) -> Path:
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    log_path = data_dir / "iot_sensor_log.json"
    random.seed(42)
    records = []
    for _ in range(NUM_RECORDS):
        temp_c = round(random.uniform(35.0, 100.0), 1)
        vbus_v = round(random.uniform(4.0, 6.0), 2)
        alert = temp_c >= 75.0 or (temp_c >= 70.0 and vbus_v < 4.5)
        records.append(
            {
                "node": f"ESP32-N{random.randint(1, 10)}",
                "temp_c": temp_c,
                "vbus_v": vbus_v,
                "status": "thermal_alert" if alert else "ok",
            }
        )
    log_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return log_path


if __name__ == "__main__":
    p = ensure_sample_data(Path(__file__).resolve().parent)
    print(f"Generated sample telemetry at {p}")
