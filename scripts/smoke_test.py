
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(SRC))

try:
    import streamlit
    import main
    from dashboard_logic import (
        train_random_forest,
        detect_spectral_anomalies,
    )

    print("Streamlit import: OK")
    print("Application import: OK")
    print("Dashboard logic import: OK")

except Exception as exc:
    print(f"Verification failed: {type(exc).__name__}: {exc}")
    sys.exit(1)

print("Verification technique: OK")
