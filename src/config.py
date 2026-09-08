from pathlib import Path

# Base Paths (Absolute based on codebase layout)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
REPORTS_DIR = DATA_DIR / "reports"
PROCESSED_DIR = DATA_DIR / "processed"

# Model Configurations
SAMPLING_RATE = 256  # Hz, standard for clinical/simulated EEG
CHANNELS = ["F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]

def initialize_directories():
    """Ensure all required project directories exist."""
    for directory in [RAW_DIR, REPORTS_DIR, PROCESSED_DIR, DATA_DIR / "images"]:
        directory.mkdir(parents=True, exist_ok=True)
    print("Project directory structure initialized successfully.")

if __name__ == "__main__":
    initialize_directories()