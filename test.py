import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "notebooks"))

from src.functions.database import load_data, load_failure_types
from src.utils.preprocessing import engineer_features, prepare_dataset
from src.functions.model import train

data = load_data()

data = engineer_features(data)
X_train, X_test, y_train, y_test = prepare_dataset(data)

model = train(X_train, y_train)

print(model)