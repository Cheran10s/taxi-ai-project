import joblib
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType
import xgboost as xgb

# Load model
model = joblib.load("../backend/model.pkl")

# 🔥 FIX: remove feature names
if hasattr(model, "get_booster"):
    booster = model.get_booster()
    booster.feature_names = None

# Define input shape
initial_type = [('input', FloatTensorType([None, 6]))]

# Convert model
onnx_model = onnxmltools.convert_xgboost(model, initial_types=initial_type)

# Save ONNX model
onnxmltools.utils.save_model(onnx_model, "model.onnx")

print("✅ ONNX model created successfully!")