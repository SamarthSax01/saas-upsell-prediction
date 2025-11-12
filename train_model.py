import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
data = pd.read_csv("data.csv")

# Encode categorical
le = LabelEncoder()
data["plan_type"] = le.fit_transform(data["plan_type"])

# Split
X = data.drop(["customer_id", "upsell"], axis=1)
y = data["upsell"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = XGBClassifier()
model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, preds))

# Save model + encoder
joblib.dump(model, "upsell_model.pkl")
joblib.dump(le, "encoder.pkl")
print("Model saved!")
