import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# تحميل البيانات
data = pd.read_csv("../data/air_quality_sample.csv")

# تحديد الـ Features والـ Target
X = data[["CO", "NO2", "Temperature", "Humidity"]]
y = data["AirQualityIndex"]

# تقسيم البيانات
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# إنشاء النموذج وتدريبه
model = LinearRegression()
model.fit(X_train, y_train)

# حفظ النموذج كـ model.pkl
joblib.dump(model, "model.pkl")

print("✅ Model trained and saved as model.pkl")
