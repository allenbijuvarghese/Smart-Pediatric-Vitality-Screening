import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# WHO Lookup Tables
WHO_WFA = {
    24: (12.2, 1.4), 27: (12.6, 1.5), 30: (13.0, 1.5),
    33: (13.4, 1.6), 36: (13.9, 1.6), 39: (14.3, 1.7),
    42: (14.7, 1.7), 45: (15.1, 1.8), 48: (15.5, 1.8),
    51: (15.9, 1.9), 54: (16.3, 1.9), 57: (16.7, 2.0),
    60: (17.2, 2.0),
}

WHO_HFA = {
    24: (87.8, 3.4), 27: (90.3, 3.5), 30: (92.7, 3.6),
    33: (95.0, 3.7), 36: (97.2, 3.8), 39: (99.3, 3.9),
    42: (101.3, 4.0), 45: (103.2, 4.0), 48: (105.0, 4.1),
    51: (106.8, 4.2), 54: (108.5, 4.3), 57: (110.2, 4.3),
    60: (111.8, 4.4),
}

def get_who_zscore(age_months, value, table):
    """Linear interpolation of Z-scores for precision."""
    keys = sorted(table.keys())
    age_months = max(keys[0], min(keys[-1], float(age_months)))
    if age_months in keys:
        median, sd = table[age_months]
        return (value - median) / sd
    for i in range(len(keys) - 1):
        if keys[i] < age_months < keys[i+1]:
            k1, k2 = keys[i], keys[i+1]
            m1, sd1 = table[k1]
            m2, sd2 = table[k2]
            factor = (age_months - k1) / (k2 - k1)
            interp_median = m1 + factor * (m2 - m1)
            interp_sd = sd1 + factor * (sd2 - sd1)
            return (value - interp_median) / interp_sd
    nearest = min(keys, key=lambda k: abs(k - age_months))
    median, sd = table[nearest]
    return (value - median) / sd

print("Loading dataset...")
data = pd.read_csv("data/growth_data.csv")

print("Engineering explicit WHO clinical features...")
data['waz'] = data.apply(lambda row: get_who_zscore(row['age_months'], row['weight_kg'], WHO_WFA), axis=1)
data['haz'] = data.apply(lambda row: get_who_zscore(row['age_months'], row['height_cm'], WHO_HFA), axis=1)

# Include the new mathematically derived features
X = data[['age_months', 'weight_kg', 'height_cm', 'muac_cm', 'waz', 'haz']]
y = data['nutrition_status']

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)
print("Tuning Hyperparameters via GridSearchCV...")
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}

rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
print(f"Best params found: {grid_search.best_params_}")
print(f"Test Accuracy: {best_model.score(X_test, y_test)*100:.2f}%")

joblib.dump(best_model, "models/growth_model.pkl")
joblib.dump(encoder, "models/growth_encoder.pkl")

print("Growth model optimized and trained successfully!\nYou can now safely utilize this in app.py!")