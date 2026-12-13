import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# -----------------------------
# DATASET PATH
# -----------------------------
dataset_path = "data/CP-AnemiC dataset"

classes = ["Anemic", "Non-Anemic"]

X = []
y = []

# -----------------------------
# CLAHE NORMALIZATION
# -----------------------------
def normalize_illumination(img):
    """Normalize image brightness using CLAHE on LAB L-channel."""
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_lab[:, :, 0] = clahe.apply(img_lab[:, :, 0])
    return cv2.cvtColor(img_lab, cv2.COLOR_LAB2BGR)

# -----------------------------
# FEATURE EXTRACTION
# -----------------------------
def extract_features(img):
    """Extract rich color features from the conjunctiva region."""

    # Step 1: Normalize illumination first
    img = normalize_illumination(img)

    # Step 2: Resize
    img = cv2.resize(img, (128, 128))

    # Step 3: Crop conjunctiva region
    # Conjunctiva (inner eyelid) is typically at bottom-center of eye images
    h, w, _ = img.shape
    crop = img[int(h * 0.5):int(h * 0.9), int(w * 0.2):int(w * 0.8)]

    # Fallback: if crop is too small, use full image
    if crop.size == 0:
        crop = img

    # --- RGB features ---
    img_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    mean_r = np.mean(img_rgb[:, :, 0])
    mean_g = np.mean(img_rgb[:, :, 1])
    mean_b = np.mean(img_rgb[:, :, 2])
    std_r  = np.std(img_rgb[:, :, 0])
    std_g  = np.std(img_rgb[:, :, 1])
    std_b  = np.std(img_rgb[:, :, 2])

    rg_ratio      = mean_r / (mean_g + 1e-5)
    rb_ratio      = mean_r / (mean_b + 1e-5)
    redness_index = mean_r / (mean_r + mean_g + mean_b + 1e-5)  # normalized

    # --- HSV features (Saturation captures pallor well) ---
    img_hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mean_h = np.mean(img_hsv[:, :, 0])
    mean_s = np.mean(img_hsv[:, :, 1])  # LOW = pale = anemic
    mean_v = np.mean(img_hsv[:, :, 2])
    std_s  = np.std(img_hsv[:, :, 1])
    std_v  = np.std(img_hsv[:, :, 2])

    # --- LAB features (perceptual color space) ---
    img_lab   = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    mean_l    = np.mean(img_lab[:, :, 0])   # Lightness
    mean_a    = np.mean(img_lab[:, :, 1])   # Red-Green axis (key for anemia)
    mean_b_ch = np.mean(img_lab[:, :, 2])   # Blue-Yellow axis
    std_l     = np.std(img_lab[:, :, 0])
    std_a     = np.std(img_lab[:, :, 1])

    return [
        # RGB
        mean_r, mean_g, mean_b,
        std_r, std_g, std_b,
        rg_ratio, rb_ratio, redness_index,
        # HSV
        mean_h, mean_s, mean_v,
        std_s, std_v,
        # LAB
        mean_l, mean_a, mean_b_ch,
        std_l, std_a,
    ]

# -----------------------------
# ROBUST DATA AUGMENTATION
# -----------------------------
def augment_image(img):
    """Generate variations of the image to train a more robust model."""
    variations = [img]
    
    # 1. Horizontal Flip
    variations.append(cv2.flip(img, 1))
    
    # 2. Lighting shifts (simulate different phone cameras/flash)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    # Slightly brighter
    v_bright = cv2.add(v, 25)
    v_bright = np.clip(v_bright, 0, 255)
    variations.append(cv2.cvtColor(cv2.merge((h, s, v_bright)), cv2.COLOR_HSV2BGR))
    
    # Slightly darker
    v_dark = cv2.subtract(v, 25)
    v_dark = np.clip(v_dark, 0, 255)
    variations.append(cv2.cvtColor(cv2.merge((h, s, v_dark)), cv2.COLOR_HSV2BGR))
    
    return variations

# -----------------------------
# LOAD DATASET
# -----------------------------
print("Loading dataset...")

for label, cls in enumerate(classes):
    folder = os.path.join(dataset_path, cls)

    if not os.path.exists(folder):
        print(f"WARNING: Folder not found: {folder}")
        continue

    loaded = 0
    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        for aug_img in augment_image(img):
            features = extract_features(aug_img)
            X.append(features)
            y.append(label)
            loaded += 1

    print(f"  SUCCESS {cls}: {loaded} images loaded (label={label})")

# Convert to numpy
X = np.array(X)
y = np.array(y)

print(f"\nTotal Samples: {len(X)}")
print(f"Class Distribution -> Anemic: {np.sum(y==0)}, Non-Anemic: {np.sum(y==1)}")

if len(X) == 0:
    raise ValueError("No samples loaded. Check your dataset path and folder names.")

# Warn if heavily imbalanced
ratio = np.sum(y == 0) / (np.sum(y == 1) + 1e-5)
if ratio < 0.5 or ratio > 2.0:
    print("WARNING: Dataset is imbalanced. Consider augmentation or class_weight='balanced'.")

# -----------------------------
# TRAIN / TEST SPLIT
# -----------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# FEATURE SCALING
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)   # ← transform only, never fit again

# -----------------------------
# RANDOM FOREST MODEL
# -----------------------------
model = RandomForestClassifier(
    n_estimators=500,
    max_depth=10,
    min_samples_split=5,
    class_weight="balanced",   # handles imbalanced datasets
    random_state=42,
    n_jobs=-1                  # use all CPU cores
)

print("\nTraining model...")
model.fit(X_train, y_train)

# -----------------------------
# EVALUATION
# -----------------------------
y_pred = model.predict(X_val)

accuracy = accuracy_score(y_val, y_pred)
print(f"\n{'='*45}")
print(f"  Validation Accuracy: {accuracy * 100:.2f}%")
print(f"{'='*45}")
print("\nClassification Report:\n")
print(classification_report(y_val, y_pred, target_names=classes))

print("Confusion Matrix:")
cm = confusion_matrix(y_val, y_pred)
print(f"  TN={cm[1][1]}  FP={cm[1][0]}")
print(f"  FN={cm[0][1]}  TP={cm[0][0]}")

# Feature importance
feature_names = [
    "mean_r","mean_g","mean_b","std_r","std_g","std_b",
    "rg_ratio","rb_ratio","redness_index",
    "mean_h","mean_s","mean_v","std_s","std_v",
    "mean_l","mean_a","mean_b_ch","std_l","std_a"
]
importances = model.feature_importances_
top5 = sorted(zip(importances, feature_names), reverse=True)[:5]
print("\nTop 5 Most Important Features:")
for imp, name in top5:
    print(f"  {name}: {imp:.4f}")

# -----------------------------
# SAVE MODEL + SCALER
# -----------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(model,  "models/anemia_color_model.pkl")
joblib.dump(scaler, "models/anemia_scaler.pkl")

print("\nSUCCESS: Model and scaler saved to models/")
print("   -> anemia_color_model.pkl")
print("   -> anemia_scaler.pkl  (MUST load this at inference too!)")


# -----------------------------
# INFERENCE HELPER (copy this to your Flask app)
# -----------------------------
def predict_anemia(image_path: str) -> dict:
    """
    Predict anemia from a conjunctiva image.
    Returns: { 'prediction': 'Anemic'|'Non-Anemic', 'confidence': float }
    """
    model_loaded  = joblib.load("models/anemia_color_model.pkl")
    scaler_loaded = joblib.load("models/anemia_scaler.pkl")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    features = extract_features(img)
    features_scaled = scaler_loaded.transform([features])

    pred  = model_loaded.predict(features_scaled)[0]
    proba = model_loaded.predict_proba(features_scaled)[0]

    return {
        "prediction": classes[pred],
        "confidence": round(float(np.max(proba)) * 100, 2)
    }