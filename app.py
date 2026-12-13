import os
import cv2
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify, redirect, url_for
from werkzeug.utils import secure_filename
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import string
import random

app = Flask(__name__)

# ─────────────────────────────────────────────
# DATABASE CONFIG
# ─────────────────────────────────────────────
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///patient.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

class Patient(db.Model):
    id = db.Column(db.String(10), primary_key=True) # E.g., 'A1B2C3'
    name = db.Column(db.String(100), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    screenings = db.relationship('Screening', backref='patient', lazy=True)

class Screening(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.String(10), db.ForeignKey('patient.id'), nullable=False)
    age_months = db.Column(db.Float, nullable=False)
    weight_kg = db.Column(db.Float, nullable=False)
    height_cm = db.Column(db.Float, nullable=False)
    muac_cm = db.Column(db.Float, nullable=False)
    health_score = db.Column(db.Integer, nullable=False)
    waz = db.Column(db.Float, nullable=False)
    haz = db.Column(db.Float, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

def generate_patient_id():
    """Generate a random 6-character alphanumeric ID"""
    while True:
        pid = ''.join(random.choices(string.ascii_uppercase + string.digits, k=6))
        if not db.session.get(Patient, pid):
            return pid

with app.app_context():
    db.create_all()

# ─────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────
try:
    growth_model  = joblib.load("models/growth_model.pkl")
    encoder       = joblib.load("models/growth_encoder.pkl")
    anemia_model  = joblib.load("models/anemia_color_model.pkl")
    anemia_scaler = joblib.load("models/anemia_scaler.pkl")
except FileNotFoundError as e:
    raise SystemExit(f"[ERROR] Model file not found: {e}. Make sure all model files exist in the /models directory before starting the app.")

# ─────────────────────────────────────────────
# UPLOAD CONFIG
# ─────────────────────────────────────────────
UPLOAD_FOLDER  = "static/uploads"
ALLOWED_EXTS   = {"jpg", "jpeg", "png"}
MAX_FILE_BYTES = 10 * 1024 * 1024   # 10 MB limit

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_BYTES

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)


# ─────────────────────────────────────────────
# WHO WEIGHT-FOR-AGE Z-SCORE LOOKUP (boys, simplified median & SD)
# Source: WHO Child Growth Standards (simplified for 24–60 months)
# ─────────────────────────────────────────────
WHO_WFA = {
    # age_months: (median_kg, SD_kg)
    24: (12.2, 1.4), 27: (12.6, 1.5), 30: (13.0, 1.5),
    33: (13.4, 1.6), 36: (13.9, 1.6), 39: (14.3, 1.7),
    42: (14.7, 1.7), 45: (15.1, 1.8), 48: (15.5, 1.8),
    51: (15.9, 1.9), 54: (16.3, 1.9), 57: (16.7, 2.0),
    60: (17.2, 2.0),
}

WHO_HFA = {
    # age_months: (median_cm, SD_cm)
    24: (87.8, 3.4), 27: (90.3, 3.5), 30: (92.7, 3.6),
    33: (95.0, 3.7), 36: (97.2, 3.8), 39: (99.3, 3.9),
    42: (101.3, 4.0), 45: (103.2, 4.0), 48: (105.0, 4.1),
    51: (106.8, 4.2), 54: (108.5, 4.3), 57: (110.2, 4.3),
    60: (111.8, 4.4),
}

def get_who_zscore(age_months, value, table):
    """Compute WHO z-score by interpolating linearly between nearest age buckets for maximum precision."""
    keys = sorted(table.keys())
    # clamp to table range
    age_months = max(keys[0], min(keys[-1], float(age_months)))
    
    # Check exact match
    if age_months in keys:
        median, sd = table[age_months]
        return (value - median) / sd
        
    # Find bounding buckets for linear interpolation
    for i in range(len(keys) - 1):
        if keys[i] < age_months < keys[i+1]:
            k1, k2 = keys[i], keys[i+1]
            m1, sd1 = table[k1]
            m2, sd2 = table[k2]
            
            factor = (age_months - k1) / (k2 - k1)
            interp_median = m1 + factor * (m2 - m1)
            interp_sd = sd1 + factor * (sd2 - sd1)
            
            return (value - interp_median) / interp_sd
            
    # Fallback to nearest (should only happen at clamped extremes)
    nearest = min(keys, key=lambda k: abs(k - age_months))
    median, sd = table[nearest]
    return (value - median) / sd


# ─────────────────────────────────────────────
# INPUT VALIDATION
# ─────────────────────────────────────────────
def validate_inputs(age, weight, height, muac):
    """Returns list of error strings, empty if all OK."""
    errors = []
    if not (24 <= age <= 60):
        errors.append("Age must be between 24 and 60 months (2–5 years). This system is designed for children aged 2 to 5 years only.")
    if not (3 <= weight <= 30):
        errors.append("Weight seems unusual. Please enter weight in kg (3–30 kg).")
    if not (50 <= height <= 130):
        errors.append("Height seems unusual. Please enter height in cm (50–130 cm).")
    if not (8 <= muac <= 20):
        errors.append("MUAC seems unusual. Please enter MUAC in cm (8–20 cm).")
    return errors

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTS


# ─────────────────────────────────────────────
# ILLUMINATION NORMALIZATION
# ─────────────────────────────────────────────
def normalize_illumination(img):
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_lab[:, :, 0] = clahe.apply(img_lab[:, :, 0])
    return cv2.cvtColor(img_lab, cv2.COLOR_LAB2BGR)


# ─────────────────────────────────────────────
# ANEMIA PREDICTION
# ─────────────────────────────────────────────
def predict_anemia(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return "Error", 0

    img  = normalize_illumination(img)
    img  = cv2.resize(img, (128, 128))
    h, w, _ = img.shape
    crop = img[int(h*0.5):int(h*0.9), int(w*0.2):int(w*0.8)]
    if crop.size == 0:
        crop = img

    img_rgb       = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    mean_r, mean_g, mean_b = [np.mean(img_rgb[:,:,i]) for i in range(3)]
    std_r,  std_g,  std_b  = [np.std(img_rgb[:,:,i])  for i in range(3)]
    rg_ratio      = mean_r / (mean_g + 1e-5)
    rb_ratio      = mean_r / (mean_b + 1e-5)
    redness_index = mean_r / (mean_r + mean_g + mean_b + 1e-5)

    img_hsv        = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mean_h, mean_s, mean_v = [np.mean(img_hsv[:,:,i]) for i in range(3)]
    std_s, std_v   = np.std(img_hsv[:,:,1]), np.std(img_hsv[:,:,2])

    img_lab        = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    mean_l, mean_a, mean_b_ch = [np.mean(img_lab[:,:,i]) for i in range(3)]
    std_l, std_a   = np.std(img_lab[:,:,0]), np.std(img_lab[:,:,1])

    features = np.array([[
        mean_r, mean_g, mean_b, std_r, std_g, std_b,
        rg_ratio, rb_ratio, redness_index,
        mean_h, mean_s, mean_v, std_s, std_v,
        mean_l, mean_a, mean_b_ch, std_l, std_a,
    ]])
    fs    = anemia_scaler.transform(features)
    proba = anemia_model.predict_proba(fs)[0]
    pred  = np.argmax(proba)
    conf  = round(float(np.max(proba)) * 100, 2)

    return ("Anemic" if pred == 0 else "Non-Anemic"), conf


# ─────────────────────────────────────────────
# WHO-BASED HEALTH SCORE  (replaces fixed thresholds)
# ─────────────────────────────────────────────
def compute_health_score(age, weight, height, muac, anemia_status, confidence, waz, haz):
    score  = 100
    flags  = []   # clinical warning flags
    refer  = False

    # ── 1. Weight-for-Age Z-score ──────────────────────────────────
    if waz <= -3:
        score -= 30
        flags.append({"level": "critical", "msg": "Severely underweight (WAZ <= -3 SD). Urgent medical referral needed."})
        refer = True
    elif waz <= -2:
        score -= 18
        flags.append({"level": "warning", "msg": "Underweight (WAZ <= -2 SD). Nutritional intervention required."})
    elif waz <= -1:
        score -= 8
        flags.append({"level": "info", "msg": "Slightly below average weight for age. Monitor closely."})

    # ── 2. Height-for-Age Z-score (stunting) ───────────────────────
    if haz <= -3:
        score -= 20
        flags.append({"level": "critical", "msg": "Severe stunting (HAZ <= -3 SD). Chronic malnutrition detected."})
        refer = True
    elif haz <= -2:
        score -= 12
        flags.append({"level": "warning", "msg": "Stunting detected (HAZ <= -2 SD). Long-term nutritional support needed."})

    # ── 3. MUAC (acute malnutrition — most reliable field measure) ──
    if muac < 11.5:
        score -= 30
        flags.append({"level": "critical", "msg": "MUAC < 11.5 cm — Severe Acute Malnutrition (SAM). Immediate medical care required."})
        refer = True
    elif muac < 12.5:
        score -= 18
        flags.append({"level": "warning", "msg": "MUAC < 12.5 cm — Moderate Acute Malnutrition (MAM). Therapeutic feeding advised."})
    elif muac < 13.5:
        score -= 8
        flags.append({"level": "info", "msg": "MUAC slightly low. Dietary improvement recommended."})

    # ── 4. Anemia ──────────────────────────────────────────────────
    if anemia_status == "Anemic":
        score -= 20
        flags.append({"level": "warning", "msg": "Anemia detected. Iron-rich diet and medical review recommended."})

    # ── 5. Auto-referral trigger ────────────────────────────────────
    if score < 50:
        refer = True
        flags.append({"level": "critical", "msg": "Overall score critically low. Please consult a pediatrician or health worker immediately."})

    score = max(0, min(100, score))
    return score, flags, refer


# ─────────────────────────────────────────────
# DIET PLAN
# ─────────────────────────────────────────────
def get_diet_plan(score, anemia_status, waz=0, haz=0):

    if score > 80 and anemia_status == "Non-Anemic" and waz >= -1 and haz >= -1:
        return {
            "label": "🥗 Maintenance Diet",
            "goal":  "Maintain normal growth & prevent deficiencies",
            "meals": [
                {"name": "Breakfast",        "time": "7 AM",  "icon": "🌅",
                 "foods": ["Idli / Dosa / Oats porridge", "Milk or Curd", "Boiled egg or Peanut chutney", "Fruit (Banana / Apple / Papaya) 🍌"]},
                {"name": "Mid-Morning Snack","time": "10 AM", "icon": "☀️",
                 "foods": ["Fruit or Boiled corn 🌽", "Buttermilk or Water"]},
                {"name": "Lunch",            "time": "1 PM",  "icon": "🌞",
                 "foods": ["Rice or Soft chapati", "Dal / Sambar", "Vegetable curry", "Curd or Buttermilk"]},
                {"name": "Evening Snack",    "time": "4 PM",  "icon": "🌤️",
                 "foods": ["Roasted chana / Peanuts", "Milk or Fruit smoothie 🥤"]},
                {"name": "Dinner",           "time": "8 PM",  "icon": "🌙",
                 "foods": ["Chapati or Rice", "Paneer / Chicken / Fish curry 🍗", "Green vegetables"]},
                {"name": "Bedtime",          "time": "10 PM", "icon": "🌛",
                 "foods": ["Warm milk 🥛"]},
            ]
        }
    elif score > 80 and anemia_status == "Non-Anemic" and (waz < -1 or haz < -1):
        return {
            "label": "🍽️ Nutritional Improvement Diet",
            "goal": "Improve weight & prevent malnutrition",
            "meals": [
                {"name": "Breakfast", "time": "7 AM", "icon": "🌅",
                 "foods": ["Vegetable omelette + Chapati", "Milk 🥛", "Banana or Dates 🍌"]},
                {"name": "Mid-Morning Snack", "time": "10 AM", "icon": "☀️",
                 "foods": ["Peanut butter sandwich", "Boiled chickpeas"]},
                {"name": "Lunch", "time": "1 PM", "icon": "🌞",
                 "foods": ["Rice + Dal", "Chicken / Fish / Paneer 🍗", "Vegetable curry", "Curd"]},
                {"name": "Evening Snack", "time": "4 PM", "icon": "🌤️",
                 "foods": ["Fruit smoothie 🥤", "Nuts powder mixed in milk"]},
                {"name": "Dinner", "time": "8 PM", "icon": "🌙",
                 "foods": ["Chapati + Egg curry / Paneer bhurji 🥚", "Leafy vegetables"]},
                {"name": "Bedtime", "time": "10 PM", "icon": "🌛",
                 "foods": ["Warm milk 🥛"]},
            ]
        }
    elif score > 80 and anemia_status == "Anemic":
        return {
            "label": "🩸 Iron-Focused Maintenance Diet",
            "goal":  "Restore hemoglobin without excess calories",
            "meals": [
                {"name": "Breakfast",        "time": "7 AM",  "icon": "🌅",
                 "foods": ["Ragi porridge / Iron-fortified cereal", "Boiled egg or Peanut butter", "Orange / Guava / Tomato juice 🍊"]},
                {"name": "Mid-Morning Snack","time": "10 AM", "icon": "☀️",
                 "foods": ["Dates or Raisins 🍇", "Banana or Papaya 🍌"]},
                {"name": "Lunch",            "time": "1 PM",  "icon": "🌞",
                 "foods": ["Rice or Chapati", "Spinach dal / Rajma / Chickpeas", "Chicken / Fish OR Paneer 🍗", "Beetroot or Leafy vegetable", "Lemon squeezed on food 🍋"]},
                {"name": "Evening Snack",    "time": "4 PM",  "icon": "🌤️",
                 "foods": ["Sprouts salad / Boiled corn 🌽", "Roasted peanuts or Chana"]},
                {"name": "Dinner",           "time": "8 PM",  "icon": "🌙",
                 "foods": ["Chapati or Rice", "Egg curry / Paneer / Fish 🥚", "Leafy vegetable curry"]},
                {"name": "Bedtime",          "time": "10 PM", "icon": "🌛",
                 "foods": ["Milk 🥛 (separate from iron-rich meals)"]},
            ]
        }
    elif score > 60 and anemia_status == "Non-Anemic":
        return {
            "label": "🍽️ Nutritional Improvement Diet",
            "goal":  "Improve weight & prevent malnutrition",
            "meals": [
                {"name": "Breakfast",        "time": "7 AM",  "icon": "🌅",
                 "foods": ["Vegetable omelette + Chapati", "Milk 🥛", "Banana or Dates 🍌"]},
                {"name": "Mid-Morning Snack","time": "10 AM", "icon": "☀️",
                 "foods": ["Peanut butter sandwich", "Boiled chickpeas"]},
                {"name": "Lunch",            "time": "1 PM",  "icon": "🌞",
                 "foods": ["Rice + Dal", "Chicken / Fish / Paneer 🍗", "Vegetable curry", "Curd"]},
                {"name": "Evening Snack",    "time": "4 PM",  "icon": "🌤️",
                 "foods": ["Fruit smoothie 🥤", "Nuts powder mixed in milk"]},
                {"name": "Dinner",           "time": "8 PM",  "icon": "🌙",
                 "foods": ["Chapati + Egg curry / Paneer bhurji 🥚", "Leafy vegetables"]},
                {"name": "Bedtime",          "time": "10 PM", "icon": "🌛",
                 "foods": ["Warm milk 🥛"]},
            ]
        }
    elif score > 60 and anemia_status == "Anemic":
        return {
            "label": "⭐ Iron-Enriched Nutritional Improvement Diet",
            "goal":  "Improve nutrition AND correct iron deficiency",
            "meals": [
                {"name": "Breakfast",        "time": "7 AM",  "icon": "🌅",
                 "foods": ["Ragi porridge OR Vegetable omelette + Chapati", "Milk 🥛", "Orange / Guava juice 🍊"]},
                {"name": "Mid-Morning Snack","time": "10 AM", "icon": "☀️",
                 "foods": ["Banana + Dates / Raisins 🍌", "Roasted chana"]},
                {"name": "Lunch",            "time": "1 PM",  "icon": "🌞",
                 "foods": ["Rice or Chapati", "Spinach dal / Rajma / Chickpeas", "Chicken / Fish OR Paneer 🍗", "Vegetable curry", "Lemon 🍋", "Curd"]},
                {"name": "Evening Snack",    "time": "4 PM",  "icon": "🌤️",
                 "foods": ["Sprouts salad / Boiled corn 🌽", "Fruit smoothie 🥤", "Nuts powder"]},
                {"name": "Dinner",           "time": "8 PM",  "icon": "🌙",
                 "foods": ["Chapati + Egg curry / Paneer / Fish 🥚", "Leafy vegetables"]},
                {"name": "Bedtime",          "time": "10 PM", "icon": "🌛",
                 "foods": ["Warm milk 🥛"]},
            ]
        }
    elif score <= 60 and anemia_status == "Non-Anemic":
        return {
            "label": "🍲 High-Calorie Therapeutic Diet",
            "goal":  "Rapid weight recovery",
            "meals": [
                {"name": "Breakfast",        "time": "7 AM",  "icon": "🌅",
                 "foods": ["Egg + Whole-grain roti 🥚", "Milk 🥛", "Banana or Jaggery 🍌"]},
                {"name": "Mid-Morning Snack","time": "10 AM", "icon": "☀️",
                 "foods": ["Banana + Powdered nuts", "Dates 🍇"]},
                {"name": "Lunch",            "time": "1 PM",  "icon": "🌞",
                 "foods": ["Rice or Chapati", "Dal + Chicken / Fish / Paneer 🍗", "Vegetable curry", "Curd"]},
                {"name": "Evening Snack",    "time": "4 PM",  "icon": "🌤️",
                 "foods": ["Boiled potatoes / Corn / Peanut chikki 🥜", "Fruit 🍎"]},
                {"name": "Dinner",           "time": "8 PM",  "icon": "🌙",
                 "foods": ["Chapati + Egg curry / Chicken / Paneer 🥚", "Vegetables"]},
                {"name": "Bedtime",          "time": "10 PM", "icon": "🌛",
                 "foods": ["Warm milk 🥛"]},
            ]
        }
    else:
        return {
            "label": "⭐ High-Calorie + Iron Therapeutic Diet",
            "goal":  "Nutritional rehabilitation + hemoglobin recovery",
            "meals": [
                {"name": "Breakfast",        "time": "7 AM",  "icon": "🌅",
                 "foods": ["Egg + Whole-grain roti 🥚", "Milk 🥛", "Banana or Jaggery 🍌", "Orange / Guava juice 🍊"]},
                {"name": "Mid-Morning Snack","time": "10 AM", "icon": "☀️",
                 "foods": ["Banana + Powdered nuts", "Dates or Raisins 🍇"]},
                {"name": "Lunch",            "time": "1 PM",  "icon": "🌞",
                 "foods": ["Rice or Chapati", "Spinach dal / Rajma / Chickpeas", "Chicken / Fish OR Paneer 🍗", "Vegetable curry", "Lemon 🍋", "Curd"]},
                {"name": "Evening Snack",    "time": "4 PM",  "icon": "🌤️",
                 "foods": ["Boiled potatoes / Corn / Peanut chikki 🥜", "Fruit 🍎"]},
                {"name": "Dinner",           "time": "8 PM",  "icon": "🌙",
                 "foods": ["Chapati + Egg curry / Chicken / Paneer 🥚", "Leafy vegetable curry"]},
                {"name": "Bedtime",          "time": "10 PM", "icon": "🌛",
                 "foods": ["Warm milk 🥛"]},
            ]
        }


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.route('/')
def home():
    return render_template("index.html")


@app.route('/result', methods=['POST'])
def result():

    # ── Parse inputs ────────────────────────────────────────────
    try:
        age    = float(request.form['age'])
        weight = float(request.form['weight'])
        height = float(request.form['height'])
        muac   = float(request.form['muac'])
    except (ValueError, KeyError):
        return render_template("index.html", error="Invalid input. Please enter numbers only.")

    patient_id_input = request.form.get('patient_id', '').strip().upper()
    patient_name = request.form.get('patient_name', '').strip()

    # ── Validate ranges ─────────────────────────────────────────
    errors = validate_inputs(age, weight, height, muac)
    if errors:
        return render_template("index.html", errors=errors)

    # ── BMI ──────────────────────────────────────────────────────
    height_m = height / 100
    bmi      = round(weight / (height_m ** 2), 2)

    # ── Database Saving & Engineered Features ────────────────────
    waz = round(get_who_zscore(age, weight, WHO_WFA), 2)
    haz = round(get_who_zscore(age, height, WHO_HFA), 2)

    # Resolve or create Patient FIRST
    if patient_id_input:
        patient = db.session.get(Patient, patient_id_input)
        if not patient:
            # Create new patient with this ID if it doesn't exist
            patient = Patient(id=patient_id_input, name=patient_name or "Unknown")
            db.session.add(patient)
    else:
        # Generate new
        new_id = generate_patient_id()
        patient = Patient(id=new_id, name=patient_name or "Unknown")
        db.session.add(patient)
        
    db.session.commit()

    # ── Growth model ─────────────────────────────────────────────
    input_data    = pd.DataFrame([[age, weight, height, muac, waz, haz]],
                                  columns=['age_months','weight_kg','height_cm','muac_cm','waz','haz'])
    prediction    = growth_model.predict(input_data)
    growth_status = encoder.inverse_transform(prediction)[0]

    # ── Anemia prediction ────────────────────────────────────────
    file = request.files.get('image')
    if file and file.filename != "" and allowed_file(file.filename):
        filename = f"{patient.id}_{secure_filename(file.filename)}"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)
        anemia_status, confidence = predict_anemia(filepath)
        img_filename = filename
    else:
        anemia_status = "Non-Anemic"
        confidence    = 0
        img_filename  = None

    # ── WHO-based health score ───────────────────────────────────
    health_score, flags, refer = compute_health_score(
        age, weight, height, muac, anemia_status, confidence, waz, haz
    )

    # ── Strict Clinical Override (WHO Guidelines Prioritized) ────
    if waz <= -3 or muac < 11.5:
        growth_status = "Severe Malnutrition"
    elif haz <= -3:
        growth_status = "Severe Stunting"
    elif waz <= -2 or muac < 12.5:
        growth_status = "Underweight"
    elif haz <= -2:
        growth_status = "Stunted"
    elif waz <= -1 or haz <= -1:
        growth_status = "Suboptimal Growth"

    # ── Status color ─────────────────────────────────────────────
    if "severe" in growth_status.lower() or "critical" in growth_status.lower():
        status_color = "var(--accent-coral)"
    elif "moderate" in growth_status.lower() or "underweight" in growth_status.lower() or "stunted" in growth_status.lower() or "suboptimal" in growth_status.lower():
        status_color = "var(--accent-gold)"
    else:
        status_color = "var(--primary)"

    # ── Diet plan ────────────────────────────────────────────────
    diet_anemia = anemia_status
    diet        = get_diet_plan(health_score, diet_anemia, waz, haz)

    # ── Database Saving ──────────────────────────────────────────
    # Create Screening Record
    screening = Screening(
        patient_id=patient.id,
        age_months=age,
        weight_kg=weight,
        height_cm=height,
        muac_cm=muac,
        health_score=health_score,
        waz=waz,
        haz=haz
    )
    db.session.add(screening)
    db.session.commit()

    return render_template(
        "result.html",
        growth       = growth_status,
        bmi          = bmi,
        score        = health_score,
        color        = status_color,
        diet         = diet,
        anemia       = anemia_status,
        confidence   = confidence,
        flags        = flags,           # list of {level, msg}
        refer        = refer,           # bool — show referral card
        waz          = waz,             # weight-for-age z-score
        haz          = haz,             # height-for-age z-score
        img_filename = img_filename,    # for photo preview
        patient_id   = patient.id,      # New addition
        patient_name = patient.name     # New addition
    )

@app.route('/patient/<patient_id>')
def patient_dashboard(patient_id):
    patient_id = patient_id.upper()
    patient = db.session.get(Patient, patient_id)
    if not patient:
        return render_template("index.html", error=f"Patient ID '{patient_id}' not found.")
    
    # Get all screenings ordered by age (or timestamp)
    screenings = Screening.query.filter_by(patient_id=patient_id).order_by(Screening.age_months.asc()).all()
    
    # Prepare data for Chart.js
    ages = [s.age_months for s in screenings]
    waz_data = [s.waz for s in screenings]
    haz_data = [s.haz for s in screenings]
    scores = [s.health_score for s in screenings]
    
    return render_template(
        "patient.html",
        patient=patient,
        screenings=screenings,
        ages=ages,
        waz_data=waz_data,
        haz_data=haz_data,
        scores=scores
    )

@app.route('/lookup', methods=['POST'])
def lookup_patient():
    lookup_id = request.form.get('lookup_id', '').strip().upper()
    if not lookup_id:
        return redirect(url_for('home'))
    return redirect(url_for('patient_dashboard', patient_id=lookup_id))


@app.errorhandler(413)
def too_large(e):
    return render_template("index.html", error="Image file too large. Maximum size is 10 MB."), 413


if __name__ == '__main__':
    app.run(debug=False)