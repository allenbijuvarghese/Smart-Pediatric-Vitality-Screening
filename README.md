# Smart Pediatric Vitality Monitoring & Anemia Screening System

A **Flask** web application combining **anthropometric WHO growth assessment** with **conjunctival image color-space analysis** to screen for pediatric malnutrition and anemia risk, track patient screening history, and provide dietary guidance.

> **Disclaimer:** Tested locally on benchmark and simulated data only. This project is for academic/research demonstration and is **not clinically validated** for medical diagnosis.

---

## Key Features

- **Anthropometric Growth & Malnutrition Assessment (`train_growth_model.py`)**
  - Computes interpolated **WHO Weight-for-Age (WAZ)** and **Height-for-Age (HAZ)** z-scores alongside age, weight, height, and MUAC.
  - Tuned `RandomForestClassifier` (`GridSearchCV`, 3-class nutrition status) trained on 5,000 WHO-standards-based simulated records (`data/growth_data.csv`), paired with WHO clinical override thresholds in `app.py`.
- **Conjunctival Anemia Screening (`train_image_model.py`)**
  - Applies **CLAHE** illumination normalization on the LAB L-channel and crops the lower-eyelid conjunctiva region.
  - Extracts **19 color-space features** across RGB (ratios & redness index), HSV (pallor saturation/value), and LAB (`L`, `a`, `b` channels).
  - Trained a `RandomForestClassifier` on **710 public CP-AnemiC images** (`data/CP-AnemiC dataset`), achieving **80.28% accuracy** and **87% anemic recall** on a stratified 20% hold-out.
- **Vitality Scoring, Longitudinal Tracking & Dietary Guidance (`app.py`)**
  - Generates a composite pediatric vitality score, screening flags, and tailored dietary plans.
  - Stores patient and screening records in **SQLite** (`Flask-SQLAlchemy`) and visualizes WAZ, HAZ, and health-score trends with **Chart.js**.

---

## Project Structure

```text
├── app.py                   # Flask web server, clinical overrides, SQLite models & routes
├── train_growth_model.py    # WHO z-score feature engineering + GridSearchCV Random Forest
├── train_image_model.py     # CLAHE normalization, 19-feature extractor & anemia classifier
├── requirements.txt         # Python dependencies
├── data/
│   ├── growth_data.csv      # WHO-standards-based simulated anthropometric records
│   └── CP-AnemiC dataset/   # Conjunctival eye images (Anemic / Non-Anemic)
├── models/                  # Serialized scikit-learn models & scalers (.pkl)
├── templates/               # Jinja2 HTML views (index.html, result.html, patient.html)
└── static/                  # CSS / JS assets
```

---

## Getting Started

### 1. Create a virtual environment & install dependencies

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Flask web app

```bash
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.

### 3. *(Optional)* Retrain the models from scratch

```bash
python train_growth_model.py
python train_image_model.py
```

---

## Tech Stack

- **Backend & Web:** Python, Flask, Flask-SQLAlchemy, SQLite, Jinja2, Chart.js
- **ML & Computer Vision:** Scikit-learn (Random Forest, GridSearchCV, StandardScaler), OpenCV (CLAHE, RGB/HSV/LAB), Pandas, NumPy, Joblib

---

## Author

**Allen Biju Varghese** — [GitHub](https://github.com/allenbijuvarghese) • [LinkedIn](https://www.linkedin.com/in/allen-biju-varghese-91a793365)

