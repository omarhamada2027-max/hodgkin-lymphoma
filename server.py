"""
BACKEND  –  Hodgkin Lymphoma Risk Predictor
===========================================

What this file does (in plain words):
  1. Loads the trained model (or trains one the first time from the CSV).
  2. Starts a small web server with 3 "API" addresses the website can call:
        GET  /api/options  -> the choices for the form dropdowns
        GET  /api/stats    -> numbers for the dashboard charts
        POST /api/predict  -> takes a patient, returns Low / Medium / High risk
  3. Also serves the website itself (the ../frontend folder),
     so you only run ONE command:   python server.py
     and open  http://127.0.0.1:5000  in your browser.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------
# File locations
# ---------------------------------------------------------------
BACKEND_DIR = Path(__file__).parent
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"
DATA_FILE = BACKEND_DIR / "cleaned_seer_healthcare_data.csv"
MODEL_FILE = BACKEND_DIR / "risk_level_model.pkl"      # same names the notebook saves
FEATURES_FILE = BACKEND_DIR / "feature_order.pkl"
METRICS_FILE = BACKEND_DIR / "model_metrics.json"

# ---------------------------------------------------------------
# Same encoding steps as the notebook (cells 158–195)
# ---------------------------------------------------------------
AGE_ORDER = [
    "01-04 years", "05-09 years", "10-14 years", "15-19 years", "20-24 years",
    "25-29 years", "30-34 years", "35-39 years", "40-44 years", "45-49 years",
    "50-54 years", "55-59 years", "60-64 years", "65-69 years", "70-74 years",
    "75-79 years", "80-84 years", "85-89 years", "90+ years",
]

HISTOLOGY_NAMES = {
    9650: "Classical Hodgkin lymphoma, NOS",
    9651: "Lymphocyte-rich classical HL",
    9652: "Mixed cellularity classical HL",
    9653: "Lymphocyte depleted classical HL, NOS",
    9654: "Lymphocyte depleted, diffuse fibrosis",
    9655: "Lymphocyte depleted, reticular",
    9659: "Nodular lymphocyte predominant HL",
    9661: "Hodgkin granuloma",
    9662: "Hodgkin sarcoma",
    9663: "Nodular sclerosis classical HL, NOS",
    9664: "Nodular sclerosis, cellular phase",
    9665: "Nodular sclerosis, grade 1",
    9667: "Nodular sclerosis, grade 2",
}


def add_risk_level(df):
    """Create the target column exactly like the notebook."""
    csd = df["cause_specific_death"]
    months = df["Survival months"]
    df["risk_level"] = "Medium"
    df.loc[csd == "Dead (attributable to this cancer dx)", "risk_level"] = "High"
    df.loc[(csd == "Alive or dead of other cause") & (months >= 60), "risk_level"] = "Low"
    return df


def encode(df):
    """Turn readable patient columns into the numbers the model was trained on."""
    out = pd.DataFrame(index=df.index)
    out["age_group"] = df["age_group"].map({a: i for i, a in enumerate(AGE_ORDER)})
    out["Year of diagnosis"] = df["Year of diagnosis"].astype(int)
    out["Sex"] = df["Sex"].map({"Female": 0, "Male": 1})
    out["chemo"] = df["chemo"].map({"No/Unknown": 0, "Yes": 1})

    stage = df["ajcc_combined"].str.extract(r"(IV|III|II|I)")[0]
    out["ajcc_stage_encoded"] = stage.map({"I": 1, "II": 2, "III": 3, "IV": 4})
    out["has_B_symptom"] = df["ajcc_combined"].str.endswith("B").astype(int)

    # One-hot columns (the model's feature list decides which ones it actually uses)
    site = df["primary_site_code"].astype(int).between(770, 779).map(
        {True: "Lymph_Nodes", False: "Other_Sites"})
    dummies = [
        pd.get_dummies(df["race"], prefix="race", dtype=int),
        pd.get_dummies(df["Radiation recode"], prefix="radiation", dtype=int),
        pd.get_dummies(site, prefix="site", dtype=int),
        pd.get_dummies(df["Histologic Type ICD-O-3"].astype(int), prefix="histology", dtype=int),
    ]
    return pd.concat([out] + dummies, axis=1)


# ---------------------------------------------------------------
# Load data + model
# ---------------------------------------------------------------
print("Loading data ...")
data = add_risk_level(pd.read_csv(DATA_FILE))


def train_model():
    """Used only if risk_level_model.pkl is not in the backend folder."""
    print("No saved model found -> training a Random Forest (takes ~30 seconds) ...")
    X = encode(data)
    # notebook used drop_first=True for race and radiation -> drop the same reference columns
    X = X.drop(columns=["race_American Indian/Alaska Native", "radiation_Beam radiation"])
    y = data["risk_level"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(
        n_estimators=300, max_depth=16, min_samples_leaf=5, max_features="sqrt",
        class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    metrics = {
        "model": "Random Forest (balanced)",
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_test, pred), 4),
        "macro_f1": round(f1_score(y_test, pred, average="macro"), 4),
        "high_recall": round(float(recall_score(y_test, pred, labels=["High"], average=None)[0]), 4),
        "test_size": int(len(y_test)),
    }
    joblib.dump(model, MODEL_FILE)
    joblib.dump(X.columns.tolist(), FEATURES_FILE)
    METRICS_FILE.write_text(json.dumps(metrics, indent=2))
    print("Model trained and saved:", metrics)


if not (MODEL_FILE.exists() and FEATURES_FILE.exists()):
    train_model()

model = joblib.load(MODEL_FILE)
feature_order = joblib.load(FEATURES_FILE)
metrics = json.loads(METRICS_FILE.read_text()) if METRICS_FILE.exists() else None
print("Model ready. Classes:", list(model.classes_))

# ---------------------------------------------------------------
# Web server
# ---------------------------------------------------------------
app = Flask(__name__, static_folder=None)


@app.after_request
def allow_other_origins(response):
    # lets the frontend work even if you open it with VS Code "Live Server"
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


@app.route("/")
def home():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:filename>")
def frontend_files(filename):
    return send_from_directory(FRONTEND_DIR, filename)


@app.route("/api/options")
def options():
    hist_codes = sorted(data["Histologic Type ICD-O-3"].unique().tolist())
    return jsonify({
        "age_group": AGE_ORDER,
        "sex": ["Female", "Male"],
        "race": sorted(data["race"].unique().tolist()),
        "radiation": data["Radiation recode"].value_counts().index.tolist(),
        "chemo": ["Yes", "No/Unknown"],
        "stage": ["I", "II", "III", "IV"],
        "site": ["Lymph nodes", "Other site"],
        "histology": [{"code": int(c), "name": HISTOLOGY_NAMES.get(int(c), str(c))} for c in hist_codes],
        "year_min": int(data["Year of diagnosis"].min()),
        "year_max": int(data["Year of diagnosis"].max()),
    })


@app.route("/api/stats")
def stats():
    def counts(col, order=None):
        s = data[col].value_counts()
        if order:
            s = s.reindex(order).dropna()
        return {"labels": [str(i) for i in s.index], "values": [int(v) for v in s.values]}

    stage = data["ajcc_combined"].str.extract(r"(IV|III|II|I)")[0]
    stage_counts = stage.value_counts().reindex(["I", "II", "III", "IV"])
    risk_by_age = (pd.crosstab(data["age_group"], data["risk_level"], normalize="index")
                   .reindex(AGE_ORDER) * 100).round(1)
    return jsonify({
        "total": int(len(data)),
        "alive": int((data["vital_status"] == "Alive").sum()),
        "dead": int((data["vital_status"] == "Dead").sum()),
        "avg_survival": round(float(data["Survival months"].mean()), 1),
        "risk": counts("risk_level", ["Low", "Medium", "High"]),
        "stage": {"labels": ["Stage " + s for s in stage_counts.index], "values": stage_counts.astype(int).tolist()},
        "age": counts("age_group", AGE_ORDER),
        "year": {"labels": [str(y) for y in sorted(data["Year of diagnosis"].unique())],
                 "values": data["Year of diagnosis"].value_counts().sort_index().astype(int).tolist()},
        "high_risk_by_age": {"labels": AGE_ORDER, "values": risk_by_age["High"].tolist()},
        "model_metrics": metrics,
    })


@app.route("/api/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return "", 204
    p = request.get_json(force=True)
    try:
        stage = p["stage"] + ("B" if p.get("b_symptoms") else "A")
        patient = pd.DataFrame([{
            "age_group": p["age_group"],
            "Year of diagnosis": int(p["year"]),
            "Sex": p["sex"],
            "race": p["race"],
            "primary_site_code": 775 if p["site"] == "Lymph nodes" else 0,
            "Histologic Type ICD-O-3": int(p["histology"]),
            "Radiation recode": p["radiation"],
            "chemo": p["chemo"],
            "ajcc_combined": stage,
        }])
        X = encode(patient).reindex(columns=feature_order, fill_value=0)
        if X.isna().any().any():
            return jsonify({"error": "Some fields have invalid values."}), 400
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Missing or wrong field: {e}"}), 400

    probs = model.predict_proba(X)[0]
    classes = [str(c) for c in model.classes_]
    # XGBoost from the notebook returns 0/1/2 -> convert to names
    classes = [{"0": "Low", "1": "Medium", "2": "High"}.get(c, c) for c in classes]
    prob_map = {c: round(float(pr) * 100, 1) for c, pr in zip(classes, probs)}
    risk = max(prob_map, key=prob_map.get)
    return jsonify({"risk": risk, "probabilities": prob_map})


# ---------------------------------------------------------------
# Data Story: every question is answered from the CSV
# ---------------------------------------------------------------
@app.route("/api/story")
def story():
    df = data.copy()
    df["stage"] = df["ajcc_combined"].str.extract(r"(IV|III|II|I)")[0]
    df["B symptoms"] = df["ajcc_combined"].str.extract(r"(A|B)$")[0].map({"A": "Without (A)", "B": "With (B)"})
    df["radio"] = df["Radiation recode"].map(
        lambda v: "Beam radiation" if v == "Beam radiation" else ("None/Unknown" if v == "None/Unknown" else "Other"))
    df["hist"] = df["Histologic Type ICD-O-3"].map(lambda c: HISTOLOGY_NAMES.get(int(c), str(c)))
    df["age"] = df["age_group"].str.replace(" years", "")
    ages = [a.replace(" years", "") for a in AGE_ORDER if a in set(df["age_group"])]
    questions = []

    def add(chapter, question, labels, values, unit, kind, answer, note):
        questions.append({"chapter": chapter, "question": question, "labels": [str(x) for x in labels],
                          "values": [round(float(v), 1) for v in values], "unit": unit,
                          "type": kind, "answer": answer, "note": note})

    def count(chapter, question, col, order, kind, note):
        s = df[col].value_counts()
        s = s.reindex([o for o in order if o in s.index]) if order else s.head(6)
        p = s / s.sum() * 100
        add(chapter, question, p.index, p.values, "% of patients", kind,
            f"{p.idxmax()} is the largest group: {p.max():.1f}% ({int(s.max()):,} patients).", note)

    def risk(chapter, question, col, order, note, frame=None):
        f = df if frame is None else frame
        g = (f["risk_level"] == "High").groupby(f[col])
        n = g.size()
        keys = [k for k in (order or n.sort_values(ascending=False).index) if k in n.index and n[k] >= 100]
        p = g.mean().reindex(keys) * 100
        add(chapter, question, p.index, p.values, "% High risk", "bar",
            f"Highest: {p.idxmax()} ({p.max():.1f}%). Lowest: {p.idxmin()} ({p.min():.1f}%).", note)

    c1, c2, c3, c4 = "Who are the patients?", "How were they treated?", "What happened to them?", "What is linked to high risk?"
    count(c1, "At what age is Hodgkin lymphoma diagnosed?", "age", ages, "bar", "Counts describe this registry sample.")
    count(c1, "Is it more common in males or females?", "Sex", ["Male", "Female"], "doughnut", "These are shares of records, not population incidence rates.")
    count(c1, "What is the racial mix of the patients?", "race", None, "bar", "The mix reflects who is in the registry.")
    count(c1, "Which histologic types are most common?", "hist", None, "bar", "Only the six most common types are shown.")
    count(c1, "At which stage are patients recorded?", "stage", ["I", "II", "III", "IV"], "bar", "Records without a recognised stage are excluded.")
    count(c2, "How many received chemotherapy?", "chemo", ["Yes", "No/Unknown"], "doughnut", "No/Unknown does not mean confirmed no treatment.")
    count(c2, "How many received radiation?", "radio", ["Beam radiation", "None/Unknown", "Other"], "doughnut", "Other includes refused, recommended and other methods.")

    c = df["risk_level"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
    p = c / c.sum() * 100
    add(c3, "How are the risk levels distributed?", p.index, p.values, "% of patients", "doughnut",
        f"Low {p['Low']:.1f}%, Medium {p['Medium']:.1f}%, High {p['High']:.1f}%.", "The classes are imbalanced, so accuracy alone can mislead.")
    dead = df[df["vital_status"] == "Dead"]
    a = (dead["cause_specific_death"] == "Dead (attributable to this cancer dx)").sum()
    b = (dead["other_cause_death"] == "Dead (attributable to causes other than this cancer dx)").sum()
    p = [v / len(dead) * 100 for v in (a, b, len(dead) - a - b)]
    add(c3, "Did everyone who died, die of lymphoma?", ["Hodgkin lymphoma", "Other causes", "Unknown"], p, "% of deaths", "doughnut",
        f"No. {p[0]:.1f}% of deaths were attributed to Hodgkin lymphoma and {p[1]:.1f}% to other causes.", "This is why High risk is based on cause of death.")

    risk(c4, "Does age matter?", "age", ages, "Groups with fewer than 100 patients are hidden.")
    risk(c4, "Does cancer stage matter?", "stage", ["I", "II", "III", "IV"], "An association, not proof of cause.")
    risk(c4, "Do B symptoms matter?", "B symptoms", ["Without (A)", "With (B)"], "Only records whose stage ends in A or B are included.")
    risk(c4, "Is there a difference between males and females?", "Sex", ["Female", "Male"], "Not adjusted for age or stage.")
    risk(c4, "Does the histologic type matter?", "hist", None, "Types with fewer than 100 patients are hidden.")
    risk(c4, "How does chemotherapy relate to risk?", "chemo", ["Yes", "No/Unknown"], "Do not read this as treatment effect: doctors choose treatment based on the patient's condition.")
    risk(c4, "Has the picture changed over the years?", "Year of diagnosis", sorted(df["Year of diagnosis"].unique()),
         "Recent patients have had less follow-up time, so compare years with care.")

    names = {"age_group": "Age group", "chemo": "Chemotherapy", "ajcc_stage_encoded": "AJCC stage", "has_B_symptom": "B symptoms"}
    imp = {}
    for name, value in zip(feature_order, model.feature_importances_):
        for prefix, label in [("race_", "Race"), ("radiation_", "Radiation"), ("site_", "Primary site"), ("histology_", "Histology")]:
            if name.startswith(prefix):
                name = label
        name = names.get(name, name)
        imp[name] = imp.get(name, 0) + float(value) * 100
    top = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:6]
    c5 = "Can we trust the model?"
    add(c5, "What does the model rely on most?", [k for k, _ in top], [v for _, v in top], "Importance %", "bar",
        f"{top[0][0]} has the highest importance ({top[0][1]:.1f}%).", "Importance does not prove cause and effect.")
    add(c5, "Why not pick the most accurate model?", ["Logistic Regression", "Random Forest", "HistGradientBoosting", "XGBoost"],
        [60.6, 66.4, 67.0, 39.1], "High-risk recall %", "bar",
        "XGBoost is the most accurate (81.2%) but finds only 39.1% of high-risk patients. Random Forest finds 66.4%.",
        "HistGradientBoosting is very close (67.0% recall, 76.2% accuracy). Figures come from the notebook.")

    return jsonify({"total": len(df), "questions": questions})

# ---------------------------------------------------------------
# Chatbot: understands free text (English / Arabic)
# ---------------------------------------------------------------
import re
from difflib import SequenceMatcher


def pct(mask):
    return f"{mask.mean() * 100:.1f}%"


def stage_answer():
    stage = data["ajcc_combined"].str.extract(r"(IV|III|II|I)")[0]
    high = (data["risk_level"] == "High").groupby(stage).mean() * 100
    return "High risk by stage: " + ", ".join(f"{k}: {v:.1f}%" for k, v in high.items()) + "."


# (keywords, answer). To add a question, add one more pair.
STAGE_WORDS = "stage stages مرحلة المرحلة مراحل"
INTENTS = [
    ("patients total count records number عدد مرضى المرضى",
     lambda: f"The dataset has {len(data):,} patients."),
    ("male female sex gender men women ذكور اناث رجال ستات النوع الجنس",
     lambda: f"Male: {pct(data['Sex'] == 'Male')}, Female: {pct(data['Sex'] == 'Female')}."),
    ("age ages young old سن السن عمر العمر اعمار",
     lambda: f"The most common age group is {data['age_group'].mode()[0]}."),
    ("alive dead died death mortality وفاة الوفاة ماتوا عايشين احياء",
     lambda: f"Alive: {pct(data['vital_status'] == 'Alive')}, Dead: {pct(data['vital_status'] == 'Dead')}."),
    ("survival months average long live مدة البقاء متوسط شهور",
     lambda: f"Average recorded survival/follow-up is {data['Survival months'].mean():.1f} months."),
    ("chemo chemotherapy كيماوي الكيماوي",
     lambda: f"{pct(data['chemo'] == 'Yes')} received chemotherapy. The rest are No/Unknown."),
    ("radiation radiotherapy beam اشعاع الاشعاع اشعاعي",
     lambda: f"{pct(data['Radiation recode'] == 'Beam radiation')} received beam radiation."),
    ("high risk percentage خطورة الخطورة عالية خطر",
     lambda: f"{pct(data['risk_level'] == 'High')} of patients are High risk."),
    (STAGE_WORDS, stage_answer),
    ("race white black asian عرق العرق",
     lambda: "Patients by race: " + ", ".join(f"{k}: {v:,}" for k, v in data["race"].value_counts().items()) + "."),
    ("hodgkin lymphoma disease cancer ليمفوما هودجكن مرض",
     lambda: "Hodgkin lymphoma is a cancer of the lymphatic system, part of the immune system."),
    ("symptoms fever sweats weight اعراض الاعراض حرارة",
     lambda: "B symptoms are fever, night sweats and unexplained weight loss."),
    ("model accuracy accurate recall forest دقة الدقة الموديل",
     lambda: "Notebook results for Random Forest: 76.7% accuracy, 66.4% high-risk recall."),
]

STOP = {"what", "is", "the", "of", "a", "are", "how", "many", "much", "in", "ايه", "هو", "هي", "في", "كام"}


def clean(text):
    return re.findall(r"\w+", re.sub("[أإآ]", "ا", text.lower()))


def score(words, keywords):
    total = 0.0
    for w in words:
        best = max(SequenceMatcher(None, w, k).ratio() for k in clean(keywords))
        if best >= 0.8:                      # tolerates typos
            total += best * (0.3 if w in STOP else 1)
    return total


def answer_question(text):
    words = clean(text)
    if score(words, STAGE_WORDS) >= 0.8:     # "risk by stage" is a stage question
        return stage_answer()
    best, i = max((score(words, k), i) for i, (k, _) in enumerate(INTENTS))
    if best < 0.8:
        return "Sorry, I didn't understand. Try asking about age, sex, stage, chemotherapy, survival or risk."
    return INTENTS[i][1]()


@app.route("/api/chat", methods=["POST", "OPTIONS"])
def chat():
    if request.method == "OPTIONS":
        return "", 204
    message = str((request.get_json(silent=True) or {}).get("message", ""))[:300]
    return jsonify({"answer": answer_question(message)})

if __name__ == "__main__":
    print("\n  Open this in your browser ->  http://127.0.0.1:5000\n")
    app.run(debug=False, port=5000)
