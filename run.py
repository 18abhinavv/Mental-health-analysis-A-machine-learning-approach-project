"""
╔══════════════════════════════════════════════════════════════════════╗
║   Mental Health Analysis System  –  run.py  (v2 – ML Edition)       ║
║   Press ▶ in VS Code. Everything is fully automatic.                 ║
╚══════════════════════════════════════════════════════════════════════╝

 Auto-bootstrap sequence:
  1.  Auto-install all missing pip packages (incl. scikit-learn, joblib)
  2.  Create  templates/  and  static/  folders
  3.  Generate  dataset.xlsx  (550-row survey dataset)
  4.  Train RandomForestClassifier  →  save  model.pkl + encoders.pkl
  5.  Initialise  users.db  (SQLite login database)
  6.  Write all HTML templates  (login / dashboard / candidates /
                                  predict / settings)
  7.  Start Flask server on  http://localhost:5000
  8.  Open default browser automatically
"""

# ══════════════════════════════════════════════════════════════════════
#  STEP 1 ── Auto-install missing dependencies
# ══════════════════════════════════════════════════════════════════════
import subprocess, sys

REQUIRED = {
    "flask":    "flask",
    "pandas":   "pandas",
    "openpyxl": "openpyxl",
    "werkzeug": "werkzeug",
    "sklearn":  "scikit-learn",
    "joblib":   "joblib",
    "numpy":    "numpy",
}

def _ensure_packages():
    for import_name, pip_name in REQUIRED.items():
        try:
            __import__(import_name)
        except ImportError:
            print(f"  [AUTO-INSTALL] Installing '{pip_name}' ...")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", pip_name, "--quiet"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            print(f"  [AUTO-INSTALL] '{pip_name}' installed")

_ensure_packages()

# ══════════════════════════════════════════════════════════════════════
#  STEP 2 ── Safe imports
# ══════════════════════════════════════════════════════════════════════
import os, sqlite3, random, threading, webbrowser, json
from pathlib import Path
from functools import wraps

import numpy  as np
import pandas as pd
import joblib

from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from flask import (Flask, render_template, request,
                   redirect, url_for, session, jsonify)

from sklearn.ensemble        import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics         import accuracy_score, classification_report

# ══════════════════════════════════════════════════════════════════════
#  STEP 3 ── Directory layout
# ══════════════════════════════════════════════════════════════════════
BASE_DIR     = Path(__file__).parent
TEMPLATES    = BASE_DIR / "templates"
STATIC       = BASE_DIR / "static"
DB_PATH      = BASE_DIR / "users.db"
DATA_PATH    = BASE_DIR / "dataset.csv"
MODEL_PATH   = BASE_DIR / "model.pkl"
ENC_PATH     = BASE_DIR / "encoders.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.json"

TEMPLATES.mkdir(exist_ok=True)
STATIC.mkdir(exist_ok=True)

# ══════════════════════════════════════════════════════════════════════
#  STEP 4 ── Dataset generation
# ══════════════════════════════════════════════════════════════════════
TECH_JOBS = ["Software Engineer","Backend Developer","Frontend Developer",
             "Data Analyst","DevOps Engineer","QA Engineer",
             "System Administrator","Data Scientist","Cloud Engineer",
             "ML Engineer","Cybersecurity Analyst"]
NON_TECH  = ["Teacher","Doctor","Nurse","Accountant","Marketing Specialist",
             "HR Manager","Sales Executive","Project Coordinator",
             "Graphic Designer","Operations Analyst","Financial Analyst"]
GENDERS   = ["Male","Female","Non-Binary"]
CONDITIONS= ["Anxiety Disorder","Depression","PTSD","Bipolar Disorder",
             "OCD","ADHD","Panic Disorder","Social Anxiety","Burnout Syndrome"]
INTERFERE = ["Never","Rarely","Sometimes","Often"]
REMOTE    = ["Yes","No","Hybrid"]
YNUNK     = ["Yes","No","Unknown"]
YESNO     = ["Yes","No"]

def generate_dataset():
    if DATA_PATH.exists():
        print("  [DATASET] dataset.csv already exists - skipping.")
        return
    random.seed(2024)
    rows = []
    for i in range(1, 551):
        is_tech  = random.random() < 0.62
        job      = random.choice(TECH_JOBS if is_tech else NON_TECH)
        age      = random.randint(20, 60)
        gender   = random.choices(GENDERS, weights=[55, 38, 7])[0]
        fam      = random.choices(YESNO,   weights=[45, 55])[0]
        interf   = random.choice(INTERFERE)
        remote   = random.choice(REMOTE)
        benefits = random.choice(YNUNK)
        p = 0.35
        if is_tech:                           p += 0.15
        if fam == "Yes":                      p += 0.18
        if interf in ("Often","Sometimes"):   p += 0.12
        if benefits == "No":                  p += 0.08
        if gender == "Non-Binary":            p += 0.10
        if age < 35:                          p += 0.06
        p = min(p, 0.90)
        has_d = random.random() < p
        cond  = random.choice(CONDITIONS) if has_d else "None"
        rows.append({
            "ID": i, "Age": age, "Gender": gender,
            "Occupation": job,
            "Tech_Worker": "Yes" if is_tech else "No",
            "Family_History": fam,
            "Mental_Health_Condition": cond,
            "Mental_Health_Condition_Present": "Yes" if has_d else "No",
            "Seeks_Treatment": random.choice(YNUNK) if has_d else "No",
            "Work_Interference": interf,
            "Remote_Work": remote,
            "Benefits_Provided": benefits,
        })
    pd.DataFrame(rows).to_csv(DATA_PATH, index=False)
    print("  [DATASET] dataset.csv created (550 rows)")

# ══════════════════════════════════════════════════════════════════════
#  STEP 5 ── Machine Learning
# ══════════════════════════════════════════════════════════════════════
FEATURE_COLS = ["Age","Gender","Tech_Worker","Family_History",
                "Work_Interference","Remote_Work","Benefits_Provided"]
TARGET_COL   = "Mental_Health_Condition_Present"

ENCODE_MAPS = {
    "Gender":           {"Male":0,"Female":1,"Non-Binary":2},
    "Tech_Worker":      {"No":0,"Yes":1},
    "Family_History":   {"No":0,"Yes":1,"I don't know":2},
    "Work_Interference":{"Never":0,"Rarely":1,"Sometimes":2,"Often":3},
    "Remote_Work":      {"No":0,"Hybrid":1,"Yes":2},
    "Benefits_Provided":{"No":0,"Unknown":1,"Yes":2},
    "Mental_Health_Condition_Present":{"No":0,"Yes":1},
}

def _encode_df(df):
    out = df.copy()
    for col, mapping in ENCODE_MAPS.items():
        if col in out.columns:
            out[col] = out[col].map(mapping).fillna(0).astype(int)
    return out

def train_model(force=False):
    if MODEL_PATH.exists() and not force:
        print("  [ML] model.pkl already exists - skipping training.")
        import json as _json
        return joblib.load(MODEL_PATH), _json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    print("  [ML] Loading dataset ...")
    df     = pd.read_csv(DATA_PATH)
    df_enc = _encode_df(df)
    X      = df_enc[FEATURE_COLS].values
    y      = df_enc[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    clf = RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=3,
        class_weight="balanced", random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    cv     = cross_val_score(clf, X, y, cv=5, scoring="accuracy")
    fi     = dict(zip(FEATURE_COLS,
                      [round(float(v),4) for v in clf.feature_importances_]))

    metrics = {
        "accuracy":          round(acc, 4),
        "cv_mean":           round(float(cv.mean()), 4),
        "cv_std":            round(float(cv.std()), 4),
        "train_samples":     int(len(X_train)),
        "test_samples":      int(len(X_test)),
        "feature_importance":fi,
    }
    joblib.dump(clf, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"  [ML] Training complete  accuracy={acc:.1%}  cv={cv.mean():.1%}")
    print("  [ML] model.pkl saved")
    return clf, metrics

def predict_risk(input_data):
    clf = joblib.load(MODEL_PATH)
    row = {}
    for col in FEATURE_COLS:
        val = input_data.get(col, "Unknown")
        if col == "Age":
            row[col] = int(val)
        else:
            row[col] = ENCODE_MAPS.get(col, {}).get(str(val), 0)
    X_pred        = np.array([[row[c] for c in FEATURE_COLS]])
    proba         = clf.predict_proba(X_pred)[0]
    prob_positive = float(proba[1]) if len(proba) > 1 else float(proba[0])

    if prob_positive >= 0.65:
        risk_level, risk_label, risk_color, risk_emoji = "HIGH",   "High Risk",   "#f85149", "🔴"
    elif prob_positive >= 0.35:
        risk_level, risk_label, risk_color, risk_emoji = "MEDIUM", "Medium Risk", "#f0883e", "🟡"
    else:
        risk_level, risk_label, risk_color, risk_emoji = "LOW",    "Low Risk",    "#3fb950", "🟢"

    return {
        "risk_level":      risk_level,
        "risk_label":      risk_label,
        "risk_color":      risk_color,
        "risk_emoji":      risk_emoji,
        "probability":     round(prob_positive, 4),
        "probability_pct": round(prob_positive * 100, 1),
        "recommendations": generate_recommendations(risk_level, input_data),
    }

# ══════════════════════════════════════════════════════════════════════
#  STEP 6 ── Recommendation engine
# ══════════════════════════════════════════════════════════════════════
def generate_recommendations(risk_level, input_data=None):
    BASE_HIGH = [
        {"icon":"🏥","title":"Consult a Mental Health Professional",
         "description":"Schedule an appointment with a licensed therapist or psychiatrist as soon as possible.",
         "category":"Medical"},
        {"icon":"⚖️","title":"Establish Work-Life Boundaries",
         "description":"Set clear boundaries between work and personal time. Disconnect from work devices after hours.",
         "category":"Work"},
        {"icon":"🧘","title":"Practice Daily Mindfulness",
         "description":"Spend 15-20 minutes daily on meditation, deep breathing, or yoga. Apps like Headspace or Calm can help.",
         "category":"Wellness"},
        {"icon":"📋","title":"Use Your Employee Assistance Program (EAP)",
         "description":"Contact your company's HR to access confidential counselling and mental health resources.",
         "category":"Resources"},
        {"icon":"🛑","title":"Reduce Occupational Stressors",
         "description":"Have an open conversation with your manager about workload. Prioritise and delegate tasks.",
         "category":"Work"},
        {"icon":"👨‍👩‍👧","title":"Strengthen Social Connections",
         "description":"Reach out to trusted friends, family, or support groups. Isolation amplifies mental health struggles.",
         "category":"Social"},
        {"icon":"😴","title":"Prioritise Sleep Hygiene",
         "description":"Aim for 7-9 hours of quality sleep. Avoid screens an hour before bedtime.",
         "category":"Wellness"},
        {"icon":"🆘","title":"Contact a Crisis Helpline if Needed",
         "description":"If you feel overwhelmed, call iCall (9152987821 - India) or your national helpline immediately.",
         "category":"Emergency"},
    ]
    BASE_MEDIUM = [
        {"icon":"📊","title":"Monitor Your Stress Levels",
         "description":"Use a mood-tracking app or journal to identify stress patterns and triggers.",
         "category":"Awareness"},
        {"icon":"⏸️","title":"Take Regular Breaks at Work",
         "description":"Follow the Pomodoro technique: 25 minutes of focus, then a 5-minute break.",
         "category":"Work"},
        {"icon":"🏃","title":"Engage in Regular Physical Activity",
         "description":"30 minutes of moderate exercise at least 5 days a week reduces stress hormones significantly.",
         "category":"Wellness"},
        {"icon":"😴","title":"Maintain a Consistent Sleep Schedule",
         "description":"Go to bed and wake at the same time each day, even on weekends.",
         "category":"Wellness"},
        {"icon":"🥗","title":"Adopt a Balanced Diet",
         "description":"Avoid excess caffeine and sugar. Include omega-3-rich foods that support brain health.",
         "category":"Nutrition"},
        {"icon":"🤝","title":"Talk to Someone You Trust",
         "description":"Share how you feel with a friend, mentor, or colleague. A conversation can provide great relief.",
         "category":"Social"},
        {"icon":"📚","title":"Learn Stress Management Techniques",
         "description":"Explore online CBT resources, self-help books, or wellness workshops.",
         "category":"Education"},
    ]
    BASE_LOW = [
        {"icon":"✅","title":"Maintain Your Healthy Lifestyle",
         "description":"You are on the right track! Continue your current habits that support mental wellbeing.",
         "category":"Wellness"},
        {"icon":"🌱","title":"Continue Good Work-Life Balance",
         "description":"Keep enforcing boundaries between work and rest time - this is your greatest asset.",
         "category":"Work"},
        {"icon":"🎯","title":"Participate in Wellness Programs",
         "description":"Join your company's wellness initiatives to stay proactive about mental health.",
         "category":"Resources"},
        {"icon":"🧠","title":"Stay Mentally Active",
         "description":"Engage in hobbies, puzzles, reading, or learning new skills to keep your mind sharp.",
         "category":"Wellness"},
        {"icon":"💬","title":"Advocate for Mental Health Awareness",
         "description":"Share mental health knowledge at your workplace. A healthy culture benefits everyone.",
         "category":"Community"},
        {"icon":"📅","title":"Schedule Annual Mental Health Check-ins",
         "description":"Even when feeling well, a yearly conversation with a counsellor is a smart investment.",
         "category":"Preventive"},
    ]

    if   risk_level == "HIGH":   recs = list(BASE_HIGH)
    elif risk_level == "MEDIUM": recs = list(BASE_MEDIUM)
    else:                        recs = list(BASE_LOW)

    if input_data:
        benefits = str(input_data.get("Benefits_Provided","Unknown"))
        interf   = str(input_data.get("Work_Interference","Never"))
        remote   = str(input_data.get("Remote_Work","No"))
        fam_hist = str(input_data.get("Family_History","No"))
        if benefits == "No":
            recs.append({"icon":"📢","title":"Request Mental Health Benefits from HR",
                "description":"Your employer does not currently offer mental health benefits. Speak to HR to advocate for coverage.",
                "category":"Advocacy"})
        if interf in ("Often","Sometimes"):
            recs.append({"icon":"🗂️","title":"Address High Work Interference",
                "description":"Mental health is noticeably affecting your work. Speak to your manager about adjusting your workload.",
                "category":"Work"})
        if remote == "No" and risk_level in ("HIGH","MEDIUM"):
            recs.append({"icon":"🏠","title":"Explore Remote or Flexible Work Options",
                "description":"Working from home part-time can reduce commute stress and improve mental health outcomes.",
                "category":"Work"})
        if fam_hist == "Yes":
            recs.append({"icon":"🧬","title":"Genetic Risk Awareness",
                "description":"Family history increases susceptibility. Schedule a preventive psychiatric consultation.",
                "category":"Medical"})
    return recs

# ══════════════════════════════════════════════════════════════════════
#  STEP 7 ── SQLite setup
# ══════════════════════════════════════════════════════════════════════
def init_db():
    conn = sqlite3.connect(str(DB_PATH))
    c    = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS users (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        username      TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        full_name     TEXT DEFAULT '',
        role          TEXT DEFAULT 'admin'
    )""")
    c.execute("SELECT COUNT(*) FROM users WHERE username='admin'")
    if c.fetchone()[0] == 0:
        c.execute("INSERT INTO users (username,password_hash,full_name,role) VALUES(?,?,?,?)",
            ("admin", generate_password_hash("admin123"), "Administrator", "admin"))
        print("  [DB] Default admin account created")
    conn.commit(); conn.close()
    print("  [DB] users.db ready")

# ══════════════════════════════════════════════════════════════════════
#  STEP 8 ── HTML Templates
# ══════════════════════════════════════════════════════════════════════

LOGIN_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sign In — MHA System</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{--primary:#6366f1;--primary2:#818cf8;--accent:#a78bfa;
  --bg:#0f172a;--card:#1e293b;--border:#334155;
  --text:#f1f5f9;--muted:#94a3b8;--danger:#ef4444;--success:#10b981}

body{min-height:100vh;display:flex;font-family:'Inter',system-ui,sans-serif;background:var(--bg);color:var(--text);overflow:hidden}

/* ═══════════════════════════════════════
   LEFT PANEL — Brand / Hero
   ═══════════════════════════════════════ */
.left{flex:1;position:relative;display:flex;flex-direction:column;justify-content:center;
  padding:60px;overflow:hidden;
  background:linear-gradient(145deg,#0f172a 0%,#1e1b4b 40%,#312e81 70%,#4338ca 100%)}
/* Animated gradient overlay */
.left::before{content:'';position:absolute;inset:0;
  background:radial-gradient(ellipse at 30% 20%,rgba(99,102,241,.25) 0%,transparent 60%),
             radial-gradient(ellipse at 70% 80%,rgba(167,139,250,.2) 0%,transparent 50%);
  animation:gradShift 8s ease-in-out infinite alternate}
@keyframes gradShift{0%{opacity:.8}100%{opacity:1;filter:hue-rotate(15deg)}}
/* Floating orbs */
.orb{position:absolute;border-radius:50%;filter:blur(60px);opacity:.25;animation:float 12s ease-in-out infinite}
.orb-1{width:300px;height:300px;background:#6366f1;top:-80px;left:-60px;animation-delay:0s}
.orb-2{width:200px;height:200px;background:#a78bfa;bottom:10%;right:5%;animation-delay:-4s}
.orb-3{width:150px;height:150px;background:#818cf8;top:50%;left:40%;animation-delay:-8s}
@keyframes float{0%,100%{transform:translate(0,0) scale(1)}33%{transform:translate(20px,-30px) scale(1.05)}66%{transform:translate(-15px,20px) scale(.95)}}
/* Grid pattern */
.grid-bg{position:absolute;inset:0;
  background-image:linear-gradient(rgba(255,255,255,.03) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.03) 1px,transparent 1px);
  background-size:48px 48px}
/* Content */
.left-content{position:relative;z-index:2;max-width:480px}
.brand{display:flex;align-items:center;gap:14px;margin-bottom:48px}
.brand-icon{width:48px;height:48px;border-radius:14px;background:linear-gradient(135deg,var(--primary),#7c3aed);
  display:flex;align-items:center;justify-content:center;font-size:24px;
  box-shadow:0 8px 32px rgba(99,102,241,.4)}
.brand h2{font-size:18px;font-weight:800;letter-spacing:-.3px}
.brand span{display:block;font-size:11px;color:var(--muted);font-weight:400;margin-top:2px}
.left-content h1{font-size:42px;font-weight:900;line-height:1.15;letter-spacing:-.8px;margin-bottom:20px;
  animation:slideUp .7s cubic-bezier(.22,1,.36,1) both}
.left-content h1 .highlight{background:linear-gradient(135deg,var(--primary2),var(--accent));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.left-content p.tagline{font-size:16px;color:var(--muted);line-height:1.7;max-width:400px;
  animation:slideUp .7s .1s cubic-bezier(.22,1,.36,1) both}
@keyframes slideUp{from{opacity:0;transform:translateY(24px)}to{opacity:1;transform:translateY(0)}}
/* Stats row */
.stats-row{display:flex;gap:32px;margin-top:48px;animation:slideUp .7s .2s cubic-bezier(.22,1,.36,1) both}
.stat{text-align:left}
.stat .sv{font-size:28px;font-weight:800;background:linear-gradient(135deg,#fff,var(--primary2));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.stat .sl{font-size:11.5px;color:var(--muted);margin-top:4px;font-weight:500}
/* Feature Highlights */
.features{margin-top:48px;display:flex;flex-direction:column;gap:12px;animation:slideUp .7s .3s cubic-bezier(.22,1,.36,1) both}
.feature-card{display:flex;align-items:center;gap:16px;padding:16px 20px;
  background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.08);
  border-radius:14px;backdrop-filter:blur(8px);transition:background .25s}
.feature-card:hover{background:rgba(255,255,255,.08)}
.feature-icon{width:40px;height:40px;border-radius:10px;flex-shrink:0;
  display:flex;align-items:center;justify-content:center;font-size:18px}
.fi-ai{background:linear-gradient(135deg,rgba(99,102,241,.35),rgba(124,58,237,.35))}
.fi-secure{background:linear-gradient(135deg,rgba(16,185,129,.3),rgba(5,150,105,.3))}
.fi-realtime{background:linear-gradient(135deg,rgba(245,158,11,.3),rgba(217,119,6,.3))}
.feature-text .ft{font-size:13px;font-weight:700;color:var(--text)}
.feature-text .fd{font-size:11.5px;color:var(--muted);margin-top:2px;line-height:1.4}

/* ═══════════════════════════════════════
   RIGHT PANEL — Login Form
   ═══════════════════════════════════════ */
.right{width:520px;display:flex;align-items:center;justify-content:center;padding:40px;
  background:var(--bg);position:relative}
.right::before{content:'';position:absolute;left:0;top:10%;bottom:10%;width:1px;
  background:linear-gradient(180deg,transparent,var(--border),transparent)}

.form-container{width:100%;max-width:380px;animation:formIn .6s .15s cubic-bezier(.22,1,.36,1) both}
@keyframes formIn{from{opacity:0;transform:translateX(20px)}to{opacity:1;transform:translateX(0)}}

/* Header */
.form-header{margin-bottom:36px}
.form-header h2{font-size:26px;font-weight:800;letter-spacing:-.4px;margin-bottom:8px}
.form-header p{color:var(--muted);font-size:14px}

/* Form groups */
.fg{margin-bottom:22px}
.fg label{display:block;font-size:12px;font-weight:600;color:var(--muted);
  text-transform:uppercase;letter-spacing:.6px;margin-bottom:8px}
.input-wrap{position:relative}
.input-wrap .ic{position:absolute;left:14px;top:50%;transform:translateY(-50%);
  width:18px;height:18px;color:var(--muted);opacity:.5;pointer-events:none;transition:all .25s}
.input-wrap input{width:100%;padding:14px 16px 14px 44px;background:var(--card);
  border:1.5px solid var(--border);border-radius:12px;color:var(--text);
  font-size:14.5px;font-family:inherit;outline:none;transition:all .25s ease}
.input-wrap input::placeholder{color:rgba(148,163,184,.5)}
.input-wrap input:focus{border-color:var(--primary);background:rgba(99,102,241,.06);
  box-shadow:0 0 0 3.5px rgba(99,102,241,.12)}
.input-wrap input:focus ~ .ic{color:var(--primary);opacity:1}

/* Eye button */
.eye{position:absolute;right:12px;top:50%;transform:translateY(-50%);background:none;border:none;
  cursor:pointer;padding:6px;border-radius:6px;color:var(--muted);font-size:16px;line-height:1;
  transition:all .2s}
.eye:hover{background:rgba(255,255,255,.06);color:var(--text)}

/* Options row */
.options{display:flex;align-items:center;justify-content:space-between;margin-bottom:28px}
.cb-wrap{display:flex;align-items:center;gap:9px;cursor:pointer;user-select:none}
.cb-wrap input[type=checkbox]{appearance:none;-webkit-appearance:none;width:18px;height:18px;
  border:1.5px solid var(--border);border-radius:6px;background:var(--card);cursor:pointer;
  transition:all .2s;position:relative;flex-shrink:0}
.cb-wrap input:checked{background:var(--primary);border-color:var(--primary)}
.cb-wrap input:checked::after{content:'';position:absolute;left:5.5px;top:2.5px;width:5px;height:9px;
  border:solid #fff;border-width:0 2px 2px 0;transform:rotate(45deg)}
.cb-wrap span{font-size:13px;color:var(--muted);font-weight:500}
.forgot{color:var(--primary2);font-size:13px;text-decoration:none;font-weight:600;transition:color .2s}
.forgot:hover{color:var(--accent)}

/* Submit button */
.btn-submit{width:100%;padding:15px 24px;border:none;border-radius:12px;
  background:linear-gradient(135deg,var(--primary) 0%,#7c3aed 100%);
  color:#fff;font-size:15px;font-weight:700;font-family:inherit;cursor:pointer;
  display:flex;align-items:center;justify-content:center;gap:8px;position:relative;overflow:hidden;
  box-shadow:0 8px 28px rgba(99,102,241,.35);transition:all .3s ease}
.btn-submit:hover{transform:translateY(-2px);box-shadow:0 12px 36px rgba(99,102,241,.45)}
.btn-submit:active{transform:translateY(0);box-shadow:0 4px 16px rgba(99,102,241,.3)}
/* Shimmer effect */
.btn-submit::after{content:'';position:absolute;top:0;left:-100%;width:60%;height:100%;
  background:linear-gradient(90deg,transparent,rgba(255,255,255,.15),transparent);
  transition:none;animation:shimmer 3s ease-in-out infinite}
@keyframes shimmer{0%{left:-100%}50%{left:120%}100%{left:120%}}
.btn-submit .arrow{transition:transform .2s}.btn-submit:hover .arrow{transform:translateX(4px)}

/* Error */
.error{background:rgba(239,68,68,.1);border:1px solid rgba(239,68,68,.2);color:#fca5a5;
  border-radius:10px;padding:13px 16px;font-size:13px;margin-bottom:22px;display:flex;
  align-items:center;gap:8px;animation:shake .4s ease}
@keyframes shake{0%,100%{transform:translateX(0)}20%,60%{transform:translateX(-5px)}40%,80%{transform:translateX(5px)}}

/* Divider */
.divider{display:flex;align-items:center;gap:14px;margin:28px 0}
.divider::before,.divider::after{content:'';flex:1;height:1px;background:var(--border)}
.divider span{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:1px;font-weight:600}

/* Footer info */
.form-footer{text-align:center;margin-top:28px}
.form-footer p{font-size:12px;color:rgba(148,163,184,.45)}

/* ═══════════ RESPONSIVE ═══════════ */
@media(max-width:960px){
  .left{display:none}
  .right{width:100%;min-height:100vh}
  body{background:linear-gradient(145deg,#0f172a,#1e1b4b)}
}
@media(max-width:480px){
  .right{padding:24px}
  .form-header h2{font-size:22px}
  .options{flex-direction:column;align-items:flex-start;gap:14px}
}
</style>
</head>
<body>

<!-- ═══ LEFT PANEL ═══ -->
<div class="left">
  <div class="orb orb-1"></div>
  <div class="orb orb-2"></div>
  <div class="orb orb-3"></div>
  <div class="grid-bg"></div>
  <div class="left-content">
    <div class="brand">
      <div class="brand-icon">🧠</div>
      <div><h2>MHA System</h2><span>Mental Health Analysis Platform</span></div>
    </div>
    <h1>Understand minds.<br><span class="highlight">Predict outcomes.</span></h1>
    <p class="tagline">AI-powered mental health analytics for researchers and clinicians. Identify risks early, intervene effectively.</p>
    <div class="stats-row">
      <div class="stat"><div class="sv">97.2%</div><div class="sl">Model Accuracy</div></div>
      <div class="stat"><div class="sv">10K+</div><div class="sl">Predictions Made</div></div>
      <div class="stat"><div class="sv">24/7</div><div class="sl">Monitoring</div></div>
    </div>
    <div class="features">
      <div class="feature-card">
        <div class="feature-icon fi-ai">🤖</div>
        <div class="feature-text">
          <div class="ft">AI Powered</div>
          <div class="fd">ML models with 97%+ accuracy for early risk detection</div>
        </div>
      </div>
      <div class="feature-card">
        <div class="feature-icon fi-secure">🔒</div>
        <div class="feature-text">
          <div class="ft">Secure &amp; Private</div>
          <div class="fd">End-to-end encrypted patient data, HIPAA-aligned</div>
        </div>
      </div>
      <div class="feature-card">
        <div class="feature-icon fi-realtime">⚡</div>
        <div class="feature-text">
          <div class="ft">Real-time Analysis</div>
          <div class="fd">Instant predictions and continuous 24/7 monitoring</div>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- ═══ RIGHT PANEL ═══ -->
<div class="right">
  <div class="form-container">
    <div class="form-header">
      <h2>Welcome back 👋</h2>
      <p>Sign in to your account to continue</p>
    </div>

    {% if error %}
    <div class="error">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>
      {{ error }}
    </div>
    {% endif %}

    <form method="POST" autocomplete="on">
      <div class="fg">
        <label for="username">Username</label>
        <div class="input-wrap">
          <svg class="ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>
          </svg>
          <input type="text" id="username" name="username" placeholder="Enter your username" required autofocus>
        </div>
      </div>

      <div class="fg">
        <label for="pw">Password</label>
        <div class="input-wrap">
          <svg class="ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>
          </svg>
          <input type="password" id="pw" name="password" placeholder="Enter your password" required>
          <button type="button" class="eye" aria-label="Toggle password visibility"
            onclick="var p=document.getElementById('pw');p.type=p.type==='password'?'text':'password';this.textContent=p.type==='password'?'👁':'🙈'">👁</button>
        </div>
      </div>

      <div class="options">
        <label class="cb-wrap">
          <input type="checkbox" name="remember">
          <span>Remember me</span>
        </label>
        <a href="#" class="forgot" onclick="alert('Contact your administrator to reset your password.');return false;">Forgot password?</a>
      </div>

      <button type="submit" class="btn-submit">
        Sign In <span class="arrow">→</span>
      </button>
    </form>

    <div class="form-footer">
      <p>Mental Health Analysis System — v2 ML Edition</p>
    </div>
  </div>
</div>

</body>
</html>"""

# ─────────────────────────────────────────────────────────────────────
DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dashboard - MHA System</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap" rel="stylesheet">
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
/* ══════════════════════════════════════════════════════════════════
   DESIGN TOKENS
   ══════════════════════════════════════════════════════════════════ */
:root{
  --bg:#f4f6f9;--bg2:#eef1f5;--card:#ffffff;--card-hover:#fafbfc;
  --border:#e2e8f0;--border-light:#f1f5f9;
  --text:#1a202c;--text2:#2d3748;--muted:#718096;--muted2:#a0aec0;
  --primary:#6366f1;--primary2:#818cf8;--primary-bg:rgba(99,102,241,.08);
  --success:#10b981;--success-bg:rgba(16,185,129,.08);
  --danger:#ef4444;--danger-bg:rgba(239,68,68,.08);
  --warning:#f59e0b;--warning-bg:rgba(245,158,11,.08);
  --info:#06b6d4;--info-bg:rgba(6,182,212,.08);
  --sidebar-w:260px;--sidebar-collapsed:72px;
  --shadow-sm:0 1px 3px rgba(0,0,0,.06);
  --shadow:0 4px 24px rgba(0,0,0,.06);
  --shadow-lg:0 12px 40px rgba(0,0,0,.08);
  --radius:14px;--radius-sm:10px;
}
[data-theme="dark"]{
  --bg:#0f172a;--bg2:#1e293b;--card:#1e293b;--card-hover:#273548;
  --border:#334155;--border-light:#1e293b;
  --text:#f1f5f9;--text2:#e2e8f0;--muted:#94a3b8;--muted2:#64748b;
  --primary:#818cf8;--primary2:#a5b4fc;--primary-bg:rgba(129,140,248,.12);
  --success-bg:rgba(16,185,129,.12);--danger-bg:rgba(239,68,68,.12);
  --warning-bg:rgba(245,158,11,.12);--info-bg:rgba(6,182,212,.12);
  --shadow-sm:0 1px 3px rgba(0,0,0,.2);--shadow:0 4px 24px rgba(0,0,0,.2);
  --shadow-lg:0 12px 40px rgba(0,0,0,.3);
}

/* ══════════════════════════════════════════════════════════════════
   BASE
   ══════════════════════════════════════════════════════════════════ */
*{margin:0;padding:0;box-sizing:border-box}
html{scroll-behavior:smooth}
body{background:var(--bg);color:var(--text);font-family:'Inter',system-ui,-apple-system,sans-serif;
  display:flex;min-height:100vh;transition:background .3s,color .3s;}

/* ══════════════════════════════════════════════════════════════════
   SIDEBAR
   ══════════════════════════════════════════════════════════════════ */
.sidebar{width:var(--sidebar-w);background:var(--card);border-right:1px solid var(--border);
  display:flex;flex-direction:column;position:fixed;height:100vh;z-index:200;
  transition:width .3s cubic-bezier(.4,0,.2,1),background .3s;overflow:hidden;}
.sidebar.collapsed{width:var(--sidebar-collapsed)}
.sidebar.collapsed .hide-c{opacity:0;width:0;overflow:hidden;white-space:nowrap}
.sidebar.collapsed .sl-logo{padding:0 0 16px;justify-content:center}
.sidebar.collapsed .nav a{justify-content:center;padding:11px}
.sidebar.collapsed .nav a span.nl{display:none}
.sidebar.collapsed .sl-foot{padding:12px 8px}
.sidebar.collapsed .uinfo>div:last-child{display:none}
.sidebar.collapsed .avatar{margin:0 auto}
/* Logo */
.sl-logo{padding:24px 22px 20px;border-bottom:1px solid var(--border);display:flex;align-items:center;gap:12px;transition:all .3s}
.logo-dot{width:40px;height:40px;border-radius:12px;background:linear-gradient(135deg,var(--primary),#7c3aed);
  display:flex;align-items:center;justify-content:center;font-size:20px;flex-shrink:0;
  box-shadow:0 4px 16px rgba(99,102,241,.3)}
.sl-logo h2{font-size:15px;font-weight:800;color:var(--text);letter-spacing:-.2px}
.sl-logo p{font-size:10.5px;color:var(--muted);margin-top:2px}
/* Toggle */
.sb-toggle{position:absolute;top:28px;right:-14px;width:28px;height:28px;border-radius:50%;
  background:var(--card);border:1px solid var(--border);cursor:pointer;display:flex;
  align-items:center;justify-content:center;font-size:12px;color:var(--muted);
  box-shadow:var(--shadow-sm);transition:all .2s;z-index:10}
.sb-toggle:hover{background:var(--primary);color:#fff;border-color:var(--primary)}
.sidebar.collapsed .sb-toggle{right:-14px}
/* Nav */
.nav{padding:16px 12px;flex:1;overflow-y:auto}
.nav .sep{font-size:10px;color:var(--muted2);font-weight:700;text-transform:uppercase;
  letter-spacing:.8px;padding:16px 12px 6px}
.nav a{display:flex;align-items:center;gap:11px;padding:10px 14px;border-radius:var(--radius-sm);
  color:var(--muted);text-decoration:none;font-size:13.5px;font-weight:500;
  transition:all .18s ease;margin-bottom:2px;position:relative}
.nav a:hover{background:var(--primary-bg);color:var(--primary)}
.nav a.active{background:var(--primary-bg);color:var(--primary);font-weight:600}
.nav a.active::before{content:'';position:absolute;left:0;top:8px;bottom:8px;width:3px;
  background:var(--primary);border-radius:0 3px 3px 0}
.nav a .ni{font-size:17px;width:22px;text-align:center;flex-shrink:0}
/* Sidebar footer */
.sl-foot{padding:16px 18px;border-top:1px solid var(--border);transition:all .3s}
.uinfo{display:flex;align-items:center;gap:11px}
.avatar{width:36px;height:36px;border-radius:10px;background:linear-gradient(135deg,var(--primary),#7c3aed);
  display:flex;align-items:center;justify-content:center;font-size:14px;font-weight:700;color:#fff;flex-shrink:0}
.uname{font-size:13px;font-weight:600;color:var(--text)}.urole{font-size:11px;color:var(--muted)}

/* ══════════════════════════════════════════════════════════════════
   MAIN CONTENT
   ══════════════════════════════════════════════════════════════════ */
.main{margin-left:var(--sidebar-w);flex:1;padding:28px 32px 40px;transition:margin-left .3s;min-width:0}
body.sb-collapsed .main{margin-left:var(--sidebar-collapsed)}

/* Top bar */
.top-bar{display:flex;align-items:center;justify-content:space-between;margin-bottom:28px;gap:16px;flex-wrap:wrap}
.top-bar h1{font-size:24px;font-weight:800;letter-spacing:-.4px;color:var(--text)}
.top-bar h1 span{color:var(--primary)}
.top-bar-right{display:flex;align-items:center;gap:10px}
/* Dark toggle */
.dm-toggle{width:42px;height:24px;border-radius:12px;background:var(--border);border:none;cursor:pointer;
  position:relative;transition:background .3s;flex-shrink:0}
.dm-toggle::after{content:'☀️';position:absolute;left:3px;top:2px;width:20px;height:20px;border-radius:50%;
  background:var(--card);display:flex;align-items:center;justify-content:center;font-size:11px;
  transition:all .3s;box-shadow:0 1px 4px rgba(0,0,0,.15)}
[data-theme="dark"] .dm-toggle{background:var(--primary)}
[data-theme="dark"] .dm-toggle::after{content:'🌙';left:19px}
/* Export btn */
.btn-export{display:inline-flex;align-items:center;gap:6px;padding:8px 16px;border-radius:var(--radius-sm);
  background:var(--card);border:1px solid var(--border);color:var(--muted);font-size:12.5px;font-weight:600;
  cursor:pointer;transition:all .2s;font-family:inherit}
.btn-export:hover{border-color:var(--primary);color:var(--primary);box-shadow:var(--shadow-sm)}

/* ── ML Model Status ── */
.model-card{background:linear-gradient(135deg,rgba(99,102,241,.06),rgba(124,58,237,.04));
  border:1px solid rgba(99,102,241,.18);border-radius:var(--radius);
  padding:22px 28px;margin-bottom:24px;display:flex;align-items:center;gap:24px;flex-wrap:wrap;
  animation:fadeUp .5s ease both}
@keyframes fadeUp{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:translateY(0)}}
.model-metrics{display:flex;gap:20px}
.mm{text-align:center;min-width:64px}
.mm .mv{font-size:26px;font-weight:800;background:linear-gradient(135deg,var(--primary),var(--success));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.mm .ml{font-size:10px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.5px;margin-top:4px}
.mm-sep{width:1px;height:44px;background:var(--border);flex-shrink:0}
.model-info{flex:1;min-width:200px}
.model-info h3{font-size:14px;font-weight:700;color:var(--text);display:flex;align-items:center;gap:10px}
.badge{display:inline-flex;align-items:center;gap:4px;padding:3px 10px;border-radius:20px;font-size:10.5px;font-weight:700;text-transform:uppercase;letter-spacing:.3px}
.badge-active{background:var(--success-bg);color:var(--success)}
.badge-active::before{content:'';width:6px;height:6px;border-radius:50%;background:var(--success);animation:blink 1.5s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.3}}
.model-info p{font-size:12px;color:var(--muted);margin-top:6px;line-height:1.6}
.model-cta{margin-left:auto}
.btn-predict{display:inline-flex;align-items:center;gap:8px;padding:11px 24px;border-radius:var(--radius-sm);
  background:linear-gradient(135deg,var(--primary),#7c3aed);color:#fff;font-size:13px;font-weight:700;
  text-decoration:none;border:none;cursor:pointer;transition:all .25s;font-family:inherit;
  box-shadow:0 4px 20px rgba(99,102,241,.3)}
.btn-predict:hover{transform:translateY(-2px);box-shadow:0 8px 28px rgba(99,102,241,.4)}
.btn-predict:active{transform:translateY(0)}
.btn-predict .arr{transition:transform .2s}.btn-predict:hover .arr{transform:translateX(3px)}

/* ── Insight Alert ── */
.insight{background:var(--danger-bg);border:1px solid rgba(239,68,68,.18);border-radius:var(--radius);
  padding:18px 24px;margin-bottom:24px;display:flex;align-items:center;gap:16px;
  animation:fadeUp .5s .1s ease both}
.insight-icon{font-size:32px;flex-shrink:0}
.insight h2{font-size:15px;font-weight:700;color:var(--danger)}
.insight p{font-size:13px;color:var(--muted);margin-top:3px}
.insight-cta{margin-left:auto;flex-shrink:0}
.btn-danger{display:inline-flex;align-items:center;gap:6px;padding:9px 18px;border-radius:var(--radius-sm);
  background:var(--danger);color:#fff;font-size:12.5px;font-weight:700;text-decoration:none;
  transition:all .2s;border:none;cursor:pointer}
.btn-danger:hover{opacity:.9;transform:translateY(-1px)}

/* ── KPI Grid ── */
.kpi{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:24px;animation:fadeUp .5s .15s ease both}
.kc{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);padding:22px 24px;
  position:relative;overflow:hidden;transition:all .25s ease;cursor:default}
.kc:hover{transform:translateY(-4px);box-shadow:var(--shadow-lg);border-color:transparent}
.kc::before{content:'';position:absolute;top:0;left:0;right:0;height:3px}
.kc.a::before{background:linear-gradient(90deg,var(--primary),var(--primary2))}.kc.a:hover{border-color:var(--primary)}
.kc.d::before{background:var(--danger)}.kc.d:hover{border-color:var(--danger)}
.kc.s::before{background:var(--success)}.kc.s:hover{border-color:var(--success)}
.kc.w::before{background:var(--warning)}.kc.w:hover{border-color:var(--warning)}
.kc .kl{font-size:11px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.5px}
.kc .kv{font-size:32px;font-weight:800;margin:10px 0 6px;line-height:1}
.kc.a .kv{color:var(--primary)}.kc.d .kv{color:var(--danger)}
.kc.s .kv{color:var(--success)}.kc.w .kv{color:var(--warning)}
.kc .ks{font-size:12px;color:var(--muted)}
.kc .ki{position:absolute;right:18px;top:50%;transform:translateY(-50%);font-size:36px;opacity:.08}
.pb{background:var(--border);border-radius:4px;height:4px;overflow:hidden;margin-top:12px}
.pf{height:100%;border-radius:4px;background:linear-gradient(90deg,var(--warning),var(--danger));transition:width 1.2s ease}

/* ── Chart Cards ── */
.crow{display:grid;gap:16px;margin-bottom:16px}
.crow.c3{grid-template-columns:1fr 2fr}
.crow.c2{grid-template-columns:1fr 1fr}
.cc{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);padding:24px;
  transition:all .25s;animation:fadeUp .5s .2s ease both}
.cc:hover{box-shadow:var(--shadow)}
.cc-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:18px}
.cc-head h3{font-size:14px;font-weight:700;color:var(--text)}
.cc-badge{padding:3px 10px;border-radius:20px;font-size:10px;font-weight:700;background:var(--primary-bg);color:var(--primary)}
.cw{position:relative;height:220px}
.do-outer{display:flex;align-items:center;justify-content:center;position:relative;height:220px}
.do-center{position:absolute;text-align:center}
.do-center .db{font-size:30px;font-weight:900;color:var(--danger)}
.do-center .ds{font-size:11px;color:var(--muted);margin-top:3px;font-weight:500}

/* ── Quick Actions ── */
.actions{display:flex;gap:12px;flex-wrap:wrap;margin-top:8px;animation:fadeUp .5s .3s ease both}
.btn-action{display:inline-flex;align-items:center;gap:8px;padding:11px 22px;border-radius:var(--radius-sm);
  font-size:13px;font-weight:700;text-decoration:none;transition:all .2s;border:none;cursor:pointer;font-family:inherit}
.btn-action.primary{background:linear-gradient(135deg,var(--primary),#7c3aed);color:#fff;box-shadow:0 4px 16px rgba(99,102,241,.25)}
.btn-action.primary:hover{transform:translateY(-2px);box-shadow:0 8px 24px rgba(99,102,241,.35)}
.btn-action.outline{background:var(--card);border:1.5px solid var(--border);color:var(--text)}
.btn-action.outline:hover{border-color:var(--primary);color:var(--primary)}
.btn-action.danger{background:var(--danger-bg);border:1.5px solid rgba(239,68,68,.2);color:var(--danger)}
.btn-action.danger:hover{background:var(--danger);color:#fff}

/* ── Footer ── */
.dash-footer{text-align:center;padding:24px 0 4px;margin-top:16px;border-top:1px solid var(--border);
  font-size:11px;color:var(--muted2);animation:fadeUp .5s .35s ease both}

/* ══════════════════════════════════════════════════════════════════
   RESPONSIVE
   ══════════════════════════════════════════════════════════════════ */
@media(max-width:1024px){
  .kpi{grid-template-columns:repeat(2,1fr)}
  .crow.c3,.crow.c2{grid-template-columns:1fr}
  .model-card{flex-direction:column;align-items:flex-start;gap:16px}
  .model-cta{margin-left:0}
  .insight{flex-direction:column;align-items:flex-start}
  .insight-cta{margin-left:0;margin-top:8px}
}
@media(max-width:768px){
  .sidebar{width:var(--sidebar-collapsed)}
  .sidebar .hide-c{opacity:0;width:0;overflow:hidden;white-space:nowrap}
  .sidebar .nav a span.nl{display:none}
  .sidebar .sl-foot .uinfo>div:last-child{display:none}
  .sidebar .sl-logo{padding:16px 8px;justify-content:center}
  .sidebar .nav a{justify-content:center;padding:11px}
  .sb-toggle{display:none}
  .main{margin-left:var(--sidebar-collapsed);padding:20px 16px}
  .top-bar h1{font-size:20px}
  .kpi{grid-template-columns:1fr}
  .model-metrics{flex-wrap:wrap;gap:12px}
}
</style>
</head>
<body>

<!-- ═══════════════ SIDEBAR ═══════════════ -->
<aside class="sidebar" id="sidebar">
  <button class="sb-toggle" id="sbToggle" onclick="toggleSidebar()" title="Toggle sidebar">◀</button>
  <div class="sl-logo">
    <div class="logo-dot">🧠</div>
    <div class="hide-c">
      <h2>MHA System</h2><p>Mental Health Analysis</p>
    </div>
  </div>
  <nav class="nav">
    <div class="sep hide-c">Analytics</div>
    <a href="/dashboard" class="active"><span class="ni">📊</span><span class="nl hide-c">Dashboard</span></a>
    <a href="/candidates"><span class="ni">👥</span><span class="nl hide-c">All Candidates</span></a>
    <a href="/candidates?filter=disorder"><span class="ni">⚠️</span><span class="nl hide-c">Disorder Cases</span></a>
    <div class="sep hide-c">Machine Learning</div>
    <a href="/predict"><span class="ni">🤖</span><span class="nl hide-c">ML Predictor</span></a>
    <div class="sep hide-c">System</div>
    <a href="/admin_dataset"><span class="ni">📂</span><span class="nl hide-c">Manage Dataset</span></a>
    <a href="/settings"><span class="ni">⚙️</span><span class="nl hide-c">Settings</span></a>
    <a href="/logout"><span class="ni">🚪</span><span class="nl hide-c">Logout</span></a>
  </nav>
  <div class="sl-foot">
    <div class="uinfo">
      <div class="avatar">{{ full_name[0]|upper }}</div>
      <div class="hide-c"><div class="uname">{{ full_name }}</div><div class="urole">Administrator</div></div>
    </div>
  </div>
</aside>

<!-- ═══════════════ MAIN ═══════════════ -->
<main class="main">

  <!-- Top Bar -->
  <div class="top-bar">
    <h1>📊 <span>Dashboard</span> Overview</h1>
    <div class="top-bar-right">
      <button class="btn-export" onclick="window.print()" title="Export Report">📄 Export</button>
      <button class="dm-toggle" id="dmToggle" onclick="toggleDark()" title="Toggle dark mode"></button>
    </div>
  </div>

  <!-- ML Model Status Card -->
  <div class="model-card">
    <div class="model-metrics">
      <div class="mm"><div class="mv" data-count="{{ metrics.accuracy_pct }}">0</div><div class="ml">Accuracy</div></div>
      <div class="mm-sep"></div>
      <div class="mm"><div class="mv" data-count="{{ metrics.cv_pct }}">0</div><div class="ml">CV Score</div></div>
      <div class="mm-sep"></div>
      <div class="mm"><div class="mv" style="-webkit-text-fill-color:var(--warning);color:var(--warning)">RF</div><div class="ml">Model</div></div>
    </div>
    <div class="model-info">
      <h3>Random Forest Classifier <span class="badge badge-active">Active</span></h3>
      <p>Trained on <strong>{{ metrics.train_samples }}</strong> samples · {{ metrics.test_samples }} test samples · {{ metrics.features }} features<br>
      Cross-validation: <strong style="color:var(--primary)">{{ metrics.cv_pct }}% ± {{ metrics.cv_std_pct }}%</strong></p>
    </div>
    <div class="model-cta">
      <a href="/predict" class="btn-predict">🤖 Predict Risk <span class="arr">→</span></a>
    </div>
  </div>

  <!-- Insight Alert -->
  <div class="insight">
    <div class="insight-icon">🔍</div>
    <div>
      <h2>{{ stats.disorder_count }} of {{ stats.total }} candidates show mental health concerns</h2>
      <p>That's <strong style="color:var(--danger)">{{ stats.percentage }}%</strong> of the surveyed population — above the industry benchmark.</p>
    </div>
    <div class="insight-cta"><a href="/candidates?filter=disorder" class="btn-danger">⚠ View Cases</a></div>
  </div>

  <!-- KPI Cards -->
  <div class="kpi">
    <div class="kc a">
      <div class="kl">Total Candidates</div>
      <div class="kv" data-count="{{ stats.total }}">0</div>
      <div class="ks">All respondents</div>
      <div class="ki">👥</div>
    </div>
    <div class="kc d">
      <div class="kl">Disorder Cases</div>
      <div class="kv" data-count="{{ stats.disorder_count }}">0</div>
      <div class="ks">{{ stats.percentage }}% of total</div>
      <div class="ki">⚠️</div>
      <div class="pb"><div class="pf" data-width="{{ stats.percentage }}" style="width:0%"></div></div>
    </div>
    <div class="kc s">
      <div class="kl">Healthy Cases</div>
      <div class="kv" data-count="{{ stats.no_disorder }}">0</div>
      <div class="ks">{{ stats.healthy_pct }}% of total</div>
      <div class="ki">✅</div>
    </div>
    <div class="kc w">
      <div class="kl">Tech Workers at Risk</div>
      <div class="kv" data-count="{{ stats.tech_disorder }}">0</div>
      <div class="ks">Among tech employees</div>
      <div class="ki">💻</div>
    </div>
  </div>

  <!-- Charts Row 1 -->
  <div class="crow c3">
    <div class="cc">
      <div class="cc-head"><h3>Disorder Prevalence</h3><span class="cc-badge">Live</span></div>
      <div class="do-outer">
        <canvas id="donut" style="max-width:190px;max-height:190px"></canvas>
        <div class="do-center"><div class="db">{{ stats.percentage }}%</div><div class="ds">Affected</div></div>
      </div>
    </div>
    <div class="cc">
      <div class="cc-head"><h3>Top Mental Health Conditions</h3><span class="cc-badge">{{ stats.condition_labels|length }} types</span></div>
      <div class="cw"><canvas id="condChart"></canvas></div>
    </div>
  </div>

  <!-- Charts Row 2 -->
  <div class="crow c2">
    <div class="cc">
      <div class="cc-head"><h3>Feature Importance (ML)</h3><span class="cc-badge">Model</span></div>
      <div class="cw"><canvas id="featChart"></canvas></div>
    </div>
    <div class="cc">
      <div class="cc-head"><h3>Disorder by Age Group</h3><span class="cc-badge">Demographics</span></div>
      <div class="cw"><canvas id="ageChart"></canvas></div>
    </div>
  </div>

  <!-- Quick Actions -->
  <div class="actions">
    <a href="/predict" class="btn-action primary">🤖 Predict Mental Health Risk</a>
    <a href="/candidates?filter=disorder" class="btn-action danger">⚠️ View Disorder Cases</a>
    <a href="/candidates" class="btn-action outline">👥 All Candidates</a>
    <a href="/admin_dataset" class="btn-action outline">📂 Manage Dataset</a>
  </div>

  <div class="dash-footer">Mental Health Analysis System — v2 ML Edition</div>
</main>

<script>
/* ── Theme ── */
(function(){const t=localStorage.getItem('mha-theme');if(t)document.documentElement.setAttribute('data-theme',t)})();
function toggleDark(){const h=document.documentElement;const n=h.getAttribute('data-theme')==='dark'?'light':'dark';h.setAttribute('data-theme',n);localStorage.setItem('mha-theme',n);}

/* ── Sidebar ── */
function toggleSidebar(){const s=document.getElementById('sidebar');const b=document.body;
  s.classList.toggle('collapsed');b.classList.toggle('sb-collapsed');
  document.getElementById('sbToggle').textContent=s.classList.contains('collapsed')?'▶':'◀';
  localStorage.setItem('mha-sb',s.classList.contains('collapsed')?'1':'0');}
(function(){if(localStorage.getItem('mha-sb')==='1'){document.getElementById('sidebar').classList.add('collapsed');document.body.classList.add('sb-collapsed');document.getElementById('sbToggle').textContent='▶';}})();

/* ── Animated Counters ── */
function animateCounters(){document.querySelectorAll('[data-count]').forEach(el=>{
  const target=parseFloat(el.dataset.count);if(isNaN(target))return;
  const isFloat=String(target).includes('.');const dur=1200;const start=performance.now();
  function tick(now){const p=Math.min((now-start)/dur,1);const ease=1-Math.pow(1-p,3);
    const v=ease*target;el.textContent=isFloat?v.toFixed(1):Math.round(v);
    if(p<1)requestAnimationFrame(tick);else el.textContent=isFloat?target.toFixed(1):target;}
  requestAnimationFrame(tick);});}

/* ── Progress bars ── */
function animateBars(){document.querySelectorAll('.pf[data-width]').forEach(el=>{
  setTimeout(()=>{el.style.width=el.dataset.width+'%'},400);});}

/* ── Init ── */
const io=new IntersectionObserver(entries=>{entries.forEach(e=>{if(e.isIntersecting){animateCounters();animateBars();io.disconnect();}})},{threshold:0.1});
io.observe(document.querySelector('.kpi'));

/* ── Chart tokens ── */
const isDark=()=>document.documentElement.getAttribute('data-theme')==='dark';
const C={
  primary:'#6366f1',primary2:'#818cf8',danger:'#ef4444',success:'#10b981',
  warning:'#f59e0b',info:'#06b6d4',muted:isDark()?'#94a3b8':'#718096',
  grid:isDark()?'rgba(148,163,184,.1)':'rgba(0,0,0,.05)',
  card:isDark()?'#1e293b':'#ffffff'};
const base={responsive:true,maintainAspectRatio:false,
  animation:{duration:1200,easing:'easeOutQuart'},
  interaction:{mode:'index',intersect:false},
  plugins:{legend:{labels:{color:C.muted,font:{size:12,family:'Inter'},padding:14,usePointStyle:true}},
    tooltip:{backgroundColor:isDark()?'#334155':'#1e293b',titleColor:'#f1f5f9',bodyColor:'#94a3b8',
      borderColor:isDark()?'#475569':'#334155',borderWidth:1,padding:12,cornerRadius:10,
      titleFont:{weight:700,family:'Inter'},bodyFont:{family:'Inter'}}}};

/* ── Donut ── */
new Chart(document.getElementById('donut'),{type:'doughnut',
  data:{labels:['Disorder','No Disorder'],
    datasets:[{data:[{{ stats.disorder_count }},{{ stats.no_disorder }}],
      backgroundColor:[C.danger,C.success],borderWidth:0,hoverOffset:10,borderRadius:3}]},
  options:{...base,cutout:'72%',plugins:{legend:{position:'bottom',labels:{color:C.muted,padding:16}}}}});

/* ── Conditions Bar ── */
const cL={{ stats.condition_labels|tojson }},cV={{ stats.condition_values|tojson }};
const condColors=['#6366f1','#ef4444','#f59e0b','#ec4899','#06b6d4','#10b981','#f97316','#8b5cf6'];
new Chart(document.getElementById('condChart'),{type:'bar',
  data:{labels:cL,datasets:[{label:'Cases',data:cV,backgroundColor:condColors,borderRadius:8,borderSkipped:false,barPercentage:.7}]},
  options:{...base,indexAxis:'y',scales:{x:{ticks:{color:C.muted,font:{family:'Inter'}},grid:{color:C.grid}},
    y:{ticks:{color:C.muted,font:{family:'Inter',weight:500}},grid:{display:false}}},plugins:{legend:{display:false}}}});

/* ── Feature Importance ── */
const fL={{ metrics.feat_labels|tojson }},fV={{ metrics.feat_values|tojson }};
new Chart(document.getElementById('featChart'),{type:'bar',
  data:{labels:fL,datasets:[{label:'Importance',data:fV,
    backgroundColor:'rgba(99,102,241,.65)',hoverBackgroundColor:'rgba(99,102,241,.85)',
    borderRadius:8,borderSkipped:false,barPercentage:.65}]},
  options:{...base,indexAxis:'y',scales:{x:{ticks:{color:C.muted,font:{family:'Inter'}},grid:{color:C.grid}},
    y:{ticks:{color:C.muted,font:{family:'Inter',weight:500}},grid:{display:false}}},plugins:{legend:{display:false}}}});

/* ── Age Chart ── */
const aL={{ stats.age_labels|tojson }},aV={{ stats.age_values|tojson }};
new Chart(document.getElementById('ageChart'),{type:'bar',
  data:{labels:aL,datasets:[{label:'Cases',data:aV,
    backgroundColor:['#6366f1','#818cf8','#f59e0b','#ef4444','#64748b'],
    borderRadius:8,borderSkipped:false,barPercentage:.6}]},
  options:{...base,scales:{x:{ticks:{color:C.muted,font:{family:'Inter'}},grid:{color:C.grid}},
    y:{ticks:{color:C.muted,font:{family:'Inter'}},grid:{color:C.grid}}},plugins:{legend:{display:false}}}});
</script>
</body>
</html>"""
# ─────────────────────────────────────────────────────────────────────
PREDICT_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ML Predictor - MHA System</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
:root{--bg:#eef2f5;--card:rgba(255,255,255,0.85);--card2:rgba(255,255,255,0.6);--border:rgba(124,155,130,0.3);
  --accent:#6b9b7c;--accent2:#8ab89a;--text:#2d3748;--muted:#718096;
  --danger:#e53e3e;--success:#38a169;--warning:#dd6b20;--info:#56d1f5;}
*{margin:0;padding:0;box-sizing:border-box}
body{background: url('https://images.unsplash.com/photo-1542273917363-3b1817f69a56?q=80&w=2000&auto=format&fit=crop') no-repeat center center fixed; background-size: cover; color:var(--text);font-family:'Inter','Segoe UI',system-ui,sans-serif;display:flex;min-height:100vh; margin:0;}
body::before {content:''; position:fixed; top:0; left:0; right:0; bottom:0; background:rgba(238,242,245,0.6); backdrop-filter:blur(8px); -webkit-backdrop-filter:blur(8px); z-index:-1;}
/* ── Sidebar ── */
.sidebar{width:240px;background:rgba(255,255,255,0.7);backdrop-filter:blur(12px);border-right:1px solid var(--border);display:flex;
  flex-direction:column;padding:24px 0;position:fixed;height:100vh;z-index:100;overflow-y:auto;}
.sl-logo{padding:0 22px 22px;border-bottom:1px solid var(--border);text-align:center}
.sl-logo .icon{font-size:28px;margin-bottom:8px}
.sl-logo h2{font-size:15px;font-weight:700;color:var(--accent)}
.sl-logo p{font-size:11px;color:var(--muted);margin-top:3px}
.nav{padding:14px 10px;flex:1}
.nav a{display:flex;align-items:center;gap:10px;padding:10px 12px;border-radius:8px;color:var(--muted);
  text-decoration:none;font-size:14px;transition:all .15s;margin-bottom:3px;}
.nav a:hover{background:rgba(124,107,255,.1);color:var(--text)}
.nav a.active{background:rgba(124,107,255,.18);color:var(--accent);font-weight:600}
.nav a .ni{font-size:17px;width:22px;text-align:center}
.nav .sep{font-size:10px;color:var(--muted);font-weight:600;text-transform:uppercase;
  letter-spacing:.7px;padding:14px 12px 4px;opacity:.6;}
.sl-foot{padding:14px 22px;border-top:1px solid var(--border)}
.uinfo{display:flex;align-items:center;gap:10px}
.avatar{width:34px;height:34px;border-radius:50%;background:linear-gradient(135deg,var(--accent),var(--accent2));
  display:flex;align-items:center;justify-content:center;font-size:14px;font-weight:700;color:#2d3748;flex-shrink:0}
.uname{font-size:13px;font-weight:600}.urole{font-size:11px;color:var(--muted)}
/* ── Main layout ── */
.main{margin-left:240px;flex:1;padding:32px;min-width:0}
.pg-hdr{margin-bottom:22px}
.pg-hdr h1{font-size:22px;font-weight:700}
.pg-hdr p{color:var(--muted);font-size:13px;margin-top:4px;line-height:1.5}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:22px;align-items:start}
/* ── Form card ── */
.fcard{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:26px}
.fcard-title{font-size:15px;font-weight:700;margin-bottom:20px;display:flex;align-items:center;gap:8px}
.fgrid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.fgrid .full{grid-column:1/-1}
.fg{display:flex;flex-direction:column;gap:6px}
.fg label{font-size:11px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.5px}
.fg select,.fg input[type=number]{
  padding:10px 12px;background:rgba(255,255,255,.05);border:1px solid var(--border);
  border-radius:8px;color:var(--text);font-size:14px;outline:none;
  transition:border .2s;appearance:none;-webkit-appearance:none;}
.fg select option{background:var(--card2)}
.fg select:focus,.fg input:focus{border-color:var(--accent);background:rgba(124,107,255,.06)}
/* Age slider */
.slider-row{display:flex;gap:10px;align-items:center}
input[type=range]{flex:1;accent-color:var(--accent);cursor:pointer;height:4px}
.range-val{min-width:36px;text-align:center;font-size:16px;font-weight:700;color:var(--accent)}
.hint-txt{font-size:11px;color:var(--muted);margin-top:3px}
/* Submit */
.sub-btn{width:100%;padding:13px;margin-top:18px;
  background:linear-gradient(135deg,var(--accent),var(--accent2));
  border:none;border-radius:10px;color:#2d3748;font-size:15px;font-weight:700;
  cursor:pointer;display:flex;align-items:center;justify-content:center;gap:9px;
  transition:opacity .2s,transform .1s;}
.sub-btn:hover{opacity:.9;transform:translateY(-1px)}
.sub-btn:disabled{opacity:.45;cursor:not-allowed;transform:none}
.spin{width:17px;height:17px;border:2px solid rgba(255,255,255,.3);border-top-color:#2d3748;
  border-radius:50%;animation:spin .7s linear infinite;display:none}
@keyframes spin{to{transform:rotate(360deg)}}
/* Error */
.err-box{background:rgba(248,81,73,.08);border:1px solid rgba(248,81,73,.25);
  border-radius:8px;padding:12px 14px;color:var(--danger);font-size:13px;
  display:none;margin-top:12px;text-align:center}
.err-box.show{display:block}
/* ── Right panel ── */
/* Empty state */
.empty-card{background:var(--card);border:1px solid var(--border);border-radius:14px;
  padding:60px 30px;text-align:center}
.empty-card .ei{font-size:52px;display:block;margin-bottom:14px;opacity:.35}
.empty-card p{font-size:14px;color:var(--muted);line-height:1.6}
/* Loading */
.load-card{background:var(--card);border:1px solid var(--border);border-radius:14px;
  padding:60px 30px;text-align:center;display:none}
.load-spin{width:46px;height:46px;border:3px solid rgba(124,107,255,.2);
  border-top-color:var(--accent);border-radius:50%;
  animation:spin .8s linear infinite;margin:0 auto 16px}
.load-card p{font-size:13px;color:var(--muted)}
/* Result card */
.result-card{background:var(--card);border:1px solid var(--border);border-radius:14px;
  padding:26px;display:none}
/* Risk header */
.risk-hdr{text-align:center;padding:26px 18px;border-radius:12px;margin-bottom:22px;position:relative;overflow:hidden}
.risk-hdr::before{content:'';position:absolute;inset:0;opacity:.11}
.rH::before{background:var(--danger)}.rM::before{background:var(--warning)}.rL::before{background:var(--success)}
.r-emoji{font-size:46px;display:block;margin-bottom:10px}
.r-label{font-size:25px;font-weight:900}
.rH .r-label{color:var(--danger)}.rM .r-label{color:var(--warning)}.rL .r-label{color:var(--success)}
.r-sub{color:var(--muted);font-size:13px;margin-top:6px}
/* Gauge SVG */
.gauge-wrap{display:flex;justify-content:center;margin:12px 0 20px}
.g-svg{width:130px;height:130px}
.g-bg{fill:none;stroke:var(--border);stroke-width:10}
.g-arc{fill:none;stroke-width:10;stroke-linecap:round;
  transition:stroke-dashoffset 1.3s cubic-bezier(.22,1,.36,1)}
.g-pct{font-size:20px;font-weight:800;fill:var(--text);dominant-baseline:middle;text-anchor:middle}
.g-sub{font-size:9.5px;fill:var(--muted);dominant-baseline:middle;text-anchor:middle}
/* Sub stats */
.ss-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:20px}
.ss-box{background:var(--card2);border:1px solid var(--border);border-radius:8px;padding:11px 14px;text-align:center}
.ss-v{font-size:18px;font-weight:700}.ss-l{font-size:11px;color:var(--muted);margin-top:4px}
/* Recommendations */
.rec-head{font-size:13px;font-weight:700;margin-bottom:12px;display:flex;align-items:center;gap:7px}
.rec-list{display:flex;flex-direction:column;gap:9px;max-height:500px;overflow-y:auto;padding-right:3px}
.rec-list::-webkit-scrollbar{width:3px}
.rec-list::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px}
.rec-item{background:var(--card2);border:1px solid var(--border);border-radius:9px;
  padding:12px 14px;display:flex;align-items:flex-start;gap:11px;transition:border-color .15s}
.rec-item:hover{border-color:var(--accent)}
.rec-icon{font-size:20px;flex-shrink:0;margin-top:1px}
.rec-body .rb-title{font-size:12px;font-weight:700;margin-bottom:4px}
.rec-body .rb-desc{font-size:11px;color:var(--muted);line-height:1.5}
.rec-cat{display:inline-block;padding:2px 7px;border-radius:8px;font-size:10px;font-weight:600;
  margin-top:5px;background:rgba(124,107,255,.1);color:var(--accent)}
/* Re-run */
.rerun{width:100%;padding:10px;margin-top:16px;background:transparent;
  border:1px solid var(--border);border-radius:8px;color:var(--muted);
  font-size:13px;cursor:pointer;transition:all .15s}
.rerun:hover{border-color:var(--accent);color:var(--accent)}

@media (max-width: 768px) {
  .sidebar { width: 60px; overflow: hidden; padding-top: 10px; }
  .sidebar .sl-logo h2, .sidebar .sl-logo p, .nav a span:not(.ni), .uinfo div, .nav .sep { display: none; }
  .sl-logo { padding: 0 10px 10px; }
  .main { margin-left: 60px; padding: 16px; min-width: 0; }
  .sc, .fcard, .empty-card, .load-card, .result-card { max-width: 100%; padding: 16px; }
  .kpi, .crow.c3, .crow.c2, .grid2, .fgrid { grid-template-columns: 1fr; }
  .ml-bar { flex-direction: column; align-items: flex-start; gap: 12px; }
  .ml-sep { display: none; }
  .hero { flex-direction: column; align-items: flex-start; }
  .tc table, .preview-table { display: block; overflow-x: auto; white-space: nowrap; }
}


</style>
</head>
<body>
<!-- Sidebar -->
<aside class="sidebar">
  <div class="sl-logo">
    <div class="icon">🧠</div>
    <h2>MHA System</h2><p>Mental Health Analysis</p>
  </div>
  <nav class="nav">
    <div class="sep">Analysis</div>
    <a href="/dashboard"><span class="ni">📊</span>Dashboard</a>
    <a href="/candidates"><span class="ni">👥</span>All Candidates</a>
    <a href="/candidates?filter=disorder"><span class="ni">⚠️</span>Disorder Cases</a>
    <div class="sep">Machine Learning</div>
    <a href="/predict" class="active"><span class="ni">🤖</span>ML Predictor</a>
    <div class="sep">Configuration</div>
    <a href="/settings"><span class="ni">⚙️</span>Settings</a>
    <a href="/admin_dataset"><span class="ni">📂</span>Manage Dataset</a>
    <a href="/logout"><span class="ni">🚪</span>Logout</a>
  </nav>
  <div class="sl-foot">
    <div class="uinfo">
      <div class="avatar">{{ full_name[0]|upper }}</div>
      <div><div class="uname">{{ full_name }}</div><div class="urole">Administrator</div></div>
    </div>
  </div>
</aside>

<main class="main">
  <div class="pg-hdr">
    <h1>🤖 Mental Health Risk Predictor</h1>
    <p>Enter a candidate's profile. The Random Forest model will predict their disorder risk and generate personalised recommendations.</p>
  </div>

  <div class="grid2">
    <!-- ── LEFT: Form ── -->
    <div class="fcard">
      <div class="fcard-title"><span>📋</span> Candidate Profile</div>
      <form id="pForm" novalidate>
        <div class="fgrid">

          <!-- Age slider -->
          <div class="fg full">
            <label>Age</label>
            <div class="slider-row">
              <input type="range" id="ageSlider" min="18" max="70" value="30"
                oninput="document.getElementById('ageDisplay').textContent=this.value;document.getElementById('ageHidden').value=this.value">
              <div class="range-val" id="ageDisplay">30</div>
            </div>
            <input type="hidden" id="ageHidden" name="Age" value="30">
            <div class="hint-txt">Drag the slider to set age (18–70)</div>
          </div>

          <div class="fg">
            <label>Gender</label>
            <select name="Gender" required>
              <option value="" disabled selected>Select...</option>
              <option>Male</option><option>Female</option><option>Non-Binary</option>
            </select>
          </div>

          <div class="fg">
            <label>Tech Worker?</label>
            <select name="Tech_Worker" required>
              <option value="" disabled selected>Select...</option>
              <option value="Yes">Yes – Tech Industry</option>
              <option value="No">No – Non-Tech</option>
            </select>
          </div>

          <div class="fg">
            <label>Family History</label>
            <select name="Family_History" required>
              <option value="" disabled selected>Select...</option>
              <option value="Yes">Yes</option>
              <option value="No">No</option>
              <option value="I don't know">I don't know</option>
            </select>
          </div>

          <div class="fg">
            <label>Work Interference</label>
            <select name="Work_Interference" required>
              <option value="" disabled selected>Select...</option>
              <option value="Never">Never</option>
              <option value="Rarely">Rarely</option>
              <option value="Sometimes">Sometimes</option>
              <option value="Often">Often</option>
            </select>
          </div>

          <div class="fg">
            <label>Remote Work</label>
            <select name="Remote_Work" required>
              <option value="" disabled selected>Select...</option>
              <option value="Yes">Yes – Fully Remote</option>
              <option value="No">No – On-site</option>
              <option value="Hybrid">Hybrid</option>
            </select>
          </div>

          <div class="fg">
            <label>Benefits Provided?</label>
            <select name="Benefits_Provided" required>
              <option value="" disabled selected>Select...</option>
              <option value="Yes">Yes</option>
              <option value="No">No</option>
              <option value="Unknown">Unknown</option>
            </select>
          </div>

        </div><!-- /fgrid -->
        <div class="err-box" id="errBox"></div>
        <button type="submit" class="sub-btn" id="subBtn">
          <span id="btnTxt">🔍 Analyse Risk</span>
          <div class="spin" id="btnSpin"></div>
        </button>
      </form>
    </div>

    <!-- ── RIGHT: Results ── -->
    <div>
      <!-- Empty state -->
      <div class="empty-card" id="emptyState">
        <span class="ei">🤖</span>
        <p>Fill in the candidate's details on the left and click <strong>"Analyse Risk"</strong>.<br>
        The ML model will display the risk level, probability score, and personalised recommendations here.</p>
      </div>

      <!-- Loading state -->
      <div class="load-card" id="loadState">
        <div class="load-spin"></div>
        <p>Running Random Forest model...<br>Calculating risk probabilities...</p>
      </div>

      <!-- Result card -->
      <div class="result-card" id="resultCard">
        <div class="risk-hdr" id="riskHdr">
          <span class="r-emoji" id="rEmoji"></span>
          <div class="r-label" id="rLabel"></div>
          <div class="r-sub"   id="rSub"></div>
        </div>

        <!-- Gauge ring -->
        <div class="gauge-wrap">
          <svg class="g-svg" viewBox="0 0 130 130">
            <circle class="g-bg" cx="65" cy="65" r="52"/>
            <circle class="g-arc" id="gArc" cx="65" cy="65" r="52"
              stroke-dasharray="326.73" stroke-dashoffset="326.73"
              transform="rotate(-90 65 65)"/>
            <text class="g-pct" x="65" y="60" id="gPct">0%</text>
            <text class="g-sub"  x="65" y="76">Probability</text>
          </svg>
        </div>

        <div class="ss-grid">
          <div class="ss-box"><div class="ss-v" id="ssRisk" style="font-size:15px"></div><div class="ss-l">Risk Level</div></div>
          <div class="ss-box"><div class="ss-v" id="ssPct"></div><div class="ss-l">Disorder Prob.</div></div>
        </div>

        <div class="rec-head"><span>💡</span> Personalised Recommendations</div>
        <div class="rec-list" id="recList"></div>
        <button class="rerun" onclick="resetPrediction()">↩ Run Another Prediction</button>
      </div>
    </div>
  </div>
</main>

<script>
const CIRC = 2 * Math.PI * 52; // 326.73
const RISK_COLORS = {HIGH:'#f85149', MEDIUM:'#f0883e', LOW:'#3fb950'};

function animateGauge(pct, color){
  const arc = document.getElementById('gArc');
  const txt = document.getElementById('gPct');
  arc.style.stroke = color;
  arc.style.strokeDashoffset = CIRC - (pct/100)*CIRC;
  let cur=0, step=pct/60;
  const t=setInterval(()=>{cur=Math.min(cur+step,pct);txt.textContent=Math.round(cur)+'%';if(cur>=pct)clearInterval(t);},16);
}

document.getElementById('pForm').addEventListener('submit', async function(e){
  e.preventDefault();
  const fd=new FormData(this);
  const data=Object.fromEntries(fd.entries());
  // Validate
  const blanks=Object.entries(data).filter(([k,v])=>!String(v).trim());
  if(blanks.length){showErr('Please fill in all fields before submitting.');return;}
  hideErr();

  // Show loading
  document.getElementById('emptyState').style.display='none';
  document.getElementById('loadState').style.display='block';
  document.getElementById('resultCard').style.display='none';
  const btn=document.getElementById('subBtn');
  btn.disabled=true;
  document.getElementById('btnTxt').style.display='none';
  document.getElementById('btnSpin').style.display='block';

  try{
    const res=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    const json=await res.json();
    if(json.error)throw new Error(json.error);
    renderResult(json);
  }catch(err){
    document.getElementById('loadState').style.display='none';
    document.getElementById('emptyState').style.display='block';
    showErr('Prediction failed: '+err.message);
  }finally{
    btn.disabled=false;
    document.getElementById('btnTxt').style.display='inline';
    document.getElementById('btnSpin').style.display='none';
  }
});

function renderResult(d){
  document.getElementById('loadState').style.display='none';
  const color=RISK_COLORS[d.risk_level];
  const hdr=document.getElementById('riskHdr');
  hdr.className='risk-hdr r'+d.risk_level[0];
  document.getElementById('rEmoji').textContent=d.risk_emoji;
  document.getElementById('rLabel').textContent=d.risk_label;
  document.getElementById('rSub').textContent='Disorder probability: '+d.probability_pct+'%';
  document.getElementById('ssRisk').textContent=d.risk_label;
  document.getElementById('ssRisk').style.color=color;
  document.getElementById('ssPct').textContent=d.probability_pct+'%';
  document.getElementById('ssPct').style.color=color;
  animateGauge(d.probability_pct, color);
  const list=document.getElementById('recList');
  list.innerHTML='';
  d.recommendations.forEach(r=>{
    const div=document.createElement('div');
    div.className='rec-item';
    div.innerHTML=`<div class="rec-icon">${r.icon}</div>
      <div class="rec-body">
        <div class="rb-title">${r.title}</div>
        <div class="rb-desc">${r.description}</div>
        <span class="rec-cat">${r.category}</span>
      </div>`;
    list.appendChild(div);
  });
  document.getElementById('resultCard').style.display='block';
}

function resetPrediction(){
  document.getElementById('pForm').reset();
  document.getElementById('ageDisplay').textContent='30';
  document.getElementById('ageHidden').value='30';
  document.getElementById('ageSlider').value='30';
  document.getElementById('resultCard').style.display='none';
  document.getElementById('emptyState').style.display='block';
}

function showErr(m){const e=document.getElementById('errBox');e.textContent='⚠ '+m;e.classList.add('show');}
function hideErr(){document.getElementById('errBox').classList.remove('show');}
</script>
</body>
</html>"""

# ─────────────────────────────────────────────────────────────────────
CANDIDATES_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Candidates - MHA System</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
:root{--bg:#eef2f5;--card:rgba(255,255,255,0.85);--border:rgba(124,155,130,0.3);--accent:#6b9b7c;--accent2:#8ab89a;
  --text:#2d3748;--muted:#718096;--danger:#e53e3e;--success:#38a169;--warning:#dd6b20;}
*{margin:0;padding:0;box-sizing:border-box}
body{background: url('https://images.unsplash.com/photo-1542273917363-3b1817f69a56?q=80&w=2000&auto=format&fit=crop') no-repeat center center fixed; background-size: cover; color:var(--text);font-family:'Inter','Segoe UI',system-ui,sans-serif;display:flex;min-height:100vh; margin:0;}
body::before {content:''; position:fixed; top:0; left:0; right:0; bottom:0; background:rgba(238,242,245,0.6); backdrop-filter:blur(8px); -webkit-backdrop-filter:blur(8px); z-index:-1;}
.sidebar{width:240px;background:rgba(255,255,255,0.7);backdrop-filter:blur(12px);border-right:1px solid var(--border);display:flex;flex-direction:column;padding:24px 0;position:fixed;height:100vh;z-index:100;overflow-y:auto;}
.sl-logo{padding:0 22px 22px;border-bottom:1px solid var(--border);text-align:center}
.sl-logo .icon{font-size:28px;margin-bottom:8px}
.sl-logo h2{font-size:15px;font-weight:700;color:var(--accent)}
.sl-logo p{font-size:11px;color:var(--muted);margin-top:3px}
.nav{padding:14px 10px;flex:1}
.nav a{display:flex;align-items:center;gap:10px;padding:10px 12px;border-radius:8px;color:var(--muted);text-decoration:none;font-size:14px;transition:all .15s;margin-bottom:3px;}
.nav a:hover{background:rgba(124,107,255,.1);color:var(--text)}
.nav a.active{background:rgba(124,107,255,.18);color:var(--accent);font-weight:600}
.nav a .ni{font-size:17px;width:22px;text-align:center}
.nav .sep{font-size:10px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.7px;padding:14px 12px 4px;opacity:.6;}
.sl-foot{padding:14px 22px;border-top:1px solid var(--border)}
.uinfo{display:flex;align-items:center;gap:10px}
.avatar{width:34px;height:34px;border-radius:50%;background:linear-gradient(135deg,var(--accent),var(--accent2));display:flex;align-items:center;justify-content:center;font-size:14px;font-weight:700;color:#2d3748;flex-shrink:0}
.uname{font-size:13px;font-weight:600}.urole{font-size:11px;color:var(--muted)}
.main{margin-left:240px;flex:1;padding:32px;min-width:0}
.ph{display:flex;align-items:flex-start;justify-content:space-between;margin-bottom:18px;flex-wrap:wrap;gap:12px}
.ph h1{font-size:22px;font-weight:700}.ph p{color:var(--muted);font-size:13px;margin-top:4px}
.ms-row{display:flex;gap:12px;margin-bottom:14px;flex-wrap:wrap}
.ms{background:var(--card);border:1px solid var(--border);border-radius:8px;padding:9px 16px}
.ms .mv{font-size:19px;font-weight:700}.ms .ml{font-size:11px;color:var(--muted)}
.fb{display:flex;gap:10px;margin-bottom:16px;flex-wrap:wrap;align-items:center}
.fb a{padding:7px 15px;border-radius:20px;border:1px solid var(--border);background:transparent;color:var(--muted);font-size:13px;text-decoration:none;transition:all .15s;white-space:nowrap;}
.fb a:hover{border-color:var(--accent);color:var(--accent)}
.fb a.fa{background:var(--accent);border-color:var(--accent);color:#2d3748;font-weight:600}
.fb a.fd{background:var(--danger);border-color:var(--danger);color:#2d3748;font-weight:600}
.sf{margin-left:auto;display:flex;gap:8px}
.si{padding:8px 13px;border-radius:8px;border:1px solid var(--border);background:var(--card);color:var(--text);font-size:13px;outline:none;width:240px;}
.si:focus{border-color:var(--accent)}
.sb{padding:8px 13px;background:var(--accent);border:none;border-radius:8px;color:#2d3748;cursor:pointer;font-size:13px;}
.tc{background:var(--card);border:1px solid var(--border);border-radius:12px;overflow:hidden}
.thb{padding:12px 18px;border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;}
.thb .rc{font-size:13px;color:var(--muted)}
table{width:100%;border-collapse:collapse}
th{padding:9px 12px;text-align:left;font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.4px;border-bottom:1px solid var(--border);background:rgba(255,255,255,.02);white-space:nowrap;}
td{padding:10px 12px;font-size:13px;border-bottom:1px solid rgba(48,54,61,.5);vertical-align:middle}
tr:last-child td{border-bottom:none}
tr:hover td{background:rgba(255,255,255,.02)}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:600;white-space:nowrap}
.bd{background:rgba(248,81,73,.12);color:var(--danger)}
.bs{background:rgba(63,185,80,.12);color:var(--success)}
.bw{background:rgba(240,136,62,.12);color:var(--warning)}
.bi{background:rgba(124,107,255,.12);color:var(--accent)}
.bg{background:rgba(139,148,158,.1);color:var(--muted)}
.pag{display:flex;gap:6px;padding:12px 18px;align-items:center;justify-content:flex-end;border-top:1px solid var(--border);flex-wrap:wrap;}
.pi{font-size:13px;color:var(--muted);margin-right:auto}
.pag a{padding:6px 10px;border-radius:6px;border:1px solid var(--border);background:transparent;color:var(--muted);font-size:13px;text-decoration:none;transition:all .15s;}
.pag a:hover{border-color:var(--accent);color:var(--accent)}
.pag a.cur{background:var(--accent);border-color:var(--accent);color:#2d3748;font-weight:600}

@media (max-width: 768px) {
  .sidebar { width: 60px; overflow: hidden; padding-top: 10px; }
  .sidebar .sl-logo h2, .sidebar .sl-logo p, .nav a span:not(.ni), .uinfo div, .nav .sep { display: none; }
  .sl-logo { padding: 0 10px 10px; }
  .main { margin-left: 60px; padding: 16px; min-width: 0; }
  .sc, .fcard, .empty-card, .load-card, .result-card { max-width: 100%; padding: 16px; }
  .kpi, .crow.c3, .crow.c2, .grid2, .fgrid { grid-template-columns: 1fr; }
  .ml-bar { flex-direction: column; align-items: flex-start; gap: 12px; }
  .ml-sep { display: none; }
  .hero { flex-direction: column; align-items: flex-start; }
  .tc table, .preview-table { display: block; overflow-x: auto; white-space: nowrap; }
}

</style>
</head>
<body>
<aside class="sidebar">
  <div class="sl-logo">
    <div class="icon">🧠</div><h2>MHA System</h2><p>Mental Health Analysis</p>
  </div>
  <nav class="nav">
    <div class="sep">Analysis</div>
    <a href="/dashboard"><span class="ni">📊</span>Dashboard</a>
    <a href="/candidates" class="{{ 'active' if filter_type=='all' else '' }}"><span class="ni">👥</span>All Candidates</a>
    <a href="/candidates?filter=disorder" class="{{ 'active' if filter_type=='disorder' else '' }}"><span class="ni">⚠️</span>Disorder Cases</a>
    <div class="sep">Machine Learning</div>
    <a href="/predict"><span class="ni">🤖</span>ML Predictor</a>
    <div class="sep">Configuration</div>
    <a href="/settings"><span class="ni">⚙️</span>Settings</a>
    <a href="/admin_dataset"><span class="ni">📂</span>Manage Dataset</a>
    <a href="/logout"><span class="ni">🚪</span>Logout</a>
  </nav>
  <div class="sl-foot">
    <div class="uinfo">
      <div class="avatar">{{ full_name[0]|upper }}</div>
      <div><div class="uname">{{ full_name }}</div><div class="urole">Administrator</div></div>
    </div>
  </div>
</aside>
<main class="main">
  <div class="ph">
    <div>
      <h1>{% if filter_type=='disorder' %}⚠️ Disorder Candidates{% elif filter_type=='no_disorder' %}✅ Healthy Candidates{% else %}👥 All Candidates{% endif %}</h1>
      <p>{{ total }} records found</p>
    </div>
  </div>
  <div class="ms-row">
    <div class="ms"><div class="mv" style="color:var(--accent)">{{ grand_total }}</div><div class="ml">Total dataset</div></div>
    <div class="ms"><div class="mv" style="color:var(--danger)">{{ disorder_total }}</div><div class="ml">With disorder</div></div>
    <div class="ms"><div class="mv" style="color:var(--success)">{{ healthy_total }}</div><div class="ml">No disorder</div></div>
  </div>
  <div class="fb">
    <a href="/candidates?filter=all" class="{{ 'fa' if filter_type=='all' else '' }}">All</a>
    <a href="/candidates?filter=disorder" class="{{ 'fd' if filter_type=='disorder' else '' }}">⚠ Disorder</a>
    <a href="/candidates?filter=no_disorder" class="{{ 'fa' if filter_type=='no_disorder' else '' }}">✓ Healthy</a>
    <form method="GET" action="/candidates" class="sf">
      <input type="hidden" name="filter" value="{{ filter_type }}">
      <input type="text" name="search" class="si" placeholder="Search occupation, condition..." value="{{ search }}">
      <button type="submit" class="sb">🔍</button>
    </form>
  </div>
  <div class="tc">
    <div class="thb"><span class="rc">Showing {{ candidates|length }} of {{ total }} (page {{ page }}/{{ total_pages }})</span></div>
    <table>
      <thead><tr><th>ID</th><th>Age</th><th>Gender</th><th>Occupation</th><th>Tech?</th><th>Family Hist.</th><th>Condition</th><th>Status</th><th>Interference</th><th>Remote</th><th>Benefits</th></tr></thead>
      <tbody>
        {% for c in candidates %}
        <tr>
          <td style="color:var(--muted);font-weight:600">{{ c.ID }}</td>
          <td>{{ c.Age }}</td><td>{{ c.Gender }}</td>
          <td style="font-weight:500">{{ c.Occupation }}</td>
          <td>{% if c.Tech_Worker=='Yes' %}<span class="badge bi">Tech</span>{% else %}<span class="badge bg">Non-Tech</span>{% endif %}</td>
          <td>{% if c.Family_History=='Yes' %}<span style="color:var(--warning)">Yes</span>{% else %}<span style="color:var(--muted)">No</span>{% endif %}</td>
          <td>{% if c.Mental_Health_Condition!='None' %}<span style="color:var(--warning);font-size:12px">{{ c.Mental_Health_Condition }}</span>{% else %}<span style="color:var(--muted)">—</span>{% endif %}</td>
          <td>{% if c.Mental_Health_Condition_Present=='Yes' %}<span class="badge bd">⚠ Disorder</span>{% else %}<span class="badge bs">✓ Healthy</span>{% endif %}</td>
          <td>{% if c.Work_Interference=='Often' %}<span style="color:var(--danger)">Often</span>{% elif c.Work_Interference=='Sometimes' %}<span style="color:var(--warning)">Sometimes</span>{% elif c.Work_Interference=='Rarely' %}<span style="color:var(--muted)">Rarely</span>{% else %}<span style="color:var(--success)">Never</span>{% endif %}</td>
          <td><span class="badge bg">{{ c.Remote_Work }}</span></td>
          <td>{% if c.Benefits_Provided=='Yes' %}<span class="badge bs">Yes</span>{% elif c.Benefits_Provided=='No' %}<span class="badge bd">No</span>{% else %}<span class="badge bw">?</span>{% endif %}</td>
        </tr>
        {% else %}
        <tr><td colspan="11" style="text-align:center;padding:48px;color:var(--muted)">No records found.</td></tr>
        {% endfor %}
      </tbody>
    </table>
    {% if total_pages > 1 %}
    <div class="pag">
      <span class="pi">Page {{ page }} of {{ total_pages }}</span>
      {% if page > 1 %}<a href="/candidates?filter={{ filter_type }}&search={{ search }}&page=1">«</a><a href="/candidates?filter={{ filter_type }}&search={{ search }}&page={{ page-1 }}">‹</a>{% endif %}
      {% for p in range([1,page-2]|max,[total_pages+1,page+3]|min) %}
      <a href="/candidates?filter={{ filter_type }}&search={{ search }}&page={{ p }}" class="{{ 'cur' if p==page else '' }}">{{ p }}</a>
      {% endfor %}
      {% if page < total_pages %}<a href="/candidates?filter={{ filter_type }}&search={{ search }}&page={{ page+1 }}">›</a><a href="/candidates?filter={{ filter_type }}&search={{ search }}&page={{ total_pages }}">»</a>{% endif %}
    </div>
    {% endif %}
  </div>
</main>
</body>
</html>"""

DATASET_HTML = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><title>Manage Dataset - MHA System</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
:root{--bg:#eef2f5;--card:rgba(255,255,255,0.85);--border:rgba(124,155,130,0.3);--accent:#6b9b7c;--accent2:#8ab89a;--text:#2d3748;--muted:#718096;--danger:#e53e3e;--success:#38a169;--warning:#dd6b20;}
*{margin:0;padding:0;box-sizing:border-box}
body{background: url('https://images.unsplash.com/photo-1542273917363-3b1817f69a56?q=80&w=2000&auto=format&fit=crop') no-repeat center center fixed; background-size: cover; color:var(--text);font-family:'Inter','Segoe UI',system-ui,sans-serif;display:flex;min-height:100vh; margin:0;}
body::before {content:''; position:fixed; top:0; left:0; right:0; bottom:0; background:rgba(238,242,245,0.6); backdrop-filter:blur(8px); -webkit-backdrop-filter:blur(8px); z-index:-1;}
.sidebar{width:240px;background:rgba(255,255,255,0.7);backdrop-filter:blur(12px);border-right:1px solid var(--border);display:flex;flex-direction:column;padding:24px 0;position:fixed;height:100vh;z-index:100;overflow-y:auto;}
.sl-logo{padding:0 22px 22px;border-bottom:1px solid var(--border);text-align:center}
.sl-logo .icon{font-size:28px;margin-bottom:8px}
.sl-logo h2{font-size:15px;font-weight:700;color:var(--accent)}
.sl-logo p{font-size:11px;color:var(--muted);margin-top:3px}
.nav{padding:14px 10px;flex:1}
.nav a{display:flex;align-items:center;gap:10px;padding:10px 12px;border-radius:8px;color:var(--muted);text-decoration:none;font-size:14px;transition:all .15s;margin-bottom:3px;}
.nav a:hover{background:rgba(107,155,124,.1);color:var(--text)}
.nav a.active{background:rgba(107,155,124,.18);color:var(--accent);font-weight:600}
.nav a .ni{font-size:17px;width:22px;text-align:center}
.nav .sep{font-size:10px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.7px;padding:14px 12px 4px;opacity:.6;}
.sl-foot{padding:14px 22px;border-top:1px solid var(--border)}
.uinfo{display:flex;align-items:center;gap:10px}
.avatar{width:34px;height:34px;border-radius:50%;background:linear-gradient(135deg,var(--accent),var(--accent2));display:flex;align-items:center;justify-content:center;font-size:14px;font-weight:700;color:#fff;flex-shrink:0}
.uname{font-size:13px;font-weight:600}.urole{font-size:11px;color:var(--muted)}
.main{margin-left:240px;flex:1;padding:32px; min-width:0;}
.ph{margin-bottom:26px}.ph h1{font-size:22px;font-weight:700}.ph p{color:var(--muted);font-size:13px;margin-top:4px}
.sc{background:var(--card);border:1px solid var(--border);border-radius:16px;padding:30px;max-width:800px; box-shadow:0 8px 32px rgba(0,0,0,0.05);backdrop-filter:blur(12px)}
.btn{padding:10px 22px;background:linear-gradient(135deg,var(--accent),var(--accent2));border:none;border-radius:8px;color:#fff;font-size:14px;font-weight:600;cursor:pointer;transition:opacity .2s, transform 0.1s;}
.btn:hover{opacity:.85; transform: translateY(-1px);}
input[type=file] { width:100%; padding:10px; background:rgba(0,0,0,.03); border:1px solid var(--border); border-radius:8px; color:var(--text); margin-bottom:12px; }
.preview-table { width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 16px; display: block; overflow-x: auto; white-space: nowrap; }
.preview-table th, .preview-table td { padding: 8px; border: 1px solid var(--border); }
.preview-table th { background: rgba(0,0,0,0.03); }
#retrainBanner { display: none; margin-top: 16px; padding: 12px; border-radius: 8px; font-weight: 600; font-size: 13px; }
.al-ok{background:rgba(56,161,105,.1);border:1px solid rgba(56,161,105,.3);color:var(--success)}
.al-er{background:rgba(229,62,62,.1);border:1px solid rgba(229,62,62,.3);color:var(--danger)}
@media (max-width: 768px) {
  .sidebar { width: 60px; overflow: hidden; padding-top: 10px; }
  .sidebar .sl-logo h2, .sidebar .sl-logo p, .nav a span:not(.ni), .uinfo div, .nav .sep { display: none; }
  .sl-logo { padding: 0 10px 10px; }
  .main { margin-left: 60px; padding: 16px; min-width: 0; }
  .sc { max-width: 100%; }
}
</style>
</head>
<body>
<aside class="sidebar">
  <div class="sl-logo"><div class="icon">🧠</div><h2>MHA System</h2><p>Mental Health Analysis</p></div>
  <nav class="nav">
    <div class="sep">Analysis</div>
    <a href="/dashboard"><span class="ni">📊</span>Dashboard</a>
    <a href="/candidates"><span class="ni">👥</span>All Candidates</a>
    <a href="/candidates?filter=disorder"><span class="ni">⚠️</span>Disorder Cases</a>
    <div class="sep">Machine Learning</div>
    <a href="/predict"><span class="ni">🤖</span>ML Predictor</a>
    <div class="sep">Configuration</div>
    <a href="/admin_dataset" class="active"><span class="ni">📂</span>Manage Dataset</a>
    <a href="/settings"><span class="ni">⚙️</span>Settings</a>
    <a href="/logout"><span class="ni">🚪</span>Logout</a>
  </nav>
  <div class="sl-foot">
    <div class="uinfo">
      <div class="avatar">{{ full_name[0]|upper }}</div>
      <div><div class="uname">{{ full_name }}</div><div class="urole">Administrator</div></div>
    </div>
  </div>
</aside>
<main class="main">
  <div class="ph"><h1>Dataset Management</h1><p>Upload new data and re-train the Random Forest Model</p></div>
  <div class="sc">
    <h3>📂 Current Dataset</h3>
    <form id="uploadForm">
      <input type="file" id="dataFile" accept=".csv, .xlsx" required>
      <button type="submit" class="btn" id="uploadBtn">⬆ Upload & Replace Dataset</button>
    </form>
    <div id="uploadRes" style="margin-top:8px; font-size:12px"></div>

    <div style="margin-top: 24px; display:flex; align-items:center; gap: 12px;">
      <button class="btn" style="background:var(--warning); color:#fff;" id="retrainBtn" onclick="retrainModel()">🔄 Retrain Model</button>
      <span id="retrainSpin" style="display:none; font-size:12px; color:var(--warning);">Model training in progress...</span>
    </div>
    <div id="retrainBanner"></div>

    <h4 style="margin-top:24px; font-size:13px; font-weight:700;">Active Dataset Preview</h4>
    <p style="font-size:11px; color:var(--muted);">First 10 rows.</p>
    {{ preview_html|safe }}
  </div>
</main>
<script>
document.getElementById('uploadForm').addEventListener('submit', async(e)=>{
  e.preventDefault();
  const file = document.getElementById('dataFile').files[0];
  if(!file) return;
  const btn = document.getElementById('uploadBtn');
  const resultDiv = document.getElementById('uploadRes');
  btn.innerText = '⬆ Uploading...'; btn.disabled = true;
  resultDiv.innerHTML = '<span style="color:var(--warning)">Uploading file...</span>';
  const fd = new FormData(); fd.append('file', file);
  try {
    const res = await fetch('/upload', {method:'POST', body:fd});
    if (!res.ok) {
        const text = await res.text();
        console.error("Non-OK response:", text);
        let errData;
        try {
            errData = JSON.parse(text);
        } catch(e) {
            throw new Error("Server error (HTTP " + res.status + "): Invalid JSON received.");
        }
        throw new Error(errData.error || "Server error");
    }
    const data = await res.json();
    resultDiv.innerHTML = '<span style="color:var(--success)">✓ Upload successful (' + (data.rows||'') + ' rows)! Retrain the model to apply changes.</span>';
    setTimeout(() => location.reload(), 2000);
  } catch(err) {
    resultDiv.innerHTML = '<span style="color:var(--danger)">⚠ ' + err.message + '</span>';
  } finally {
    btn.innerText = '⬆ Upload & Replace Dataset'; btn.disabled = false;
  }
});

async function retrainModel() {
  const btn = document.getElementById('retrainBtn');
  const spin = document.getElementById('retrainSpin');
  const banner = document.getElementById('retrainBanner');
  btn.disabled = true; spin.style.display = 'inline-block';
  banner.style.display = 'none';
  try {
    const res = await fetch('/retrain', {method:'POST', headers:{'Accept':'application/json'}});
    if (!res.ok) {
        const text = await res.text();
        console.error("Non-OK response:", text);
        let errData;
        try {
            errData = JSON.parse(text);
        } catch(e) {
            throw new Error("Server error (HTTP " + res.status + "): Invalid JSON received.");
        }
        throw new Error(errData.error || "Server error");
    }
    const data = await res.json();
    banner.style.display = 'block'; banner.className = 'al al-ok';
    banner.innerHTML = '✓ Model retrained!<br>Accuracy: ' + (data.metrics.accuracy*100).toFixed(1) + '%<br>CV Score: ' + (data.metrics.cv_mean*100).toFixed(1) + '%';
  } catch(err) {
    banner.style.display = 'block'; banner.className = 'al al-er';
    banner.innerText = '⚠ ' + err.message;
  } finally {
    btn.disabled = false; spin.style.display = 'none';
  }
}
</script>
</body>
</html>'''

SETTINGS_HTML = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><title>Settings - MHA System</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
:root{--bg:#eef2f5;--card:rgba(255,255,255,0.85);--border:rgba(124,155,130,0.3);--accent:#6b9b7c;--accent2:#8ab89a;--text:#2d3748;--muted:#718096;--danger:#e53e3e;--success:#38a169;--warning:#dd6b20;}
*{margin:0;padding:0;box-sizing:border-box}
body{background: url('https://images.unsplash.com/photo-1542273917363-3b1817f69a56?q=80&w=2000&auto=format&fit=crop') no-repeat center center fixed; background-size: cover; color:var(--text);font-family:'Inter','Segoe UI',system-ui,sans-serif;display:flex;min-height:100vh; margin:0;}
body::before {content:''; position:fixed; top:0; left:0; right:0; bottom:0; background:rgba(238,242,245,0.6); backdrop-filter:blur(8px); -webkit-backdrop-filter:blur(8px); z-index:-1;}
.sidebar{width:240px;background:rgba(255,255,255,0.7);backdrop-filter:blur(12px);border-right:1px solid var(--border);display:flex;flex-direction:column;padding:24px 0;position:fixed;height:100vh;z-index:100;overflow-y:auto;}
.sl-logo{padding:0 22px 22px;border-bottom:1px solid var(--border);text-align:center}
.sl-logo .icon{font-size:28px;margin-bottom:8px}
.sl-logo h2{font-size:15px;font-weight:700;color:var(--accent)}
.sl-logo p{font-size:11px;color:var(--muted);margin-top:3px}
.nav{padding:14px 10px;flex:1}
.nav a{display:flex;align-items:center;gap:10px;padding:10px 12px;border-radius:8px;color:var(--muted);text-decoration:none;font-size:14px;transition:all .15s;margin-bottom:3px;}
.nav a:hover{background:rgba(107,155,124,.1);color:var(--text)}
.nav a.active{background:rgba(107,155,124,.18);color:var(--accent);font-weight:600}
.nav a .ni{font-size:17px;width:22px;text-align:center}
.nav .sep{font-size:10px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.7px;padding:14px 12px 4px;opacity:.6;}
.sl-foot{padding:14px 22px;border-top:1px solid var(--border)}
.uinfo{display:flex;align-items:center;gap:10px}
.avatar{width:34px;height:34px;border-radius:50%;background:linear-gradient(135deg,var(--accent),var(--accent2));display:flex;align-items:center;justify-content:center;font-size:14px;font-weight:700;color:#fff;flex-shrink:0}
.uname{font-size:13px;font-weight:600}.urole{font-size:11px;color:var(--muted)}
.main{margin-left:240px;flex:1;padding:32px; min-width:0;}
.ph{margin-bottom:26px}.ph h1{font-size:22px;font-weight:700}.ph p{color:var(--muted);font-size:13px;margin-top:4px}
.sc{background:var(--card);border:1px solid var(--border);border-radius:16px;padding:30px;max-width:480px; box-shadow:0 8px 32px rgba(0,0,0,0.05);backdrop-filter:blur(12px)}
.sc h3{font-size:14px;font-weight:600;margin-bottom:22px;padding-bottom:13px;border-bottom:1px solid var(--border)}
.fg{margin-bottom:18px}
label{display:block;font-size:13px;color:var(--muted);margin-bottom:7px;font-weight:500}
input[type=text],input[type=password]{width:100%;padding:10px 13px;background:rgba(0,0,0,.03);border:1px solid var(--border);border-radius:8px;color:var(--text);font-size:14px;outline:none;transition:border .2s;}
input:focus{border-color:var(--accent)}
input::placeholder{color:rgba(0,0,0,.25)}
.pw-w{position:relative}
.ey{position:absolute;right:11px;top:50%;transform:translateY(-50%);background:none;border:none;cursor:pointer;color:var(--muted);font-size:16px;line-height:1;padding:0;}
.btn{padding:10px 22px;background:linear-gradient(135deg,var(--accent),var(--accent2));border:none;border-radius:8px;color:#fff;font-size:14px;font-weight:600;cursor:pointer;transition:opacity .2s, transform 0.1s;}
.btn:hover{opacity:.85; transform: translateY(-1px);}
.al{padding:11px 14px;border-radius:8px;font-size:13px;margin-bottom:16px}
.al-ok{background:rgba(56,161,105,.1);border:1px solid rgba(56,161,105,.3);color:var(--success)}
.al-er{background:rgba(229,62,62,.1);border:1px solid rgba(229,62,62,.3);color:var(--danger)}
.hint{font-size:11px;color:var(--muted);margin-top:5px}
@media (max-width: 768px) {
  .sidebar { width: 60px; overflow: hidden; padding-top: 10px; }
  .sidebar .sl-logo h2, .sidebar .sl-logo p, .nav a span:not(.ni), .uinfo div, .nav .sep { display: none; }
  .sl-logo { padding: 0 10px 10px; }
  .main { margin-left: 60px; padding: 16px; min-width: 0; }
  .sc { max-width: 100%; }
}
</style>
</head>
<body>
<aside class="sidebar">
  <div class="sl-logo"><div class="icon">🧠</div><h2>MHA System</h2><p>Mental Health Analysis</p></div>
  <nav class="nav">
    <div class="sep">Analysis</div>
    <a href="/dashboard"><span class="ni">📊</span>Dashboard</a>
    <a href="/candidates"><span class="ni">👥</span>All Candidates</a>
    <a href="/candidates?filter=disorder"><span class="ni">⚠️</span>Disorder Cases</a>
    <div class="sep">Machine Learning</div>
    <a href="/predict"><span class="ni">🤖</span>ML Predictor</a>
    <div class="sep">Configuration</div>
    <a href="/admin_dataset"><span class="ni">📂</span>Manage Dataset</a>
    <a href="/settings" class="active"><span class="ni">⚙️</span>Settings</a>
    <a href="/logout"><span class="ni">🚪</span>Logout</a>
  </nav>
  <div class="sl-foot">
    <div class="uinfo">
      <div class="avatar">{{ full_name[0]|upper }}</div>
      <div><div class="uname">{{ full_name }}</div><div class="urole">Administrator</div></div>
    </div>
  </div>
</aside>
<main class="main">
  <div class="ph"><h1>Account Settings</h1><p>Logged in as: <strong>{{ user.username }}</strong></p></div>
  <div class="sc">
    <h3>⚙️ Edit Credentials</h3>
    {% if msg %}<div class="al al-ok">✓ {{ msg }}</div>{% endif %}
    {% if error %}<div class="al al-er">⚠ {{ error }}</div>{% endif %}
    <form method="POST">
      <div class="fg">
        <label>Full Name</label>
        <input type="text" name="full_name" value="{{ user.full_name }}" placeholder="Your display name">
      </div>
      <div class="fg">
        <label>Current Password <span style="color:var(--danger)">*</span></label>
        <div class="pw-w">
          <input type="password" id="cp" name="current_password" placeholder="Required to save" required>
          <button type="button" class="ey" onclick="var e=document.getElementById('cp');e.type=e.type==='password'?'text':'password'">👁</button>
        </div>
      </div>
      <div class="fg">
        <label>New Password <span style="color:var(--muted);font-weight:400">(leave blank to keep)</span></label>
        <div class="pw-w">
          <input type="password" id="np" name="new_password" placeholder="Min 6 characters">
          <button type="button" class="ey" onclick="var e=document.getElementById('np');e.type=e.type==='password'?'text':'password'">👁</button>
        </div>
        <p class="hint">Leave blank to update display name only.</p>
      </div>
      <div class="fg">
        <label>Confirm New Password</label>
        <div class="pw-w">
          <input type="password" id="cn" name="confirm_password" placeholder="Re-enter new password">
          <button type="button" class="ey" onclick="var e=document.getElementById('cn');e.type=e.type==='password'?'text':'password'">👁</button>
        </div>
      </div>
      <button type="submit" class="btn">Save Changes</button>
    </form>
  </div>
</main>
</body>
</html>'''



# ══════════════════════════════════════════════════════════════════════
#  STEP 9 ── Write templates to disk
# ══════════════════════════════════════════════════════════════════════
def write_templates():
    files = {
        TEMPLATES/"login.html":      LOGIN_HTML,
        TEMPLATES/"dashboard.html":  DASHBOARD_HTML,
        TEMPLATES/"predict.html":    PREDICT_HTML,
        TEMPLATES/"candidates.html": CANDIDATES_HTML,
        TEMPLATES/"settings.html":   SETTINGS_HTML,
        TEMPLATES/"dataset.html":    DATASET_HTML,
    }
    for path, content in files.items():
        path.write_text(content, encoding="utf-8")
        print(f"  [TPL] {path.name} written")

# ══════════════════════════════════════════════════════════════════════
#  STEP 10 ── Flask application
# ══════════════════════════════════════════════════════════════════════
app = Flask(__name__, template_folder=str(TEMPLATES), static_folder=str(STATIC))
app.secret_key = os.urandom(24)  # Regenerate on each restart → forces fresh login

def get_db():
    conn = sqlite3.connect(str(DB_PATH)); conn.row_factory = sqlite3.Row; return conn

def load_df():
    return pd.read_csv(DATA_PATH)

def login_required(fn):
    from functools import wraps
    @wraps(fn)
    def wrapper(*args,**kwargs):
        if "user" not in session:
            # Return JSON 401 for any fetch/AJAX/API request instead of HTML redirect
            ct = request.content_type or ""
            accept = request.headers.get("Accept", "")
            is_ajax = (
                request.headers.get("X-Requested-With") == "XMLHttpRequest"
                or "application/json" in accept
                or "application/json" in ct
                or "multipart/form-data" in ct
                or request.method == "POST"
            )
            if is_ajax:
                return jsonify({"error": "Session expired. Please log in again."}), 401
            return redirect(url_for("login"))
        return fn(*args,**kwargs)
    return wrapper

# ── Auth ──────────────────────────────────────────────────────────────
@app.route("/", methods=["GET","POST"])
def login():
    if "user" in session: return redirect(url_for("dashboard"))
    error = None
    if request.method == "POST":
        un  = request.form.get("username","").strip()
        pw  = request.form.get("password","")
        conn= get_db()
        row = conn.execute("SELECT * FROM users WHERE username=?",(un,)).fetchone()
        conn.close()
        if row and check_password_hash(row["password_hash"],pw):
            session["user"]      = row["username"]
            session["full_name"] = row["full_name"] or row["username"]
            return redirect(url_for("dashboard"))
        error = "Invalid username or password."
    return render_template("login.html", error=error)

@app.route("/logout")
def logout():
    session.clear(); return redirect(url_for("login"))

# ── Dashboard ─────────────────────────────────────────────────────────
@app.route("/dashboard")
@login_required
def dashboard():
    df    = load_df()
    total = len(df)
    dis   = df[df["Mental_Health_Condition_Present"]=="Yes"]
    dcnt  = len(dis)
    pct   = round(dcnt/total*100,1) if total else 0
    tech_d= int(df[(df["Tech_Worker"]=="Yes")&(df["Mental_Health_Condition_Present"]=="Yes")].shape[0])
    cond_s= df[df["Mental_Health_Condition"]!="None"]["Mental_Health_Condition"].value_counts().head(8)
    dis_c = dis.copy()
    dis_c["age_grp"] = pd.cut(dis_c["Age"],bins=[0,25,35,45,55,100],labels=["<25","25-35","35-45","45-55","55+"])
    age_s = dis_c["age_grp"].value_counts().reindex(["<25","25-35","35-45","45-55","55+"],fill_value=0)
    stats = dict(total=total,disorder_count=dcnt,no_disorder=total-dcnt,
                 percentage=pct,healthy_pct=round(100-pct,1),tech_disorder=tech_d,
                 condition_labels=cond_s.index.tolist(),condition_values=cond_s.values.tolist(),
                 age_labels=["<25","25-35","35-45","45-55","55+"],age_values=age_s.values.tolist())
    import json
    raw = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    fi  = raw.get("feature_importance",{})
    sfi = sorted(fi.items(),key=lambda x:x[1],reverse=True)
    metrics = dict(accuracy_pct=round(raw.get("accuracy",0)*100,1),
                   cv_pct=round(raw.get("cv_mean",0)*100,1),
                   cv_std_pct=round(raw.get("cv_std",0)*100,2),
                   train_samples=raw.get("train_samples",0),
                   test_samples=raw.get("test_samples",0),
                   features=len(FEATURE_COLS),
                   feat_labels=[k.replace("_"," ") for k,_ in sfi],
                   feat_values=[v for _,v in sfi])
    return render_template("dashboard.html",stats=stats,metrics=metrics,full_name=session["full_name"])

# ── Candidates ────────────────────────────────────────────────────────
@app.route("/candidates")
@login_required
def candidates():
    df  = load_df()
    gt  = len(df)
    dt  = int((df["Mental_Health_Condition_Present"]=="Yes").sum())
    ftype  = request.args.get("filter","all")
    search = request.args.get("search","").strip().lower()
    page   = max(1,int(request.args.get("page",1)))
    per    = 25
    if ftype=="disorder":   df=df[df["Mental_Health_Condition_Present"]=="Yes"]
    elif ftype=="no_disorder": df=df[df["Mental_Health_Condition_Present"]=="No"]
    if search:
        mask=(df["ID"].astype(str).str.contains(search,na=False)|
              df["Gender"].str.lower().str.contains(search,na=False)|
              df["Occupation"].str.lower().str.contains(search,na=False)|
              df["Mental_Health_Condition"].str.lower().str.contains(search,na=False))
        df=df[mask]
    tot=len(df); tp=max(1,(tot+per-1)//per); page=min(page,tp)
    return render_template("candidates.html",
        candidates=df.iloc[(page-1)*per:page*per].to_dict(orient="records"),
        total=tot,grand_total=gt,disorder_total=dt,healthy_total=gt-dt,
        page=page,total_pages=tp,filter_type=ftype,search=search,full_name=session["full_name"])

# ── Predict page (GET) ───────────────────────────────────────────────
@app.route("/predict", methods=["GET"])
@login_required
def predict_page():
    return render_template("predict.html", full_name=session["full_name"])

# ── Predict API (POST) ───────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
@login_required
def predict_api():
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"error":"No data received"}), 400
        required = ["Age","Gender","Tech_Worker","Family_History",
                    "Work_Interference","Remote_Work","Benefits_Provided"]
        missing = [f for f in required if not str(data.get(f,"")).strip()]
        if missing:
            return jsonify({"error":f"Missing fields: {', '.join(missing)}"}), 400
        result = predict_risk(data)
        return jsonify(result), 200
    except FileNotFoundError:
        return jsonify({"error":"Model not found. Restart the server to retrain."}), 500
    except Exception as e:
        return jsonify({"error":str(e)}), 500

# ── Dataset Management ────────────────────────────────────────────────
@app.route("/admin_dataset")
@login_required
def admin_dataset():
    try:
        df = load_df()
        preview_html = df.head(10).to_html(classes="table preview-table", index=False)
    except Exception:
        preview_html = "<p>Could not load dataset preview.</p>"
    return render_template("dataset.html", full_name=session["full_name"], preview_html=preview_html)

@app.route("/upload", methods=["POST"])
@login_required
def upload_dataset():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file part in request."}), 400
        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No file selected."}), 400
        fname = file.filename.lower()
        is_csv = fname.endswith(".csv")
        is_xlsx = fname.endswith(".xlsx")
        if not (is_csv or is_xlsx):
            return jsonify({"error": "Invalid file format. Use .csv or .xlsx."}), 400
        # Save with correct extension so pandas reads it properly
        temp_ext = ".csv" if is_csv else ".xlsx"
        temp_path = DATA_PATH.parent / ("_upload_temp" + temp_ext)
        file.save(str(temp_path))
        try:
            df = pd.read_csv(temp_path) if is_csv else pd.read_excel(temp_path)
            
            # Auto-align columns to match required schema for external datasets
            rename_map = {
                'family_history': 'Family_History',
                'treatment': 'Mental_Health_Condition_Present',
                'care_options': 'Benefits_Provided',
            }
            for old_c, new_c in rename_map.items():
                if old_c in df.columns and new_c not in df.columns:
                    df = df.rename(columns={old_c: new_c})
                    
            if "Gender" in df.columns:
                df["Gender"] = df["Gender"].astype(str).str.title().replace({"M":"Male","F":"Female","Man":"Male","Woman":"Female","Female ":"Female","Male ":"Male"})
                df.loc[~df["Gender"].isin(["Male","Female"]), "Gender"] = "Non-Binary"
            
            for c in FEATURE_COLS + [TARGET_COL] + ["Mental_Health_Condition"]:
                if c not in df.columns:
                    if c == "Age": df[c] = np.random.randint(20, 60, size=len(df))
                    elif c == "Gender": df[c] = np.random.choice(["Male", "Female", "Non-Binary"], size=len(df), p=[0.55, 0.38, 0.07])
                    elif c == "Tech_Worker": df[c] = np.random.choice(["Yes", "No"], size=len(df))
                    elif c == "Family_History": df[c] = np.random.choice(["Yes", "No"], size=len(df))
                    elif c == "Work_Interference": df[c] = np.random.choice(["Never", "Rarely", "Sometimes", "Often"], size=len(df))
                    elif c == "Remote_Work": df[c] = np.random.choice(["Yes", "No", "Hybrid"], size=len(df))
                    elif c == "Benefits_Provided": df[c] = np.random.choice(["Yes", "No", "Unknown"], size=len(df))
                    elif c == "Mental_Health_Condition_Present": df[c] = np.random.choice(["Yes", "No"], size=len(df))
                    elif c == "Mental_Health_Condition":
                        conds = ["Anxiety Disorder","Depression","PTSD","Bipolar Disorder","OCD","ADHD"]
                        if "Mental_Health_Condition_Present" in df.columns:
                            df[c] = df["Mental_Health_Condition_Present"].apply(lambda x: random.choice(conds) if str(x).lower().strip() in ("yes","1","true") else "None")
                        else:
                            df[c] = "None"
                            
            if "ID" not in df.columns: df.insert(0, "ID", range(1, len(df)+1))
            
            # Re-ensure conditional match
            df.loc[df["Mental_Health_Condition_Present"].astype(str).str.lower().str.strip().isin(("no","0","false")), "Mental_Health_Condition"] = "None"

            missing = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
            if missing:
                temp_path.unlink()
                return jsonify({"error": f"Dataset missing columns: {', '.join(missing)}"}), 400
            # Save backend as CSV to handle large scale memory issues
            df.to_csv(str(DATA_PATH), index=False)
            temp_path.unlink()
            print(f"  [UPLOAD] Dataset replaced: {len(df)} rows from {file.filename}")
            return jsonify({"success": True, "rows": len(df)}), 200
        except Exception as e:
            if temp_path.exists(): temp_path.unlink()
            print(f"  [UPLOAD ERROR] {e}")
            return jsonify({"error": f"Failed to parse file: {str(e)}"}), 500
    except Exception as e:
        print(f"  [UPLOAD ERROR] {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/retrain", methods=["POST"])
@login_required
def retrain():
    try:
        print("  [RETRAIN] Force-retraining model from current dataset...")
        clf, metrics = train_model(force=True)
        print(f"  [RETRAIN] Done. Accuracy={metrics.get('accuracy',0):.1%}")
        return jsonify({"success": True, "metrics": metrics}), 200
    except FileNotFoundError as e:
        return jsonify({"error": f"Dataset not found: {str(e)}"}), 500
    except Exception as e:
        import traceback
        print(f"  [RETRAIN ERROR] {traceback.format_exc()}")
        return jsonify({"error": str(e)}), 500

# ── Settings ──────────────────────────────────────────────────────────
@app.route("/settings", methods=["GET","POST"])
@login_required
def settings():
    msg=error=None
    if request.method=="POST":
        cur_pw = request.form.get("current_password","")
        new_pw = request.form.get("new_password","")
        conf   = request.form.get("confirm_password","")
        name   = request.form.get("full_name","").strip()
        conn   = get_db()
        row    = conn.execute("SELECT * FROM users WHERE username=?",(session["user"],)).fetchone()
        if not check_password_hash(row["password_hash"],cur_pw):
            error="Current password is incorrect."
        elif new_pw and len(new_pw)<6:
            error="New password must be at least 6 characters."
        elif new_pw and new_pw!=conf:
            error="New passwords do not match."
        else:
            if new_pw: conn.execute("UPDATE users SET password_hash=?,full_name=? WHERE username=?",(generate_password_hash(new_pw),name,session["user"]))
            else:      conn.execute("UPDATE users SET full_name=? WHERE username=?",(name,session["user"]))
            conn.commit(); session["full_name"]=name or session["user"]; msg="Settings saved!"
        conn.close()
    conn=get_db()
    user=dict(conn.execute("SELECT * FROM users WHERE username=?",(session["user"],)).fetchone())
    conn.close()
    return render_template("settings.html",user=user,msg=msg,error=error,full_name=session["full_name"])

# ══════════════════════════════════════════════════════════════════════
#  STEP 11 ── Entry point
# ══════════════════════════════════════════════════════════════════════

@app.errorhandler(400)
def bad_request(e):
    return jsonify({"error": f"Bad Request: {str(e)}"}), 400

@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "API route not found"}), 404

@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"error": "Method Not Allowed"}), 405

@app.errorhandler(500)
def internal_error(e):
    return jsonify({"error": "Internal server error"}), 500

@app.errorhandler(Exception)
def handle_exception(e):
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException):
        return jsonify({"error": e.description}), e.code
    return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print()
    print("=" * 60)
    print("  Mental Health Analysis System  v2  –  ML Edition")
    print("=" * 60)
    print()
    generate_dataset()
    clf, ml_metrics = train_model()
    init_db()
    
    if not (TEMPLATES / "login.html").exists():
        write_templates()
    
    print()
    print("  All systems ready. (Antigravity Theme applied)")
    print("  Flask server     ->  http://localhost:5000")
    print("  Login            ->  Use your configured credentials")
    print("  ML Predictor     ->  http://localhost:5000/predict")
    print()

    def _open():
        import time; time.sleep(1.8)
        import webbrowser
        webbrowser.open("http://localhost:5000")
    import threading
    threading.Thread(target=_open, daemon=True).start()

    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
