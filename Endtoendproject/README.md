# 🔮 ChurnGuard AI — Customer Churn Analytics & Prediction Portal

A **production-ready, full-stack machine learning web application** that predicts whether a telecom customer is likely to churn, provides business analytics, and suggests personalized retention strategies.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🤖 **AI Prediction Engine** | Real-time churn predictions using 4 trained ML models with probability scores and risk levels |
| 📊 **Analytics Dashboard** | 7+ interactive Plotly charts — KPIs, churn distribution, contract analysis, revenue trends |
| 🔍 **Customer Search** | Look up any customer by ID with live ML prediction analysis alongside historical data |
| 📈 **Deep Analytics** | Correlation heatmaps, customer segmentation, feature importance, model comparison charts |
| 💡 **Retention Recommendations** | AI-powered, personalized retention strategies for at-risk customers |
| 📄 **Reports & Exports** | Download PDF reports or export full prediction history to CSV |
| 🔒 **Secure Authentication** | Role-based access control, session management, password hashing |
| 🌙 **Dark / Light Mode** | Persistent theme toggle with beautiful glassmorphism design |
| 🛡️ **Admin Panel** | Model diagnostics, database statistics, one-click model retraining |

---

## 🏗️ Project Structure

```
Endtoendproject/
├── app.py               # Flask application — routes, DB models, auth
├── config.py            # App configuration (dev/prod)
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── ml/
│   ├── __init__.py
│   ├── train.py         # ML training pipeline (4 models + selection)
│   └── predictor.py     # Inference helper — loads saved model and predicts
├── templates/
│   ├── base.html        # Shared layout (navbar, flash, footer)
│   ├── index.html       # Landing page with hero and feature showcase
│   ├── login.html       # Login page
│   ├── register.html    # Registration with password strength meter
│   ├── dashboard.html   # KPI cards + 7 interactive Plotly charts
│   ├── predict.html     # 19-feature churn prediction form + result card
│   ├── search.html      # Customer lookup + live ML prediction
│   ├── analytics.html   # Deep analytics — heatmap, segmentation, etc.
│   ├── retention.html   # Personalized retention recommendations
│   ├── reports.html     # Prediction history table + CSV/PDF export
│   └── admin.html       # Admin panel — model metrics + retrain button
├── static/
│   ├── css/custom.css   # Design system — glassmorphism, dark mode, animations
│   └── js/main.js       # Theme manager, toast, loader, Plotly helpers
├── data/
│   └── telco_churn.csv  # Synthetic dataset (auto-generated on first run)
├── models/
│   ├── best_model.joblib
│   ├── scaler.joblib
│   ├── label_encoders.joblib
│   └── model_meta.json
└── database/
    └── churn.db         # SQLite database (auto-created)
```

---

## 🚀 Quick Start

### 1. Clone / Open the project

```bash
cd Endtoendproject
```

### 2. Install dependencies

```bash
pip install Flask Flask-Login Flask-SQLAlchemy Werkzeug SQLAlchemy plotly reportlab python-dotenv gunicorn scikit-learn pandas numpy joblib
```

> **Note:** On Python 3.12+, if scikit-learn fails to build from source, install via conda:
> ```bash
> conda install scikit-learn pandas numpy joblib
> ```

### 3. Train the machine learning model

```bash
python ml/train.py
```

This will:
- Auto-generate a realistic 7,043-row synthetic Telco dataset
- Train 4 classifiers (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting)
- Select the best model by F1-score
- Save artifacts to `models/`

### 4. Launch the application

```bash
python app.py
```

Open your browser at **http://127.0.0.1:5000**

### 5. First-time setup

- Navigate to `/register` and create an account
- **The first registered user automatically becomes Admin**
- Log in and explore the portal!

> **Tip:** The app auto-trains the model on first launch if `models/best_model.joblib` is missing.

---

## 🧠 Machine Learning Pipeline

| Model | Notes |
|---|---|
| Logistic Regression | Fast, interpretable baseline |
| Decision Tree | Rule-based with clear splits |
| Random Forest | Ensemble for robust predictions |
| Gradient Boosting | High-accuracy boosted ensemble |

**Best model** is automatically selected by **F1-score** and saved via `joblib`.

**Features used (19 total):**
- Demographics: Gender, Senior Citizen, Partner, Dependents, Tenure
- Services: Phone, Multiple Lines, Internet, Security, Backup, Device Protection, Tech Support, Streaming TV, Streaming Movies
- Account: Contract Type, Paperless Billing, Payment Method, Monthly Charges, Total Charges

---

## 📄 API Endpoints

| Route | Method | Auth | Description |
|---|---|---|---|
| `/` | GET | Public | Landing page |
| `/login` | GET/POST | Public | User login |
| `/register` | GET/POST | Public | User registration |
| `/logout` | GET | User | Logout |
| `/dashboard` | GET | User | KPI dashboard |
| `/predict` | GET/POST | User | Churn prediction form |
| `/search` | GET | User | Customer lookup with live ML |
| `/analytics` | GET | User | Deep analytics charts |
| `/retention` | GET | User | Retention recommendations |
| `/reports` | GET | User | Prediction history + export |
| `/export/csv` | GET | User | Download predictions as CSV |
| `/export/pdf/<id>` | GET | User | Download prediction PDF |
| `/admin` | GET | Admin | Admin panel |
| `/admin/retrain` | POST | Admin | Re-train ML models on-demand |
| `/api/predict` | POST | User | JSON API for churn prediction |

---

## 🌐 Deployment

### Render / Railway

1. Set environment variable `SECRET_KEY` to a strong random string
2. Use `gunicorn` as WSGI server:
   ```bash
   gunicorn app:app --bind 0.0.0.0:$PORT
   ```
3. Ensure `requirements.txt` lists all packages
4. Set `FLASK_ENV=production`

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `SECRET_KEY` | dev key | Flask session secret (change in production!) |

---

## 🎨 Design System

- **Framework:** Bootstrap 5 + Vanilla CSS
- **Fonts:** Inter (body) + Plus Jakarta Sans (headings)
- **Icons:** Bootstrap Icons
- **Charts:** Plotly.js
- **Themes:** Dark mode (`data-theme="dark"`) and Light mode with CSS variables
- **Effects:** Glassmorphism cards, smooth animations, gradient accents

---

## 🔒 Security Notes

- Passwords hashed with `werkzeug.security.generate_password_hash`
- Sessions managed with Flask-Login
- Role-based access: `admin_required` decorator protects admin routes
- SQLite used for development; swap to PostgreSQL for production

---

## 📸 Pages Overview

1. **Home** — Hero banner, features grid, ML model showcase, CTA
2. **Dashboard** — 6 KPI cards + 7 interactive Plotly charts
3. **Predict** — 19-feature form with live gauge, risk badge, and confidence score
4. **Search** — Customer profile with live ML prediction analysis panel
5. **Analytics** — Heatmap, segmentation scatter, revenue trend, model comparison
6. **Retention** — Personalized action plan with business impact forecast
7. **Reports** — Paginated prediction history + CSV/PDF export
8. **Admin** — Model metrics, feature importance, DB stats, retrain button

---

*Built with Flask, Scikit-learn, Plotly, and Bootstrap 5*
