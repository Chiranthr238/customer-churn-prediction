"""
Customer Churn Analytics & Prediction Portal
============================================
Flask application — routes, database models, and auth.
"""

import json
import csv
import io
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, session, jsonify, make_response, abort
)
from flask_sqlalchemy import SQLAlchemy
from flask_login import (
    LoginManager, UserMixin, login_user, logout_user,
    login_required, current_user
)
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
import plotly
import plotly.express as px
import plotly.graph_objects as go

from config import config

# ── App setup ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config.from_object(config["development"])
app.jinja_env.filters['json_loads'] = json.loads

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message = "Please log in to access this page."
login_manager.login_message_category = "warning"

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "telco_churn.csv"


# ── Database models ────────────────────────────────────────────────────────────
class User(UserMixin, db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(20), default="user")
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    predictions = db.relationship("Prediction", backref="user", lazy=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class Customer(db.Model):
    __tablename__ = "customers"
    id = db.Column(db.Integer, primary_key=True)
    customer_id = db.Column(db.String(20), unique=True, nullable=False)
    gender = db.Column(db.String(10))
    senior_citizen = db.Column(db.Integer)
    partner = db.Column(db.String(5))
    dependents = db.Column(db.String(5))
    tenure = db.Column(db.Integer)
    phone_service = db.Column(db.String(5))
    multiple_lines = db.Column(db.String(5))
    internet_service = db.Column(db.String(20))
    online_security = db.Column(db.String(5))
    online_backup = db.Column(db.String(5))
    device_protection = db.Column(db.String(5))
    tech_support = db.Column(db.String(5))
    streaming_tv = db.Column(db.String(5))
    streaming_movies = db.Column(db.String(5))
    contract = db.Column(db.String(30))
    paperless_billing = db.Column(db.String(5))
    payment_method = db.Column(db.String(40))
    monthly_charges = db.Column(db.Float)
    total_charges = db.Column(db.Float)
    churn = db.Column(db.String(5))


class Prediction(db.Model):
    __tablename__ = "predictions"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    customer_id = db.Column(db.String(20), nullable=True)
    features_json = db.Column(db.Text, nullable=False)
    prediction = db.Column(db.String(5))
    probability = db.Column(db.Float)
    risk_level = db.Column(db.String(10))
    confidence = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# ── Admin guard ────────────────────────────────────────────────────────────────
def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not current_user.is_authenticated or current_user.role != "admin":
            abort(403)
        return f(*args, **kwargs)
    return decorated


# ── Helpers ────────────────────────────────────────────────────────────────────
def _df():
    """Load the telco dataset as DataFrame."""
    if DATA_CSV.exists():
        return pd.read_csv(DATA_CSV)
    return pd.DataFrame()


def _plotly_json(fig):
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


def _get_kpis(df):
    if df.empty:
        return {}
    total = len(df)
    churned = int((df["Churn"] == "Yes").sum())
    active = total - churned
    churn_rate = round(churned / total * 100, 2)
    avg_charges = round(df["MonthlyCharges"].mean(), 2)
    avg_tenure = round(df["tenure"].mean(), 1)
    return {
        "total_customers": total,
        "active_customers": active,
        "churned_customers": churned,
        "churn_rate": churn_rate,
        "avg_monthly_charges": avg_charges,
        "avg_tenure": avg_tenure,
    }


# ── Chart builders ─────────────────────────────────────────────────────────────
COLORS = {
    "primary": "#6366f1",
    "success": "#10b981",
    "danger": "#ef4444",
    "warning": "#f59e0b",
    "info": "#3b82f6",
    "purple": "#8b5cf6",
    "pink": "#ec4899",
    "teal": "#14b8a6",
}

CHART_PALETTE = ["#6366f1", "#10b981", "#f59e0b", "#ef4444", "#3b82f6", "#8b5cf6", "#ec4899"]

LAYOUT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", size=12, color="#94a3b8"),
    margin=dict(l=20, r=20, t=40, b=20),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)


def chart_churn_dist(df):
    counts = df["Churn"].value_counts().reset_index()
    counts.columns = ["Churn", "Count"]
    fig = px.pie(
        counts, names="Churn", values="Count",
        color_discrete_sequence=[COLORS["success"], COLORS["danger"]],
        hole=0.55, title="Churn Distribution"
    )
    fig.update_layout(**LAYOUT_BASE)
    return _plotly_json(fig)


def chart_contract(df):
    ct = df.groupby(["Contract", "Churn"]).size().reset_index(name="Count")
    fig = px.bar(
        ct, x="Contract", y="Count", color="Churn", barmode="group",
        color_discrete_sequence=[COLORS["success"], COLORS["danger"]],
        title="Churn by Contract Type"
    )
    fig.update_layout(**LAYOUT_BASE)
    return _plotly_json(fig)


def chart_internet(df):
    ct = df.groupby(["InternetService", "Churn"]).size().reset_index(name="Count")
    fig = px.bar(
        ct, x="InternetService", y="Count", color="Churn", barmode="group",
        color_discrete_sequence=[COLORS["success"], COLORS["danger"]],
        title="Churn by Internet Service"
    )
    fig.update_layout(**LAYOUT_BASE)
    return _plotly_json(fig)


def chart_payment(df):
    ct = df.groupby(["PaymentMethod", "Churn"]).size().reset_index(name="Count")
    fig = px.bar(
        ct, x="Count", y="PaymentMethod", color="Churn",
        orientation="h", barmode="group",
        color_discrete_sequence=[COLORS["success"], COLORS["danger"]],
        title="Churn by Payment Method"
    )
    fig.update_layout(**LAYOUT_BASE)
    return _plotly_json(fig)


def chart_monthly_charges(df):
    fig = px.histogram(
        df, x="MonthlyCharges", color="Churn", nbins=40,
        color_discrete_sequence=[COLORS["success"], COLORS["danger"]],
        title="Monthly Charges Distribution", opacity=0.75, barmode="overlay"
    )
    fig.update_layout(**LAYOUT_BASE)
    return _plotly_json(fig)


def chart_tenure(df):
    fig = px.histogram(
        df, x="tenure", color="Churn", nbins=36,
        color_discrete_sequence=[COLORS["success"], COLORS["danger"]],
        title="Tenure Distribution", opacity=0.75, barmode="overlay"
    )
    fig.update_layout(**LAYOUT_BASE)
    return _plotly_json(fig)


def chart_demographics(df):
    ct = df.groupby(["gender", "Churn"]).size().reset_index(name="Count")
    fig = px.bar(
        ct, x="gender", y="Count", color="Churn", barmode="group",
        color_discrete_sequence=[COLORS["primary"], COLORS["pink"]],
        title="Customer Demographics"
    )
    fig.update_layout(**LAYOUT_BASE)
    return _plotly_json(fig)


# Analytics charts
def chart_heatmap(df):
    num_df = df[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]].copy()
    num_df["Churn"] = (df["Churn"] == "Yes").astype(int)
    corr = num_df.corr()
    fig = go.Figure(data=go.Heatmap(
        z=corr.values, x=corr.columns.tolist(), y=corr.index.tolist(),
        colorscale="RdBu", zmid=0,
        text=corr.round(2).values, texttemplate="%{text}",
    ))
    fig.update_layout(title="Correlation Heatmap", **LAYOUT_BASE)
    return _plotly_json(fig)


def chart_revenue_trend(df):
    df2 = df.copy()
    df2["tenure_bin"] = pd.cut(df2["tenure"], bins=6)
    rev = df2.groupby("tenure_bin", observed=True)["MonthlyCharges"].mean().reset_index()
    rev["tenure_bin"] = rev["tenure_bin"].astype(str)
    fig = px.line(
        rev, x="tenure_bin", y="MonthlyCharges",
        title="Avg Monthly Revenue by Tenure Segment",
        markers=True, color_discrete_sequence=[COLORS["primary"]]
    )
    fig.update_layout(**LAYOUT_BASE)
    return _plotly_json(fig)


def chart_segmentation(df):
    sample = df.sample(min(500, len(df)), random_state=42)
    fig = px.scatter(
        sample, x="tenure", y="MonthlyCharges", color="Churn",
        color_discrete_sequence=[COLORS["success"], COLORS["danger"]],
        title="Customer Segmentation", opacity=0.7,
        size_max=10,
    )
    fig.update_layout(**LAYOUT_BASE)
    return _plotly_json(fig)


def chart_feature_importance():
    meta_path = ROOT / "models" / "model_meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    fi = meta.get("feature_importance", {})
    if not fi:
        return None
    items = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:12]
    names, vals = zip(*items)
    fig = go.Figure(go.Bar(
        x=list(vals), y=list(names), orientation="h",
        marker_color=COLORS["primary"]
    ))
    fig.update_layout(title="Feature Importance", **LAYOUT_BASE, yaxis=dict(autorange="reversed"))
    return _plotly_json(fig)


def chart_churn_by_senior(df):
    ct = df.groupby(["SeniorCitizen", "Churn"]).size().reset_index(name="Count")
    ct["SeniorCitizen"] = ct["SeniorCitizen"].map({0: "Non-Senior", 1: "Senior"})
    fig = px.bar(
        ct, x="SeniorCitizen", y="Count", color="Churn", barmode="group",
        color_discrete_sequence=[COLORS["success"], COLORS["danger"]],
        title="Churn by Senior Citizen Status"
    )
    fig.update_layout(**LAYOUT_BASE)
    return _plotly_json(fig)


def chart_model_comparison():
    meta_path = ROOT / "models" / "model_meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    results = meta.get("all_model_results", {})
    if not results:
        return None
    names = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    fig = go.Figure()
    colors = list(CHART_PALETTE)
    for i, metric in enumerate(metrics):
        fig.add_trace(go.Bar(
            name=metric.upper(),
            x=names,
            y=[results[n][metric] for n in names],
            marker_color=colors[i % len(colors)]
        ))
    fig.update_layout(barmode="group", title="Model Comparison", **LAYOUT_BASE)
    return _plotly_json(fig)


# ── Auth routes ────────────────────────────────────────────────────────────────
@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password):
            login_user(user, remember=request.form.get("remember"))
            flash(f"Welcome back, {user.username}!", "success")
            next_page = request.args.get("next")
            return redirect(next_page or url_for("dashboard"))
        flash("Invalid username or password.", "danger")
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if password != confirm:
            flash("Passwords do not match.", "danger")
        elif User.query.filter_by(username=username).first():
            flash("Username already taken.", "danger")
        elif User.query.filter_by(email=email).first():
            flash("Email already registered.", "danger")
        else:
            # First registered user becomes admin
            role = "admin" if User.query.count() == 0 else "user"
            user = User(username=username, email=email, role=role)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
            flash("Account created! Please log in.", "success")
            return redirect(url_for("login"))
    return render_template("register.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("index"))


# ── Main routes ────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/dashboard")
@login_required
def dashboard():
    df = _df()
    kpis = _get_kpis(df)
    charts = {}
    if not df.empty:
        charts["churn_dist"] = chart_churn_dist(df)
        charts["contract"] = chart_contract(df)
        charts["internet"] = chart_internet(df)
        charts["payment"] = chart_payment(df)
        charts["monthly_charges"] = chart_monthly_charges(df)
        charts["tenure"] = chart_tenure(df)
        charts["demographics"] = chart_demographics(df)
    return render_template("dashboard.html", kpis=kpis, charts=charts)


@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    result = None
    form_data = {}
    if request.method == "POST":
        form_data = {
            "gender": request.form.get("gender"),
            "SeniorCitizen": int(request.form.get("senior_citizen", 0)),
            "Partner": request.form.get("partner"),
            "Dependents": request.form.get("dependents"),
            "tenure": int(request.form.get("tenure", 0)),
            "PhoneService": request.form.get("phone_service"),
            "MultipleLines": request.form.get("multiple_lines"),
            "InternetService": request.form.get("internet_service"),
            "OnlineSecurity": request.form.get("online_security"),
            "OnlineBackup": request.form.get("online_backup"),
            "DeviceProtection": request.form.get("device_protection"),
            "TechSupport": request.form.get("tech_support"),
            "StreamingTV": request.form.get("streaming_tv"),
            "StreamingMovies": request.form.get("streaming_movies"),
            "Contract": request.form.get("contract"),
            "PaperlessBilling": request.form.get("paperless_billing"),
            "PaymentMethod": request.form.get("payment_method"),
            "MonthlyCharges": float(request.form.get("monthly_charges", 0)),
            "TotalCharges": float(request.form.get("total_charges", 0)),
        }
        try:
            from ml.predictor import predict as ml_predict
            result = ml_predict(form_data)

            # Save to DB
            pred_rec = Prediction(
                user_id=current_user.id,
                customer_id=request.form.get("customer_id") or None,
                features_json=json.dumps(form_data),
                prediction=result["prediction"],
                probability=result["probability"],
                risk_level=result["risk_level"],
                confidence=result["confidence"],
            )
            db.session.add(pred_rec)
            db.session.commit()
        except Exception as e:
            flash(f"Prediction error: {e}. Please train the model first.", "danger")
    return render_template("predict.html", result=result, form_data=form_data)


@app.route("/search")
@login_required
def search():
    query = request.args.get("q", "").strip()
    customer = None
    predictions = []
    prediction_result = None
    if query:
        customer = Customer.query.filter(
            Customer.customer_id.ilike(f"%{query}%")
        ).first()
        if customer:
            predictions = Prediction.query.filter_by(
                customer_id=customer.customer_id
            ).order_by(Prediction.created_at.desc()).limit(10).all()
            
            # Predict customer churn on-the-fly
            try:
                from ml.predictor import predict as ml_predict
                feat_dict = {
                    "gender": customer.gender,
                    "SeniorCitizen": customer.senior_citizen,
                    "Partner": customer.partner,
                    "Dependents": customer.dependents,
                    "tenure": customer.tenure,
                    "PhoneService": customer.phone_service,
                    "MultipleLines": customer.multiple_lines,
                    "InternetService": customer.internet_service,
                    "OnlineSecurity": customer.online_security,
                    "OnlineBackup": customer.online_backup,
                    "DeviceProtection": customer.device_protection,
                    "TechSupport": customer.tech_support,
                    "StreamingTV": customer.streaming_tv,
                    "StreamingMovies": customer.streaming_movies,
                    "Contract": customer.contract,
                    "PaperlessBilling": customer.paperless_billing,
                    "PaymentMethod": customer.payment_method,
                    "MonthlyCharges": customer.monthly_charges,
                    "TotalCharges": customer.total_charges,
                }
                prediction_result = ml_predict(feat_dict)
            except Exception as e:
                app.logger.warning(f"On-the-fly prediction failed for customer {customer.customer_id}: {e}")

    return render_template(
        "search.html",
        query=query,
        customer=customer,
        predictions=predictions,
        prediction_result=prediction_result
    )


@app.route("/analytics")
@login_required
def analytics():
    df = _df()
    charts = {}
    if not df.empty:
        charts["heatmap"] = chart_heatmap(df)
        charts["revenue_trend"] = chart_revenue_trend(df)
        charts["segmentation"] = chart_segmentation(df)
        charts["contract"] = chart_contract(df)
        charts["internet"] = chart_internet(df)
        charts["payment"] = chart_payment(df)
        charts["senior"] = chart_churn_by_senior(df)
        charts["model_comparison"] = chart_model_comparison()
        charts["feature_importance"] = chart_feature_importance()
    return render_template("analytics.html", charts=charts)


@app.route("/retention")
@login_required
def retention():
    # Get last prediction from session/DB for the current user
    last_pred = Prediction.query.filter_by(user_id=current_user.id)\
        .order_by(Prediction.created_at.desc()).first()
    recommendations = []
    if last_pred:
        features = json.loads(last_pred.features_json)
        risk = last_pred.risk_level

        if risk in ("Medium", "High"):
            if features.get("Contract") == "Month-to-month":
                recommendations.append({
                    "icon": "📋",
                    "title": "Upgrade to Annual Contract",
                    "desc": "Offer a 15% discount for switching to a 1-year or 2-year contract.",
                    "priority": "High",
                    "color": "danger"
                })
            if features.get("TechSupport") == "No":
                recommendations.append({
                    "icon": "🛠️",
                    "title": "Free Premium Tech Support",
                    "desc": "Provide 3 months of free premium technical support to improve satisfaction.",
                    "priority": "High",
                    "color": "danger"
                })
            if features.get("OnlineSecurity") == "No":
                recommendations.append({
                    "icon": "🔒",
                    "title": "Complimentary Online Security",
                    "desc": "Activate free online security add-on for 6 months.",
                    "priority": "Medium",
                    "color": "warning"
                })
            if float(features.get("MonthlyCharges", 0)) > 70:
                recommendations.append({
                    "icon": "💰",
                    "title": "Loyalty Discount",
                    "desc": "Offer a 10% monthly bill discount as a loyalty reward.",
                    "priority": "High",
                    "color": "danger"
                })
            if int(features.get("tenure", 0)) < 12:
                recommendations.append({
                    "icon": "🎁",
                    "title": "New Customer Retention Bonus",
                    "desc": "Send a personalized welcome package with exclusive offers for new customers.",
                    "priority": "Medium",
                    "color": "warning"
                })
            recommendations.append({
                "icon": "📞",
                "title": "Proactive Outreach Call",
                "desc": "Schedule a personalized customer success call within 48 hours.",
                "priority": "Medium",
                "color": "warning"
            })
            recommendations.append({
                "icon": "⭐",
                "title": "Loyalty Rewards Program",
                "desc": "Enroll in VIP loyalty program with exclusive perks and priority support.",
                "priority": "Low",
                "color": "info"
            })
        else:
            recommendations.append({
                "icon": "✅",
                "title": "Customer in Good Standing",
                "desc": "This customer has a low churn risk. Continue standard engagement.",
                "priority": "Low",
                "color": "success"
            })
    return render_template("retention.html", last_pred=last_pred, recommendations=recommendations)


@app.route("/reports")
@login_required
def reports():
    page = request.args.get("page", 1, type=int)
    per_page = app.config.get("PREDICTIONS_PER_PAGE", 15)
    pagination = Prediction.query.filter_by(user_id=current_user.id)\
        .order_by(Prediction.created_at.desc())\
        .paginate(page=page, per_page=per_page, error_out=False)
    return render_template("reports.html", pagination=pagination)


@app.route("/admin")
@login_required
@admin_required
def admin():
    total_predictions = Prediction.query.count()
    total_users = User.query.count()
    high_risk = Prediction.query.filter_by(risk_level="High").count()
    recent = Prediction.query.order_by(Prediction.created_at.desc()).limit(10).all()

    meta_path = ROOT / "models" / "model_meta.json"
    model_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    db_stats = {
        "customers": Customer.query.count(),
        "predictions": total_predictions,
        "users": total_users,
    }
    return render_template(
        "admin.html",
        total_predictions=total_predictions,
        total_users=total_users,
        high_risk=high_risk,
        recent=recent,
        model_meta=model_meta,
        db_stats=db_stats,
    )


@app.route("/admin/retrain", methods=["POST"])
@login_required
@admin_required
def admin_retrain():
    try:
        from ml.train import main as train_main
        train_main()
        seed_customers()
        flash("Model retrained successfully and database statistics updated!", "success")
    except Exception as e:
        flash(f"Error training model: {e}", "danger")
    return redirect(url_for("admin"))


# ── Export routes ──────────────────────────────────────────────────────────────
@app.route("/export/csv")
@login_required
def export_csv():
    preds = Prediction.query.filter_by(user_id=current_user.id)\
        .order_by(Prediction.created_at.desc()).all()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Customer ID", "Prediction", "Probability (%)",
                     "Risk Level", "Confidence (%)", "Date"])
    for p in preds:
        writer.writerow([
            p.id, p.customer_id or "N/A", p.prediction,
            p.probability, p.risk_level, p.confidence,
            p.created_at.strftime("%Y-%m-%d %H:%M")
        ])
    resp = make_response(output.getvalue())
    resp.headers["Content-Type"] = "text/csv"
    resp.headers["Content-Disposition"] = "attachment; filename=churn_predictions.csv"
    return resp


@app.route("/export/pdf/<int:pred_id>")
@login_required
def export_pdf(pred_id):
    pred = Prediction.query.filter_by(id=pred_id, user_id=current_user.id).first_or_404()
    features = json.loads(pred.features_json)
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
        from reportlab.lib.enums import TA_CENTER, TA_LEFT

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=2*cm, bottomMargin=2*cm)
        styles = getSampleStyleSheet()
        story = []

        # Title
        title_style = ParagraphStyle("Title", parent=styles["Title"],
                                     fontSize=22, textColor=colors.HexColor("#6366f1"),
                                     spaceAfter=6, alignment=TA_CENTER)
        story.append(Paragraph("Customer Churn Prediction Report", title_style))
        story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["Normal"]))
        story.append(Spacer(1, 0.5*cm))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#6366f1")))
        story.append(Spacer(1, 0.5*cm))

        # Result summary
        risk_color = {"Low": "#10b981", "Medium": "#f59e0b", "High": "#ef4444"}.get(pred.risk_level, "#6366f1")
        summary_data = [
            ["Prediction", pred.prediction],
            ["Probability", f"{pred.probability:.1f}%"],
            ["Risk Level", pred.risk_level],
            ["Confidence", f"{pred.confidence:.1f}%"],
            ["Date", pred.created_at.strftime("%Y-%m-%d %H:%M")],
        ]
        t = Table(summary_data, colWidths=[6*cm, 10*cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1e293b")),
            ("TEXTCOLOR", (1, 2), (1, 2), colors.HexColor(risk_color)),
            ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 11),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
            ("PADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(t)
        story.append(Spacer(1, 0.8*cm))

        # Feature table
        story.append(Paragraph("Customer Feature Values", styles["Heading2"]))
        feat_data = [["Feature", "Value"]] + [[k, str(v)] for k, v in features.items()]
        ft = Table(feat_data, colWidths=[8*cm, 8*cm])
        ft.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#6366f1")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#ffffff"), colors.HexColor("#f8fafc")]),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(ft)
        doc.build(story)

        buf.seek(0)
        resp = make_response(buf.read())
        resp.headers["Content-Type"] = "application/pdf"
        resp.headers["Content-Disposition"] = f"attachment; filename=churn_report_{pred_id}.pdf"
        return resp
    except Exception as e:
        flash(f"PDF generation error: {e}", "danger")
        return redirect(url_for("reports"))


# ── API endpoint for live prediction (AJAX) ────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    data = request.get_json()
    try:
        from ml.predictor import predict as ml_predict
        result = ml_predict(data)
        return jsonify({"success": True, **result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ── DB init + seed ─────────────────────────────────────────────────────────────
def seed_customers():
    """Load customers from CSV into DB if table is empty."""
    if Customer.query.count() > 0:
        return
    csv_path = ROOT / "data" / "telco_churn.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    for _, row in df.head(500).iterrows():  # seed first 500 for speed
        c = Customer(
            customer_id=row["customerID"],
            gender=row["gender"],
            senior_citizen=int(row["SeniorCitizen"]),
            partner=row["Partner"],
            dependents=row["Dependents"],
            tenure=int(row["tenure"]),
            phone_service=row["PhoneService"],
            multiple_lines=row["MultipleLines"],
            internet_service=row["InternetService"],
            online_security=row["OnlineSecurity"],
            online_backup=row["OnlineBackup"],
            device_protection=row["DeviceProtection"],
            tech_support=row["TechSupport"],
            streaming_tv=row["StreamingTV"],
            streaming_movies=row["StreamingMovies"],
            contract=row["Contract"],
            paperless_billing=row["PaperlessBilling"],
            payment_method=row["PaymentMethod"],
            monthly_charges=float(row["MonthlyCharges"]),
            total_charges=float(row["TotalCharges"]),
            churn=row["Churn"],
        )
        db.session.add(c)
    db.session.commit()


with app.app_context():
    db.create_all()
    
    # Auto-train if artifacts are missing
    csv_path = ROOT / "data" / "telco_churn.csv"
    model_path = ROOT / "models" / "best_model.joblib"
    if not csv_path.exists() or not model_path.exists():
        print("Model or dataset missing. Running auto-training pipeline...")
        try:
            from ml.train import main as train_main
            train_main()
        except Exception as e:
            print(f"Auto-training failed: {e}")
            
    seed_customers()


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
