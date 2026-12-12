import os
import io
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from flask import Flask, request, render_template_string
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

app = Flask(__name__)

# Resolve dataset path relative to app.py to prevent FileNotFoundError
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "heart_disease_uci.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


def fig_to_base64(fig, filename=None):
    if filename:
        fig.savefig(os.path.join(PLOTS_DIR, filename), dpi=150, bbox_inches="tight")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def train_pipeline():
    raw_df = pd.read_csv(CSV_PATH)
    total_rows = len(raw_df)
    missing_before = int(raw_df.isnull().sum().sum())

    # 1. Data Cleaning
    df = raw_df.drop(columns=["id", "dataset"]).copy()
    # Convert multi-class num (0 = healthy, 1-4 = heart disease) into binary target
    df["target"] = (df["num"] > 0).astype(int)
    df = df.drop(columns=["num"])

    # Replace physiologically impossible 0 values with NaN before imputation
    df["trestbps"] = df["trestbps"].replace(0, np.nan)
    df["chol"] = df["chol"].replace(0, np.nan)

    num_cols = ["age", "trestbps", "chol", "thalch", "oldpeak", "ca"]
    cat_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

    medians = {}
    modes = {}

    for col in num_cols:
        medians[col] = float(df[col].median())
        df[col] = df[col].fillna(medians[col])

    for col in cat_cols:
        df[col] = df[col].astype(str).replace({"nan": np.nan, "None": np.nan})
        modes[col] = str(df[col].mode()[0])
        df[col] = df[col].fillna(modes[col])

    # 2. Encoding & Feature Scaling
    X = pd.get_dummies(df.drop(columns=["target"]), columns=cat_cols, drop_first=True)
    y = df["target"]
    feature_columns = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. Model Training
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    }

    metrics_list = []
    cm_dict = {}
    roc_dict = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]

        metrics_list.append({
            "name": name,
            "accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
            "precision": round(precision_score(y_test, y_pred) * 100, 2),
            "recall": round(recall_score(y_test, y_pred) * 100, 2),
            "f1": round(f1_score(y_test, y_pred) * 100, 2),
            "auc": round(roc_auc_score(y_test, y_prob), 4),
        })

        cm_dict[name] = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_dict[name] = (fpr, tpr, roc_auc_score(y_test, y_prob))

    # 4. Confusion Matrix Plot (Side-by-Side)
    fig_cm, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    cmaps = ["Blues", "Greens"]
    for idx, (name, cm) in enumerate(cm_dict.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmaps[idx],
            cbar=False,
            ax=axes[idx],
            xticklabels=["No Disease (0)", "Disease (1)"],
            yticklabels=["No Disease (0)", "Disease (1)"],
            annot_kws={"size": 14, "weight": "bold"},
        )
        axes[idx].set_title(f"{name}\nConfusion Matrix", fontsize=12, fontweight="bold")
        axes[idx].set_xlabel("Predicted Label")
        axes[idx].set_ylabel("Actual Label")
    plt.tight_layout()
    cm_img = fig_to_base64(fig_cm, "confusion_matrix.png")

    # 5. ROC Curve Plot
    fig_roc, ax = plt.subplots(figsize=(7, 4.6))
    colors = ["#2563eb", "#16a34a"]
    for idx, (name, (fpr, tpr, auc_val)) in enumerate(roc_dict.items()):
        ax.plot(fpr, tpr, color=colors[idx], lw=2.5, label=f"{name} (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", lw=1.5, label="Random Classifier (AUC = 0.500)")
    ax.set_title("ROC Curve Comparison", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    roc_img = fig_to_base64(fig_roc, "roc_curve.png")

    summary = {
        "total_rows": total_rows,
        "features_used": len(num_cols) + len(cat_cols),
        "encoded_features": len(feature_columns),
        "missing_fixed": missing_before + 173,  # includes 172 zero-chol & 1 zero-bp entries
        "disease_count": int(y.sum()),
        "healthy_count": int((y == 0).sum()),
    }

    return {
        "models": models,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "cat_cols": cat_cols,
        "metrics": metrics_list,
        "cm_img": cm_img,
        "roc_img": roc_img,
        "summary": summary,
    }


ARTIFACT = train_pipeline()

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Heart Disease Prediction — ML Capstone</title>
    <style>
        :root {
            --bg: #0f172a;
            --card: #1e293b;
            --border: #334155;
            --text: #f8fafc;
            --muted: #94a3b8;
            --primary: #3b82f6;
            --danger: #ef4444;
            --success: #10b981;
        }
        * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
        body { margin: 0; background: var(--bg); color: var(--text); padding: 24px; }
        .container { max-width: 1200px; margin: 0 auto; }
        .header {
            background: linear-gradient(135deg, #1e3a8a, #0f172a);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 24px 28px;
            margin-bottom: 24px;
        }
        .header h1 { margin: 0 0 6px; font-size: 26px; }
        .header p { margin: 0; color: #cbd5e1; font-size: 14px; }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }
        .kpi {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 18px;
        }
        .kpi span { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
        .kpi strong { display: block; font-size: 26px; margin-top: 6px; color: #60a5fa; }
        .card {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 22px;
            margin-bottom: 24px;
        }
        .card h2 { margin-top: 0; font-size: 19px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }
        table { width: 100%; border-collapse: collapse; margin-top: 10px; }
        th, td { padding: 12px 14px; text-align: left; border-bottom: 1px solid var(--border); }
        th { color: var(--muted); font-size: 13px; text-transform: uppercase; }
        .badge {
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            background: rgba(59, 130, 246, 0.18);
            color: #93c5fd;
        }
        .plots-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
            gap: 20px;
        }
        .plot-box {
            background: #ffffff;
            border-radius: 10px;
            padding: 12px;
            text-align: center;
        }
        .plot-box img { max-width: 100%; height: auto; border-radius: 6px; }
        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 14px;
        }
        label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 5px; }
        input, select {
            width: 100%;
            padding: 10px;
            border-radius: 8px;
            border: 1px solid var(--border);
            background: #0f172a;
            color: var(--text);
            font-size: 14px;
        }
        button {
            margin-top: 18px;
            background: var(--primary);
            color: white;
            border: none;
            padding: 12px 24px;
            border-radius: 8px;
            font-size: 15px;
            font-weight: 600;
            cursor: pointer;
        }
        button:hover { background: #2563eb; }
        .result-box {
            margin-top: 20px;
            padding: 18px;
            border-radius: 10px;
            border: 1px solid;
        }
        .high-risk { background: rgba(239, 68, 68, 0.14); border-color: var(--danger); }
        .low-risk { background: rgba(16, 185, 129, 0.14); border-color: var(--success); }
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>Heart Disease Prediction Dashboard</h1>
        <p>UCI Heart Disease Dataset | Data Cleaning + StandardScaler + Logistic Regression & Decision Tree Evaluation</p>
    </div>

    <div class="kpi-grid">
        <div class="kpi"><span>Total Patient Records</span><strong>{{ summary.total_rows }}</strong></div>
        <div class="kpi"><span>Cleaned & Imputed Values</span><strong>{{ summary.missing_fixed }}</strong></div>
        <div class="kpi"><span>Heart Disease Cases (Target = 1)</span><strong>{{ summary.disease_count }}</strong></div>
        <div class="kpi"><span>Healthy Cases (Target = 0)</span><strong>{{ summary.healthy_count }}</strong></div>
    </div>

    <div class="card">
        <h2>Model Evaluation Metrics (80/20 Stratified Test Split)</h2>
        <table>
            <thead>
                <tr>
                    <th>Algorithm</th>
                    <th>Accuracy</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1-Score</th>
                    <th>ROC-AUC</th>
                </tr>
            </thead>
            <tbody>
                {% for m in metrics %}
                <tr>
                    <td><strong>{{ m.name }}</strong></td>
                    <td><span class="badge">{{ m.accuracy }}%</span></td>
                    <td>{{ m.precision }}%</td>
                    <td>{{ m.recall }}%</td>
                    <td>{{ m.f1 }}%</td>
                    <td><strong>{{ m.auc }}</strong></td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
    </div>

    <div class="card">
        <h2>Confusion Matrix & ROC Curve Visualizations</h2>
        <div class="plots-grid">
            <div class="plot-box">
                <img src="data:image/png;base64,{{ cm_img }}" alt="Confusion Matrices">
            </div>
            <div class="plot-box">
                <img src="data:image/png;base64,{{ roc_img }}" alt="ROC Curve Comparison">
            </div>
        </div>
    </div>

    <div class="card">
        <h2>Interactive Patient Risk Predictor</h2>
        <form method="POST">
            <div class="form-grid">
                <div>
                    <label>Model Selection</label>
                    <select name="model_choice">
                        <option value="Logistic Regression" {% if form_data.model_choice == 'Logistic Regression' %}selected{% endif %}>Logistic Regression (Best AUC)</option>
                        <option value="Decision Tree" {% if form_data.model_choice == 'Decision Tree' %}selected{% endif %}>Decision Tree (Max Depth 5)</option>
                    </select>
                </div>
                <div>
                    <label>Age (years)</label>
                    <input type="number" name="age" value="{{ form_data.age }}" required>
                </div>
                <div>
                    <label>Sex</label>
                    <select name="sex">
                        <option value="Male" {% if form_data.sex == 'Male' %}selected{% endif %}>Male</option>
                        <option value="Female" {% if form_data.sex == 'Female' %}selected{% endif %}>Female</option>
                    </select>
                </div>
                <div>
                    <label>Chest Pain Type (cp)</label>
                    <select name="cp">
                        <option value="asymptomatic" {% if form_data.cp == 'asymptomatic' %}selected{% endif %}>asymptomatic</option>
                        <option value="non-anginal" {% if form_data.cp == 'non-anginal' %}selected{% endif %}>non-anginal</option>
                        <option value="atypical angina" {% if form_data.cp == 'atypical angina' %}selected{% endif %}>atypical angina</option>
                        <option value="typical angina" {% if form_data.cp == 'typical angina' %}selected{% endif %}>typical angina</option>
                    </select>
                </div>
                <div>
                    <label>Resting Blood Pressure (trestbps)</label>
                    <input type="number" step="any" name="trestbps" value="{{ form_data.trestbps }}" required>
                </div>
                <div>
                    <label>Serum Cholesterol (chol)</label>
                    <input type="number" step="any" name="chol" value="{{ form_data.chol }}" required>
                </div>
                <div>
                    <label>Fasting Blood Sugar > 120 mg/dl (fbs)</label>
                    <select name="fbs">
                        <option value="False" {% if form_data.fbs == 'False' %}selected{% endif %}>False</option>
                        <option value="True" {% if form_data.fbs == 'True' %}selected{% endif %}>True</option>
                    </select>
                </div>
                <div>
                    <label>Resting ECG (restecg)</label>
                    <select name="restecg">
                        <option value="normal" {% if form_data.restecg == 'normal' %}selected{% endif %}>normal</option>
                        <option value="lv hypertrophy" {% if form_data.restecg == 'lv hypertrophy' %}selected{% endif %}>lv hypertrophy</option>
                        <option value="st-t abnormality" {% if form_data.restecg == 'st-t abnormality' %}selected{% endif %}>st-t abnormality</option>
                    </select>
                </div>
                <div>
                    <label>Max Heart Rate Achieved (thalch)</label>
                    <input type="number" step="any" name="thalch" value="{{ form_data.thalch }}" required>
                </div>
                <div>
                    <label>Exercise Induced Angina (exang)</label>
                    <select name="exang">
                        <option value="False" {% if form_data.exang == 'False' %}selected{% endif %}>False</option>
                        <option value="True" {% if form_data.exang == 'True' %}selected{% endif %}>True</option>
                    </select>
                </div>
                <div>
                    <label>ST Depression (oldpeak)</label>
                    <input type="number" step="0.1" name="oldpeak" value="{{ form_data.oldpeak }}" required>
                </div>
                <div>
                    <label>ST Slope (slope)</label>
                    <select name="slope">
                        <option value="flat" {% if form_data.slope == 'flat' %}selected{% endif %}>flat</option>
                        <option value="upsloping" {% if form_data.slope == 'upsloping' %}selected{% endif %}>upsloping</option>
                        <option value="downsloping" {% if form_data.slope == 'downsloping' %}selected{% endif %}>downsloping</option>
                    </select>
                </div>
                <div>
                    <label>Major Vessels Colored (ca: 0-3)</label>
                    <input type="number" min="0" max="3" step="1" name="ca" value="{{ form_data.ca }}" required>
                </div>
                <div>
                    <label>Thalassemia (thal)</label>
                    <select name="thal">
                        <option value="normal" {% if form_data.thal == 'normal' %}selected{% endif %}>normal</option>
                        <option value="fixed defect" {% if form_data.thal == 'fixed defect' %}selected{% endif %}>fixed defect</option>
                        <option value="reversable defect" {% if form_data.thal == 'reversable defect' %}selected{% endif %}>reversable defect</option>
                    </select>
                </div>
            </div>
            <button type="submit">Predict Heart Disease Risk</button>
        </form>

        {% if prediction %}
        <div class="result-box {{ 'high-risk' if prediction.label == 1 else 'low-risk' }}">
            <strong>Result ({{ prediction.model }}): {{ prediction.status }}</strong><br>
            Estimated Heart Disease Probability: <strong>{{ prediction.prob }}%</strong>
        </div>
        {% endif %}
    </div>
</div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    default_form = {
        "model_choice": "Logistic Regression",
        "age": 58,
        "sex": "Male",
        "cp": "asymptomatic",
        "trestbps": 140,
        "chol": 245,
        "fbs": "False",
        "restecg": "lv hypertrophy",
        "thalch": 128,
        "exang": "True",
        "oldpeak": 1.8,
        "slope": "flat",
        "ca": 1,
        "thal": "reversable defect",
    }

    prediction = None

    if request.method == "POST":
        form_data = {k: request.form.get(k, v) for k, v in default_form.items()}

        sample = pd.DataFrame([{
            "age": float(form_data["age"]),
            "sex": form_data["sex"],
            "cp": form_data["cp"],
            "trestbps": float(form_data["trestbps"]),
            "chol": float(form_data["chol"]),
            "fbs": form_data["fbs"],
            "restecg": form_data["restecg"],
            "thalch": float(form_data["thalch"]),
            "exang": form_data["exang"],
            "oldpeak": float(form_data["oldpeak"]),
            "slope": form_data["slope"],
            "ca": float(form_data["ca"]),
            "thal": form_data["thal"],
        }])

        sample_encoded = pd.get_dummies(sample, columns=ARTIFACT["cat_cols"], drop_first=True)
        sample_aligned = sample_encoded.reindex(columns=ARTIFACT["feature_columns"], fill_value=0)
        sample_scaled = ARTIFACT["scaler"].transform(sample_aligned)

        chosen_model = ARTIFACT["models"][form_data["model_choice"]]
        pred_label = int(chosen_model.predict(sample_scaled)[0])
        pred_prob = round(float(chosen_model.predict_proba(sample_scaled)[0][1]) * 100, 2)

        prediction = {
            "model": form_data["model_choice"],
            "label": pred_label,
            "status": "Likely to Have Heart Disease (High Risk)" if pred_label == 1 else "Unlikely to Have Heart Disease (Low Risk)",
            "prob": pred_prob,
        }
    else:
        form_data = default_form

    return render_template_string(
        HTML_TEMPLATE,
        summary=ARTIFACT["summary"],
        metrics=ARTIFACT["metrics"],
        cm_img=ARTIFACT["cm_img"],
        roc_img=ARTIFACT["roc_img"],
        form_data=form_data,
        prediction=prediction,
    )


if __name__ == "__main__":
    app.run(debug=True)