# Predict Student Performance: end-to-end notebook
# Run cell-by-cell in Jupyter or as a script (with minor edits)
DATA_PATH = r"C:\Users\maniv\SPPTASK\StudentsPerformance.csv"
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ML & explainability
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import shap
import joblib

# reproducibility
RANDOM_STATE = 42

# ---------------------------
# 1) Load dataset
# --DATA_PATH = r"C:\Users\maniv\SPPTASK\StudentsPerformance.csv" # change if needed
df = pd.read_csv(DATA_PATH)

print("Rows,Cols:", df.shape)
df.head()

# ---------------------------
# 2) Quick EDA
# ---------------------------
print(df.info())
print(df.describe(include='all').T)

# Check missing values
print("Missing values per column:\n", df.isna().sum())

# Distribution of scores
fig, axes = plt.subplots(1,3, figsize=(15,4))
sns.histplot(df['math score'], bins=20, ax=axes[0]).set_title('Math score')
sns.histplot(df['reading score'], bins=20, ax=axes[1]).set_title('Reading score')
sns.histplot(df['writing score'], bins=20, ax=axes[2]).set_title('Writing score')
plt.tight_layout()
plt.show()

# ---------------------------
# 3) Create target: Pass/Fail
# ---------------------------
# Option A: define pass = average score >= 50 (common threshold)
df['avg_score'] = df[['math score','reading score','writing score']].mean(axis=1)
df['pass'] = (df['avg_score'] >= 50).astype(int)  # 1 = Pass, 0 = Fail

print(df['pass'].value_counts(normalize=True))
sns.countplot(x='pass', data=df).set_title('Pass (1) vs Fail (0)')
plt.show()

# You may prefer subject-level pass (all subjects >=40) or other rule; change as needed.

# ---------------------------
# 4) Feature engineering
# ---------------------------
# Keep categorical features and scores as features
cat_cols = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']
num_cols = ['math score','reading score','writing score']  # plus optionally avg_score

# create a few engineered features
df['math_reading_diff'] = df['math score'] - df['reading score']
df['writing_gap'] = df['reading score'] - df['writing score']

num_cols_ext = num_cols + ['math_reading_diff','writing_gap']

# ---------------------------
# 5) Train/Test split
# ---------------------------
X = df[cat_cols + num_cols_ext]
y = df['pass']
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=RANDOM_STATE)

# ---------------------------
# 6) Preprocessing pipeline
# ---------------------------
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])
categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, num_cols_ext),
        ('cat', categorical_transformer, cat_cols)
    ], remainder='drop'
)

# ---------------------------
# 7) Model training: baseline + tuned
# ---------------------------
# We'll try Logistic, RandomForest, and XGBoost
models = {
    'logreg': LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
    'rf': RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    'xgb': xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=RANDOM_STATE, n_jobs=-1)
}

param_grids = {
    'logreg': {
        'clf__C': [0.01, 0.1, 1, 10]
    },
    'rf': {
        'clf__n_estimators': [100, 200],
        'clf__max_depth': [5, 10, None],
        'clf__min_samples_split': [2,5]
    },
    'xgb': {
        'clf__n_estimators': [100,200],
        'clf__max_depth': [3,6],
        'clf__learning_rate': [0.01, 0.1]
    }
}

best_estimators = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

for name, model in models.items():
    print(f"\nTraining {name} ...")
    pipe = Pipeline(steps=[('pre', preprocessor), ('clf', model)])
    grid = GridSearchCV(pipe, param_grids[name], cv=cv, scoring='f1', n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)
    print(name, "best params:", grid.best_params_)
    best_estimators[name] = grid.best_estimator_

# ---------------------------
# 8) Evaluation
# ---------------------------
def evaluate_model(pipe, X_test, y_test):
    preds = pipe.predict(X_test)
    probs = pipe.predict_proba(X_test)[:,1] if hasattr(pipe, "predict_proba") else None
    metrics = {
        'accuracy': accuracy_score(y_test, preds),
        'precision': precision_score(y_test, preds),
        'recall': recall_score(y_test, preds),
        'f1': f1_score(y_test, preds),
    }
    if probs is not None:
        metrics['roc_auc'] = roc_auc_score(y_test, probs)
    print(classification_report(y_test, preds))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))
    return metrics

results = {}
for name, est in best_estimators.items():
    print(f"\n=== Evaluation: {name} ===")
    results[name] = evaluate_model(est, X_test, y_test)

print("Summary results:", results)

# Select best model by F1 or ROC AUC
best_model_name = max(results.items(), key=lambda kv: kv[1]['f1'])[0]
best_model = best_estimators[best_model_name]
print("Selected model:", best_model_name)

# Save model for later
joblib.dump(best_model, "student_pass_model.joblib")

# ---------------------------
# 9) Explainability with SHAP
# ---------------------------
# We'll explain the selected model: need a function to convert pipeline output back to feature names
pre = best_model.named_steps['pre']
# Get transformed feature names
# careful: OneHotEncoder feature names
ohe = pre.named_transformers_['cat'].named_steps['onehot']
ohe_feature_names = list(ohe.get_feature_names_out(cat_cols))
feature_names = num_cols_ext + ohe_feature_names

# transform training data to matrix
X_train_trans = pre.transform(X_train)

# Create SHAP explainer
# For tree-based (RF/XGB) use TreeExplainer; for logreg use KernelExplainer
clf = best_model.named_steps['clf']
if hasattr(clf, "feature_importances_") or isinstance(clf, xgb.XGBClassifier):
    try:
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_train_trans)
    except Exception as e:
        # fallback to Kernel
        explainer = shap.KernelExplainer(lambda x: best_model.named_steps['clf'].predict_proba(x)[:,1], shap.sample(X_train_trans, 100))
        shap_values = explainer.shap_values(shap.sample(X_train_trans, 100))
else:
    explainer = shap.KernelExplainer(lambda x: best_model.named_steps['clf'].predict_proba(x)[:,1], shap.sample(X_train_trans, 100))
    shap_values = explainer.shap_values(shap.sample(X_train_trans, 100))

# Summary plot (global importance)
shap.initjs()
shap.summary_plot(shap_values, X_train_trans, feature_names=feature_names, show=True)

# ---------------------------
# 10) Per-student explanation + AI-based suggestions
# ---------------------------
def generate_suggestions(student_row, model=best_model, preprocessor=pre, explainer=explainer):
    """
    student_row: a single-row DataFrame with same columns as X
    returns: dict with predicted probability, pass/fail, top contributing features, and textual suggestions
    """
    x_raw = student_row.copy()
    x_trans = preprocessor.transform(x_raw)
    proba = model.predict_proba(x_raw)[0][1] if hasattr(model, "predict_proba") else None
    pred = model.predict(x_raw)[0]
    # compute shap values for single instance
    try:
        shap_vals = explainer.shap_values(x_trans)
        # If tree explainer for binary classification shap_values is list shape; handle both
        if isinstance(shap_vals, list):
            instance_shap = shap_vals[1][0] if len(shap_vals) > 1 else shap_vals[0][0]
        else:
            instance_shap = shap_vals[0]
    except Exception as e:
        instance_shap = None

    # get top positive/negative contributors
    suggestions = []
    if instance_shap is not None:
        feat_impact = pd.Series(instance_shap, index=feature_names).sort_values(ascending=False)
        top_pos = feat_impact.head(3)
        top_neg = feat_impact.tail(3)
        suggestions.append("Top positive contributors to passing: " + ", ".join(f"{i} ({v:.2f})" for i,v in top_pos.items()))
        suggestions.append("Top negative contributors to passing: " + ", ".join(f"{i} ({v:.2f})" for i,v in top_neg.items()))
    else:
        suggestions.append("Feature-level explanation not available.")

    # Heuristic textual recommendations based on scores
    recs = []
    math, read, write = student_row[['math score','reading score','writing score']].iloc[0]
    avg = np.mean([math, read, write])
    if avg < 50:
        recs.append(f"Overall average {avg:.1f} is below passing threshold. Increase study time; focus on weakest subject(s).")
    # subject recommendations
    subj_scores = {'math':math, 'reading':read, 'writing':write}
    weakest = min(subj_scores, key=subj_scores.get)
    if subj_scores[weakest] < 50:
        recs.append(f"Weakest subject: {weakest}. Suggest focused practice: targeted tutorials, problem sets, and teacher help.")
    # data-driven suggestions: if test preparation course == 'none', suggest enrolling
    if student_row['test preparation course'].iloc[0].lower() in ['none','none ']:
        recs.append("Student has not finished a test preparation course — consider short test-prep modules (time management, practice tests).")
    # lunch (proxy socioeconomic): if 'free/reduced' then recommend extra support
    if 'free' in student_row['lunch'].iloc[0].lower():
        recs.append("Student has free/reduced lunch — consider providing additional study resources and mentoring support.")
    # combine
    suggestions.extend(recs)
    out = {
        'predicted_label': int(pred),
        'predicted_prob_pass': float(proba) if proba is not None else None,
        'suggestions': suggestions
    }
    return out

# Example: generate suggestion for first test student
example_row = X_test.iloc[[0]]  # keep as DataFrame
sg = generate_suggestions(example_row)
print(sg)

# ---------------------------
# 11) Export results, metrics, and suggestions for all students
# ---------------------------
X_test_copy = X_test.copy()
X_test_copy['predicted_pass'] = best_model.predict(X_test)
if hasattr(best_model, "predict_proba"):
    X_test_copy['prob_pass'] = best_model.predict_proba(X_test)[:,1]
else:
    X_test_copy['prob_pass'] = np.nan

# create a column with textual suggestions (you can iterate and generate per row)
suggestion_list = []
for idx, row in X_test_copy.iterrows():
    row_df = pd.DataFrame([row.loc[X.columns]])  # select original feature columns
    suggestion_list.append(generate_suggestions(row_df)['suggestions'])

X_test_copy['suggestions'] = suggestion_list
X_test_copy.to_csv("student_predictions_suggestions.csv", index=False)
print("Saved predictions + suggestions to student_predictions_suggestions.csv")
