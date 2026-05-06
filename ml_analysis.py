import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             f1_score, precision_score, recall_score, accuracy_score,
                             roc_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from imblearn.over_sampling import SMOTE

import os
os.makedirs('/home/claude/plots', exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv('/mnt/user-data/uploads/ai4i2020.csv')
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nClass distribution:\n", df['Machine failure'].value_counts())
print("\nMissing values:\n", df.isnull().sum())
print("\nBasic stats:\n", df.describe())

# ── EDA ────────────────────────────────────────────────────────────────────────
# 1. Class imbalance bar chart
fig, ax = plt.subplots(figsize=(6,4))
counts = df['Machine failure'].value_counts()
bars = ax.bar(['No Failure (0)', 'Failure (1)'], counts.values,
              color=['#2ecc71','#e74c3c'], edgecolor='black', linewidth=0.8)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+30, str(val),
            ha='center', va='bottom', fontweight='bold', fontsize=12)
ax.set_title('Class Distribution – Machine Failure', fontsize=13, fontweight='bold')
ax.set_ylabel('Count')
ax.set_ylim(0, max(counts.values)*1.15)
plt.tight_layout()
plt.savefig('/home/claude/plots/01_class_distribution.png', dpi=150)
plt.close()
print("\n[SAVED] 01_class_distribution.png")

# 2. Feature distributions by failure class
features = ['Air temperature [K]','Process temperature [K]',
            'Rotational speed [rpm]','Torque [Nm]','Tool wear [min]']
fig, axes = plt.subplots(2, 3, figsize=(14,8))
axes = axes.flatten()
palette = {0:'#2ecc71', 1:'#e74c3c'}
for i, feat in enumerate(features):
    for cls in [0,1]:
        subset = df[df['Machine failure']==cls][feat]
        axes[i].hist(subset, bins=40, alpha=0.6, label=f'Failure={cls}',
                     color=palette[cls], edgecolor='white', linewidth=0.3)
    axes[i].set_title(feat, fontsize=10, fontweight='bold')
    axes[i].legend(fontsize=8)
    axes[i].set_ylabel('Count')
axes[-1].axis('off')
plt.suptitle('Feature Distributions by Machine Failure Class', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('/home/claude/plots/02_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("[SAVED] 02_feature_distributions.png")

# 3. Correlation heatmap
numeric_cols = ['Air temperature [K]','Process temperature [K]',
                'Rotational speed [rpm]','Torque [Nm]','Tool wear [min]','Machine failure']
corr = df[numeric_cols].corr()
fig, ax = plt.subplots(figsize=(8,6))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
            center=0, linewidths=0.5, ax=ax, annot_kws={'size':10})
ax.set_title('Correlation Matrix of Sensor Features', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/plots/03_correlation_heatmap.png', dpi=150)
plt.close()
print("[SAVED] 03_correlation_heatmap.png")

# 4. Failure type breakdown
failure_types = ['TWF','HDF','PWF','OSF','RNF']
ft_counts = df[failure_types].sum()
fig, ax = plt.subplots(figsize=(7,4))
bars = ax.bar(failure_types, ft_counts.values,
              color=['#3498db','#e67e22','#9b59b6','#1abc9c','#e74c3c'],
              edgecolor='black', linewidth=0.7)
for bar, val in zip(bars, ft_counts.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1, str(int(val)),
            ha='center', va='bottom', fontweight='bold', fontsize=11)
ax.set_title('Failure Type Breakdown', fontsize=13, fontweight='bold')
ax.set_ylabel('Count')
labels_full = ['Tool Wear\n(TWF)','Heat Dissip.\n(HDF)','Power\n(PWF)',
               'Overstrain\n(OSF)','Random\n(RNF)']
ax.set_xticklabels(labels_full, fontsize=9)
plt.tight_layout()
plt.savefig('/home/claude/plots/04_failure_types.png', dpi=150)
plt.close()
print("[SAVED] 04_failure_types.png")

# 5. Boxplot – Torque vs Failure
fig, axes = plt.subplots(1,2,figsize=(10,5))
for ax, feat in zip(axes, ['Torque [Nm]','Rotational speed [rpm]']):
    df.boxplot(column=feat, by='Machine failure', ax=ax,
               patch_artist=True,
               boxprops=dict(facecolor='#3498db', color='black'),
               medianprops=dict(color='red', linewidth=2))
    ax.set_title(feat, fontsize=11, fontweight='bold')
    ax.set_xlabel('Machine Failure (0=No, 1=Yes)')
plt.suptitle('Torque & Speed Distribution by Failure Class', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/plots/05_boxplots.png', dpi=150)
plt.close()
print("[SAVED] 05_boxplots.png")

# ── Preprocessing ──────────────────────────────────────────────────────────────
le = LabelEncoder()
df['Type_enc'] = le.fit_transform(df['Type'])

feature_cols = ['Type_enc','Air temperature [K]','Process temperature [K]',
                'Rotational speed [rpm]','Torque [Nm]','Tool wear [min]']
target = 'Machine failure'

X = df[feature_cols]
y = df[target]

# Feature engineering
X = X.copy()
X['Temp_diff'] = df['Process temperature [K]'] - df['Air temperature [K]']
X['Power_proxy'] = df['Rotational speed [rpm]'] * df['Torque [Nm]']
X['Wear_Torque'] = df['Tool wear [min]'] * df['Torque [Nm]']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# SMOTE
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print(f"\nAfter SMOTE – Train class dist: {pd.Series(y_train_res).value_counts().to_dict()}")

# ── Models ────────────────────────────────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree':        DecisionTreeClassifier(max_depth=8, random_state=42),
    'Random Forest':        RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting':    GradientBoostingClassifier(n_estimators=100, random_state=42),
    'SVM':                  SVC(probability=True, random_state=42),
    'KNN':                  KNeighborsClassifier(n_neighbors=5)
}

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    model.fit(X_train_res, y_train_res)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_prob)
    cv_f1 = cross_val_score(model, X_scaled, y, cv=cv, scoring='f1').mean()

    results[name] = {
        'Accuracy': round(acc,4),
        'Precision': round(prec,4),
        'Recall': round(rec,4),
        'F1-Score': round(f1,4),
        'ROC-AUC': round(auc,4),
        'CV F1': round(cv_f1,4)
    }
    print(f"\n{'='*50}")
    print(f"Model: {name}")
    print(classification_report(y_test, y_pred, target_names=['No Failure','Failure']))
    print(f"ROC-AUC: {auc:.4f} | CV F1: {cv_f1:.4f}")

results_df = pd.DataFrame(results).T
print("\n\n===== SUMMARY TABLE =====")
print(results_df.to_string())
results_df.to_csv('/home/claude/results_summary.csv')

# ── Plot: Model Comparison Bar Chart ─────────────────────────────────────────
fig, axes = plt.subplots(1,3, figsize=(15,5))
metrics = ['F1-Score','ROC-AUC','Recall']
colors  = ['#3498db','#e74c3c','#2ecc71']
for ax, metric, color in zip(axes, metrics, colors):
    vals = results_df[metric].sort_values(ascending=False)
    bars = ax.bar(range(len(vals)), vals.values, color=color, edgecolor='black', linewidth=0.7, alpha=0.85)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(vals.index, rotation=35, ha='right', fontsize=8)
    ax.set_title(f'Model Comparison – {metric}', fontsize=11, fontweight='bold')
    ax.set_ylim(0,1.05)
    for bar, val in zip(bars, vals.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/plots/06_model_comparison.png', dpi=150)
plt.close()
print("\n[SAVED] 06_model_comparison.png")

# ── ROC Curves ────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8,6))
colors_roc = ['#e74c3c','#3498db','#2ecc71','#e67e22','#9b59b6','#1abc9c']
for (name, model), color in zip(models.items(), colors_roc):
    y_prob = model.predict_proba(X_test)[:,1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = results[name]['ROC-AUC']
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})', color=color, linewidth=2)
ax.plot([0,1],[0,1],'k--', linewidth=1)
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate', fontsize=11)
ax.set_title('ROC Curves – All Models', fontsize=13, fontweight='bold')
ax.legend(fontsize=9, loc='lower right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('/home/claude/plots/07_roc_curves.png', dpi=150)
plt.close()
print("[SAVED] 07_roc_curves.png")

# ── Confusion Matrices ────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(14,9))
axes = axes.flatten()
for ax, (name, model) in zip(axes, models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['No Fail','Fail'], yticklabels=['No Fail','Fail'],
                linewidths=0.5, annot_kws={'size':12})
    ax.set_title(name, fontsize=10, fontweight='bold')
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
plt.suptitle('Confusion Matrices – All Models', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('/home/claude/plots/08_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()
print("[SAVED] 08_confusion_matrices.png")

# ── Feature Importance (Random Forest) ───────────────────────────────────────
rf_model = models['Random Forest']
feature_names = ['Type','Air Temp','Process Temp','Rot Speed','Torque',
                 'Tool Wear','Temp Diff','Power Proxy','Wear×Torque']
importances = rf_model.feature_importances_
fi_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
fi_df = fi_df.sort_values('Importance', ascending=True)

fig, ax = plt.subplots(figsize=(8,5))
colors_fi = ['#e74c3c' if v > fi_df['Importance'].median() else '#3498db'
             for v in fi_df['Importance']]
bars = ax.barh(fi_df['Feature'], fi_df['Importance'], color=colors_fi,
               edgecolor='black', linewidth=0.6)
ax.set_title('Feature Importance – Random Forest', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance Score')
for bar, val in zip(bars, fi_df['Importance']):
    ax.text(bar.get_width()+0.001, bar.get_y()+bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig('/home/claude/plots/09_feature_importance.png', dpi=150)
plt.close()
print("[SAVED] 09_feature_importance.png")

# ── Tool wear vs failure scatter ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8,5))
colors_scatter = {0:'#2ecc71', 1:'#e74c3c'}
for cls in [0,1]:
    sub = df[df['Machine failure']==cls]
    ax.scatter(sub['Tool wear [min]'], sub['Torque [Nm]'],
               c=colors_scatter[cls], alpha=0.3, s=10,
               label=f'Failure={cls}')
ax.set_xlabel('Tool Wear [min]', fontsize=11)
ax.set_ylabel('Torque [Nm]', fontsize=11)
ax.set_title('Tool Wear vs Torque – Coloured by Failure', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('/home/claude/plots/10_wear_torque_scatter.png', dpi=150)
plt.close()
print("[SAVED] 10_wear_torque_scatter.png")

print("\n\n====== ALL DONE ======")
print(results_df.to_string())
