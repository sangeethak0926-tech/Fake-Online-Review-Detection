
import os
import re
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)

warnings.filterwarnings("ignore")

# -------------------------------------------------
# 1. PROJECT PATHS
# -------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "fake_reviews_dataset.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
GRAPH_DIR = os.path.join(BASE_DIR, "graphs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

# -------------------------------------------------
# 2. LOAD DATASET
# -------------------------------------------------

print("\n========== FAKE REVIEW DETECTION ==========")
print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)
print("Columns:", df.columns.tolist())

# Remove duplicate records
df = df.drop_duplicates().copy()

# Handle missing values
df["text_"] = df["text_"].fillna("").astype(str)
df["category"] = df["category"].fillna("Unknown").astype(str)
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df = df.dropna(subset=["rating", "label"])

df["label"] = df["label"].astype(str).str.strip().str.upper()

# Keep only required labels
df = df[df["label"].isin(["CG", "OR"])].copy()

print("\nCleaned Dataset Shape:", df.shape)
print("\nTarget Distribution:")
print(df["label"].value_counts())

print("\nCategory Count:", df["category"].nunique())

# -------------------------------------------------
# 3. TEXT CLEANING
# -------------------------------------------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


df["cleaned_text"] = df["text_"].apply(clean_text)

# -------------------------------------------------
# 4. FEATURE ENGINEERING
# -------------------------------------------------

def extract_features(row):

    raw = str(row["text_"])
    cleaned = row["cleaned_text"]

    total_chars = len(raw)

    uppercase_count = sum(1 for c in raw if c.isupper())

    uppercase_ratio = (
        uppercase_count / total_chars if total_chars > 0 else 0
    )

    repeated_chars = len(
        re.findall(r"(.)\1{2,}", raw)
    )

    return {
        "exclamation_count": raw.count("!"),
        "question_count": raw.count("?"),
        "period_count": raw.count("."),
        "uppercase_ratio": uppercase_ratio,
        "has_quotes": int(any(q in raw for q in ['"', "'", "“", "”"])),
        "ellipsis_count": raw.count("..."),
        "repeated_chars": repeated_chars,
        "has_digits": int(bool(re.search(r"\d", raw))),
        "text_length": len(cleaned),
        "word_count": len(cleaned.split()),
    }


feature_df = df.apply(
    lambda row: pd.Series(extract_features(row)),
    axis=1
)

df = pd.concat([df, feature_df], axis=1)

# -------------------------------------------------
# 5. CATEGORY AND TARGET ENCODING
# -------------------------------------------------

category_encoder = LabelEncoder()
df["category_encoded"] = category_encoder.fit_transform(df["category"])

# CG = Fake = 0
# OR = Genuine = 1

df["target"] = df["label"].map({
    "CG": 0,
    "OR": 1
})

FEATURES = [
    "exclamation_count",
    "question_count",
    "period_count",
    "uppercase_ratio",
    "has_quotes",
    "ellipsis_count",
    "repeated_chars",
    "has_digits",
    "text_length",
    "word_count",
    "rating",
    "category_encoded"
]

X = df[FEATURES].astype(float)
y = df["target"].astype(int)

print("\nTotal Features:", len(FEATURES))
print("Feature Names:", FEATURES)

# -------------------------------------------------
# 6. EDA VISUALIZATIONS
# -------------------------------------------------

print("\nGenerating visualizations...")

# Graph 1: Target Distribution - Pie Chart
plt.figure(figsize=(7, 6))
df["label"].value_counts().plot(
    kind="pie", autopct="%1.1f%%",
    startangle=90, labels=["Fake (CG)", "Genuine (OR)"]
)
plt.title("Fake vs Genuine Review Distribution")
plt.ylabel("")
plt.savefig(os.path.join(GRAPH_DIR, "01_target_pie.png"))
plt.close()

# Graph 2: Target Distribution - Bar Chart
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="label")
plt.title("Target Class Distribution")
plt.xlabel("Review Label")
plt.ylabel("Number of Reviews")
plt.savefig(os.path.join(GRAPH_DIR, "02_target_bar.png"))
plt.close()

# Graph 3: Rating by Label
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="rating", hue="label")
plt.title("Rating Distribution by Review Type")
plt.savefig(os.path.join(GRAPH_DIR, "03_rating_by_label.png"))
plt.close()

# Graph 4: Text Length Distribution
plt.figure(figsize=(8, 5))
sns.histplot(
    data=df, x="text_length", hue="label",
    bins=40, kde=True
)
plt.title("Text Length Distribution")
plt.savefig(os.path.join(GRAPH_DIR, "04_text_length.png"))
plt.close()

# Graph 5: Word Count Distribution
plt.figure(figsize=(8, 5))
sns.histplot(
    data=df, x="word_count", hue="label",
    bins=40, kde=True
)
plt.title("Word Count Distribution")
plt.savefig(os.path.join(GRAPH_DIR, "05_word_count.png"))
plt.close()

# Graph 6: Correlation Heatmap
plt.figure(figsize=(12, 9))
sns.heatmap(
    df[FEATURES].corr(),
    annot=True, cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "06_correlation.png"))
plt.close()

# Graph 7: Average Feature Heatmap
average_features = df.groupby("label")[FEATURES].mean()

plt.figure(figsize=(13, 5))
sns.heatmap(
    average_features,
    annot=True, cmap="YlGnBu", fmt=".2f"
)
plt.title("Average Features by Review Label")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "07_feature_heatmap.png"))
plt.close()

# Graph 8: Text Feature Boxplot
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="label", y="exclamation_count")
plt.title("Exclamation Count by Review Type")
plt.savefig(os.path.join(GRAPH_DIR, "08_exclamation.png"))
plt.close()

# -------------------------------------------------
# 7. TRAIN TEST SPLIT
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# -------------------------------------------------
# 8. MODEL CREATION
# -------------------------------------------------

knn = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", KNeighborsClassifier(
        n_neighbors=5,
        weights="distance",
        metric="minkowski",
        p=2,
        algorithm="auto",
        leaf_size=30,
        n_jobs=-1
    ))
])

decision_tree = DecisionTreeClassifier(
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42
)

# -------------------------------------------------
# 9. 5-FOLD CROSS VALIDATION
# -------------------------------------------------

print("\nRunning 5-Fold Cross Validation...")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

knn_cv = cross_val_score(
    knn, X_train, y_train,
    cv=cv, scoring="roc_auc", n_jobs=-1
)

dt_cv = cross_val_score(
    decision_tree, X_train, y_train,
    cv=cv, scoring="roc_auc", n_jobs=-1
)

print("KNN CV ROC-AUC:", round(knn_cv.mean(), 4),
      "+/-", round(knn_cv.std(), 4))

print("Decision Tree CV ROC-AUC:", round(dt_cv.mean(), 4),
      "+/-", round(dt_cv.std(), 4))

# -------------------------------------------------
# 10. MODEL TRAINING
# -------------------------------------------------

print("\nTraining KNN...")
knn.fit(X_train, y_train)

print("Training Decision Tree...")
decision_tree.fit(X_train, y_train)

# -------------------------------------------------
# 11. MODEL EVALUATION
# -------------------------------------------------

models = {
    "KNN": knn,
    "Decision Tree": decision_tree
}

results = []
predictions = {}

for name, model in models.items():

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    predictions[name] = (y_pred, y_prob)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

    print("\n==========", name, "==========")
    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC-AUC  :", round(auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=["Fake", "Genuine"],
        zero_division=0
    ))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d",
        cmap="Blues",
        xticklabels=["Fake", "Genuine"],
        yticklabels=["Fake", "Genuine"]
    )
    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(
        os.path.join(
            GRAPH_DIR,
            name.lower().replace(" ", "_") + "_confusion.png"
        )
    )
    plt.close()

# -------------------------------------------------
# 12. ROC CURVE
# -------------------------------------------------

plt.figure(figsize=(8, 6))

for name, (y_pred, y_prob) in predictions.items():

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.savefig(os.path.join(GRAPH_DIR, "11_roc_curve.png"))
plt.close()

# -------------------------------------------------
# 13. FEATURE IMPORTANCE
# -------------------------------------------------

importance = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": decision_tree.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nTop 7 Important Features:")
print(importance.head(7))

plt.figure(figsize=(9, 6))
sns.barplot(
    data=importance.head(7),
    x="Importance",
    y="Feature"
)
plt.title("Top 7 Feature Importance - Decision Tree")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "12_feature_importance.png"))
plt.close()

# -------------------------------------------------
# 14. MODEL PERFORMANCE COMPARISON
# -------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(BASE_DIR, "model_results.csv"),
    index=False
)

plt.figure(figsize=(10, 6))
results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
].plot(kind="bar", figsize=(10, 6))

plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "13_model_comparison.png"))
plt.close()

# -------------------------------------------------
# 15. SAVE MODELS AND ENCODERS
# -------------------------------------------------

joblib.dump(knn, os.path.join(MODEL_DIR, "knn_model.pkl"))

joblib.dump(
    decision_tree,
    os.path.join(MODEL_DIR, "decision_tree_model.pkl")
)

joblib.dump(
    category_encoder,
    os.path.join(MODEL_DIR, "category_encoder.pkl")
)

joblib.dump(
    FEATURES,
    os.path.join(MODEL_DIR, "feature_names.pkl")
)

joblib.dump(
    importance,
    os.path.join(MODEL_DIR, "feature_importance.pkl")
)

# -------------------------------------------------
# 16. SAVE TRAINING INFORMATION
# -------------------------------------------------

with open(os.path.join(MODEL_DIR, "training_info.txt"), "w") as f:

    f.write("FAKE ONLINE REVIEW DETECTION\n")
    f.write("============================\n\n")

    f.write(f"Dataset records after cleaning: {len(df)}\n")
    f.write(f"Number of features: {len(FEATURES)}\n")
    f.write(f"Training records: {len(X_train)}\n")
    f.write(f"Testing records: {len(X_test)}\n\n")

    f.write("KNN CV ROC-AUC:\n")
    f.write(f"{knn_cv.mean():.4f} +/- {knn_cv.std():.4f}\n\n")

    f.write("Decision Tree CV ROC-AUC:\n")
    f.write(f"{dt_cv.mean():.4f} +/- {dt_cv.std():.4f}\n\n")

    f.write(results_df.to_string(index=False))
    f.write("\n\nTop 7 Features:\n")
    f.write(importance.head(7).to_string(index=False))

# -------------------------------------------------
# 17. FINAL RESULT
# -------------------------------------------------

best_model = results_df.sort_values(
    by="F1 Score", ascending=False
).iloc[0]

print("\n====================================")
print("BEST MODEL:", best_model["Model"])
print("BEST ACCURACY:", round(best_model["Accuracy"], 4))
print("BEST F1 SCORE:", round(best_model["F1 Score"], 4))
print("BEST ROC-AUC:", round(best_model["ROC-AUC"], 4))
print("====================================")

print("\nAll models saved successfully!")
print("All graphs saved in graphs folder!")
print("Training completed successfully!")
