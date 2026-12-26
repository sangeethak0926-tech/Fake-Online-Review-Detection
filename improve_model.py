
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "fake_reviews_dataset.csv")

df = pd.read_csv(DATA)
df = df.drop_duplicates().copy()

df["text_"] = df["text_"].fillna("").astype(str)
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df = df.dropna(subset=["rating", "label"])

df["label"] = df["label"].astype(str).str.strip().str.upper()
df = df[df["label"].isin(["CG", "OR"])].copy()

# Target encoding
y = df["label"].map({"CG": 0, "OR": 1})

# TF-IDF text features
text = df["text_"]

# Numeric metadata
X_meta = df[["rating"]].copy()

X_train_text, X_test_text, X_train_meta, X_test_meta, y_train, y_test = train_test_split(
    text, X_meta, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# TF-IDF
vectorizer = TfidfVectorizer(
    max_features=2000,
    ngram_range=(1, 2),
    stop_words="english",
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train_text)
X_test_tfidf = vectorizer.transform(X_test_text)

# Scale rating
scaler = StandardScaler()
X_train_rating = scaler.fit_transform(X_train_meta)
X_test_rating = scaler.transform(X_test_meta)

# Combine text and rating
from scipy.sparse import hstack, csr_matrix

X_train = hstack([
    X_train_tfidf,
    csr_matrix(X_train_rating)
]).tocsr()

X_test = hstack([
    X_test_tfidf,
    csr_matrix(X_test_rating)
]).tocsr()

models = {
    "TFIDF KNN": KNeighborsClassifier(
        n_neighbors=5,
        weights="distance",
        metric="cosine",
        algorithm="brute",
        n_jobs=-1
    ),
    "TFIDF Decision Tree": DecisionTreeClassifier(
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42
    )
}

results = []

for name, model in models.items():

    print("\nTraining:", name)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, pred)
    precision = precision_score(y_test, pred, zero_division=0)
    recall = recall_score(y_test, pred, zero_division=0)
    f1 = f1_score(y_test, pred, zero_division=0)
    auc = roc_auc_score(y_test, prob)

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC-AUC  :", round(auc, 4))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

os.makedirs(os.path.join(BASE, "models"), exist_ok=True)

pd.DataFrame(results).to_csv(
    os.path.join(BASE, "tfidf_results.csv"),
    index=False
)
# SAVE BEST MODEL - TFIDF DECISION TREE

best_model = models["TFIDF Decision Tree"]

import joblib

joblib.dump(
    best_model,
    os.path.join(BASE, "models", "best_model.pkl")
)

joblib.dump(
    vectorizer,
    os.path.join(BASE, "models", "tfidf_vectorizer.pkl")
)

joblib.dump(
    scaler,
    os.path.join(BASE, "models", "rating_scaler.pkl")
)

print("\nBEST MODEL SAVED SUCCESSFULLY!")
print("Model: TFIDF Decision Tree")
print("Saved inside models folder")

