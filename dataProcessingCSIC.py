import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix
from scipy.sparse import hstack

# === Параметры ===
N_COMPONENTS = 512
NGRAM_RANGE = (3, 5)
MODEL_DIR = Path("modelFiles")
MODEL_DIR.mkdir(exist_ok=True)

BASE_DIR = Path(r"C:\Users\sasha\PycharmProjects\BcWork ML fun\dataset")
TRAIN_PATH = BASE_DIR / "csic2010_train_prepared.csv"
TEST_PATH = BASE_DIR / "csic2010_test_prepared.csv"

# === Загрузка данных ===
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

# === Фичи уровня строки ===
def add_features(df):
    df["url_depth"] = df["url"].str.count("/").fillna(0)
    df["body_len"] = df["body"].fillna("").str.len()
    df["has_eq"] = df["body"].fillna("").str.contains("=").astype(int)
    df["has_script"] = df["text"].str.contains(r"(script|select|union|../)", regex=True).astype(int)
    return df

print(f"N_COMPONENTS: #{N_COMPONENTS}")
train_df = add_features(train_df)
test_df = add_features(test_df)

# === Целевые переменные ===
X_train_text = train_df["text"]
X_test_text = test_df["text"]
y_train = train_df["label"]
y_test = test_df["label"]

extra_features_train = train_df[["url_depth", "body_len", "has_eq", "has_script"]].values
extra_features_test = test_df[["url_depth", "body_len", "has_eq", "has_script"]].values

# === TF-IDF ===
tfidf = TfidfVectorizer(analyzer="char", ngram_range=NGRAM_RANGE)
X_train_tfidf = tfidf.fit_transform(X_train_text)
X_test_tfidf = tfidf.transform(X_test_text)

joblib.dump(tfidf, MODEL_DIR / "tfidf_vectorizer.joblib")

# === SVD Reduction ===
svd = TruncatedSVD(n_components=N_COMPONENTS, random_state=42)
X_train_svd = svd.fit_transform(X_train_tfidf)
X_test_svd = svd.transform(X_test_tfidf)
joblib.dump(svd, MODEL_DIR / "svd_transformer.joblib")

# === Объединение признаков ===
X_train_full = np.hstack([X_train_svd, extra_features_train])
X_test_full = np.hstack([X_test_svd, extra_features_test])

# === МОДЕЛИ ===
models = [
    ("svd_logreg", LogisticRegression(class_weight="balanced", max_iter=1000, solver="liblinear")),
    ("svd_svm", LinearSVC(class_weight="balanced", max_iter=1000))
]

results = []

for name, clf in models:
    print(f"\n=== Обучение модели: {name} ===")
    clf.fit(X_train_full, y_train)
    joblib.dump(clf, MODEL_DIR / f"{name}.joblib")

    if name == "svd_logreg":
        probas = clf.predict_proba(X_test_full)[:, 1]
        for threshold in [0.5, 0.4, 0.35, 0.3]:
            y_pred = (probas >= threshold).astype(int)
            print(f"\n--- LogisticRegression @ threshold={threshold} ---")
            print(classification_report(y_test, y_pred))
            print("Confusion Matrix:")
            print(confusion_matrix(y_test, y_pred))

            df_pred = pd.DataFrame({
                "id": test_df["id"],
                "true_label": y_test,
                "predicted_label": y_pred,
                "match": y_pred == y_test,
                "model": f"{name}_thr_{threshold}"
            })
            results.append(df_pred)
    else:
        y_pred = clf.predict(X_test_full)
        print("\n--- SVM (fixed threshold) ---")
        print(classification_report(y_test, y_pred))
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        df_pred = pd.DataFrame({
            "id": test_df["id"],
            "true_label": y_test,
            "predicted_label": y_pred,
            "match": y_pred == y_test,
            "model": name
        })
        results.append(df_pred)

# === Сохранение результатов ===
final_df = pd.concat(results, ignore_index=True)
final_df.to_csv(MODEL_DIR / "svd_models_predictions.csv", index=False, encoding="utf-8")
print("\n✅ Все результаты сохранены в:", MODEL_DIR / "svd_models_predictions.csv")
