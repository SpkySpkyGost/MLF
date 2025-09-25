#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time, json, re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score

# === конфиг ===
'''

TF-IDF, which stands for Term Frequency-Inverse Document Frequency, 
is a numerical statistic that reflects the importance of 
a word in a document relative to a collection of documents (corpus). 
It's a commonly used technique in information retrieval and natural language processing 
to assess how relevant a word is to a document

TF-IDF по символьным n-граммам
NGRAM_RANGE = (3, 5)

Берём текст запроса как цепочку символов и режем на к
ороткие кусочки длиной 3–5 символов (n-граммы).
TF-IDF даёт каждому кусочку вес: 
чем чаще кусочек встречается в данном запросе и чем реже —
 в остальных, тем он «характернее» и получает больший вес.
Почему по символам? Так ловятся странные 
подпоследовательности вроде ../, <script, union даже если они спрятаны внутри мусора.

'''
RANDOM_STATE = 42
N_COMPONENTS = 512
NGRAM_RANGE = (3, 5)
TFIDF_KW = dict(analyzer="char", ngram_range=NGRAM_RANGE, min_df=2, max_df=0.995)

TARGET_RECALL_1 = 0.90          # целевой Recall для класса 1
CLASS_WEIGHT_1  = 4             # вес класса 1 (подбери 2..6)
N_ESTIMATORS    = 800           # деревья (600..1000 разумно)
MAX_DEPTH       = None          # None или 30
MIN_SAMPLES_LEAF = 1
MAX_FEATURES    = "sqrt"        # или 0.3

BASE_DIR = Path(r"C:\Users\sasha\PycharmProjects\BcWork ML fun\dataset")
TRAIN_PATH = BASE_DIR / "csic2010_train_prepared.csv"
TEST_PATH  = BASE_DIR / "csic2010_test_prepared.csv"
MODEL_DIR  = Path("modelFiles"); MODEL_DIR.mkdir(exist_ok=True)

TEXT_COL = "text"
NUM_COLS = [
    "url_len","url_depth","url_has_query","param_count","pct_encoded_ratio",
    "body_len","has_eq","digit_ratio","special_ratio","entropy",
    "has_traversal","has_sql","has_xss","has_cmd"
]

_pct_re = re.compile(r"%[0-9a-fA-F]{2}")
'''
https://habr.com/ru/articles/791130/
Но на самом деле формула Шеннона ясно показывает: 
чем больше в сообщении информации, 
тем более оно бессистемно.

А) Энтропия события равна 0, если его вероятность равна 1 (100%);

Б) Энтропия двух независимых событий равна сумме энтропий этих событий;

В) Энтропия максимальна, если все события равновероятны.

Что же такое энтропия по Шеннону? 
Мера неопределённости (непредсказуемости, неожиданности) 
появления символа. Мера равномерности распределения случайной величины. 
Среднее значение количества информации в сообщении. Количество информации, 
приходящейся на одно элементарное сообщение источника. 
Разница между информацией, содержащейся в сообщении, 
и той частью информации, которая точно известна в сообщении.
Минимальное количество битов, необходимое для передачи сообщения. Средняя скорость, 
с которой производит информацию стохастический источник информации. 
Сумма взвешенных по вероятностям логарифмических вероятностей события.

А информацию Шеннон определил как снятую неопределённость – 
результат выбора одного варианта из числа возможных, 
уменьшение количества рассматриваемых вариантов (разнообразия).

Это ортогональный (языконезависимый) сигнал к TF-IDF: 
TF-IDF ловит конкретные подстроки (../, <script, union), 
а энтропия — “структурную” необычность!!!

Значение entropy просто идёт в блок численных фич.

RandomForest комбинирует его с остальными (длины, доли спецсимволов, has_sql/xss/...) и учится понимать, 
при каких значениях энтропии и сопутствующих признаках возрастает риск класса 1.

H=−(∑Pb*log2*Pb)_entropy


Информационную энтропию в нашем обобщении можно определить как меру взаимной различимости контрфактических 
(альтернативных, возможных) состояний физической системы или исходов определённого события.
'''
def _entropy(s: str) -> float:
    if not s: return 0.0
    b = s.encode("utf-8", "ignore")
    if not b: return 0.0
    arr = np.frombuffer(b, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    p = counts[counts>0] / arr.size
    return float(-(p * np.log2(p)).sum())

def _ratio(s: str, pred) -> float:
    if not s: return 0.0
    n = len(s)
    return sum(1 for c in s if pred(c)) / n if n else 0.0

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    url  = df.get("url",  "").fillna("").astype(str)
    body = df.get("body", "").fillna("").astype(str)
    txt  = df.get("text", "").fillna("").astype(str).str.lower()

    df["url_len"] = url.str.len()
    df["url_depth"] = url.str.count("/")
    df["url_has_query"] = url.str.contains(r"\?", regex=True).astype(int)
    df["param_count"] = url.str.count("&") + body.str.count("&")
    df["pct_encoded_ratio"] = url.apply(lambda s: len(_pct_re.findall(s)) / max(len(s), 1))

    df["body_len"] = body.str.len()
    df["has_eq"] = body.str.contains("=").astype(int)
    df["digit_ratio"]   = body.apply(lambda s: _ratio(s, str.isdigit))
    df["special_ratio"] = body.apply(lambda s: _ratio(s, lambda c: not c.isalnum()))
    df["entropy"] = body.apply(_entropy)

    df["has_traversal"] = txt.str.contains(r"\.\./").astype(int)
    df["has_sql"] = txt.str.contains(r"(?:select|union|sleep|or\s+1=1|--)", regex=True).astype(int)
    df["has_xss"] = txt.str.contains(r"(?:<script|javascript:|onerror|onload|<img)", regex=True).astype(int)
    df["has_cmd"] = txt.str.contains(r"(?:;|&&|\|)", regex=True).astype(int)
    return df

'''
Сжатие признаков (Truncated SVD)
После TF-IDF признаков очень много. 
SVD «сжимает» текстовую часть до 512 «тем/направлений», 
чтобы оставить главное и убрать шум и дубли.
Думай как прожатие фото: детали остаются, 
размер меньше, работать быстрее и стабильнее.
'''
def build_pipeline():
    text_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_KW)),
        ("svd",   TruncatedSVD(n_components=N_COMPONENTS, random_state=RANDOM_STATE)),
    ])
    # RF не требует скейлинга чисел
    feats = ColumnTransformer([
        ("text", text_pipe, TEXT_COL),
        ("num",  "passthrough", NUM_COLS),
    ], remainder="drop")

    '''
    Классификатор Random Forest

    Это «лес» из 800 разных деревьев решений. Каждое дерево учится 
    на случайной подвыборке и видит случайную часть признаков, 
    поэтому деревья разные и не переобучаются одинаково.
    При предсказании деревья «голосуют», и мы берём среднюю вероятность «атака».
    class_weight={1:4} говорит модели: ошибки на классе 1 (атаки) важнее, 
    старайся их находить даже ценой большего числа ложных срабатываний.
    
    '''
    rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features=MAX_FEATURES,
        class_weight={0:1, 1:CLASS_WEIGHT_1},
        n_jobs=-1,
        random_state=RANDOM_STATE
    )

    return Pipeline([("feats", feats), ("clf", rf)])

def find_threshold_for_recall(y_true, y_prob, target_recall=0.90):
    '''
    Базовый порог 0.5

    Модель выдаёт число 0..1 — насколько это похоже на атаку.
    Если ≥ 0.5 — считаем атакой, иначе норм. Это стартовая, «по умолчанию», отсечка.

    8) Подбор порога под целевой Recall класса 1

    Наша цель — ловить не меньше 90% атак (Recall₁=0.9).
     Для этого мы двигаем порог вниз, пока доля пойманных атак не достигнет цели.
    Компромисс: ниже порог → меньше пропущенных атак (лучше recall),
    но больше ложных тревог (хуже precision).

    Скрипт находит первый порог, где цель выполнена, и его печатает.

    '''
    # пройдёмся по всем уникальным порогам (от высоких к низким)
    # и найдём минимальный порог, при котором recall(1) >= target
    order = np.argsort(-y_prob)
    #y_true_sorted = y_true[order]
    y_prob_sorted = y_prob[order]

    #tp = 0
    fn_total = (y_true == 1).sum()
    best_thr = 0.5
    best_rec = 0.0

    # перебор порогов только по позициям, где класс=1 (ускоряем)
    # но в целом можно и по всем уникальным вероятностям
    unique_probs = np.unique(y_prob_sorted)
    for thr in unique_probs[::-1]:  # от 1.0 к 0.0
        y_pred = (y_prob >= thr).astype(int) #we got bool here,check how it will work without int later
        # recall = TP / (TP + FN)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        rec = tp / fn_total if fn_total else 0.0
        if rec >= target_recall:
            best_thr = float(thr)
            best_rec = float(rec)
            break
    return best_thr, best_rec

def eval_at_threshold(y_true, y_prob, thr):
    y_pred = (y_prob >= thr).astype(int)
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, average=None, labels=[0,1])
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    return acc, p, r, f1, sup, cm, y_pred

def main():
    t0 = time.time()
    train_df = pd.read_csv(TRAIN_PATH)
    test_df  = pd.read_csv(TEST_PATH)

    for col in ("text","label"):
        if col not in train_df.columns or col not in test_df.columns:
            raise ValueError(f"Отсутствует колонка '{col}' в train/test CSV")

    train_df = add_features(train_df.copy())
    test_df  = add_features(test_df.copy())

    y_train = train_df["label"].astype(int).values
    y_test  = test_df["label"].astype(int).values


    pipe = build_pipeline()

    print("\n=== Training svd_rf ===")
    pipe.fit(train_df, y_train)

    # Сохраняем модель
    model_path = MODEL_DIR / "svd_rf.joblib"
    joblib.dump(pipe, model_path)

    # Прогнозы: базовый порог 0.5
    y_prob = pipe.predict_proba(test_df)[:, 1]
    y_pred_def = (y_prob >= 0.5).astype(int) #Я МОГУ ЛЮТО ПОСОСАТЬ ЗА ТАКОЕ ОКРУГЛЕНИЕ

    '''
    Метрики, которые печатаются

    Accuracy — какая доля предсказаний вообще верна.
    
    Precision/Recall/F1 для каждого класса:
    
    Precision₁: из всех «сработок» на атаку сколько реально атак.
    
    Recall₁: из всех реальных атак сколько нашли.
    
    F1 — баланс precision и recall.
    
    Confusion matrix — табличка «истина vs предсказание» (TP/FP/FN/TN), 
    чтобы видеть типичные ошибки.
    '''
    print("\n--- Metrics @ threshold=0.50 ---")
    print("Accuracy:", f"{accuracy_score(y_test, y_pred_def):.4f}")
    print(classification_report(y_test, y_pred_def, digits=4))
    print("Confusion Matrix [rows=true 0/1, cols=pred 0/1]:")
    print(confusion_matrix(y_test, y_pred_def, labels=[0,1]))

    # Подбираем порог под целевой Recall₁
    thr, rec = find_threshold_for_recall(y_test, y_prob, TARGET_RECALL_1)
    print(f"\n>>> Selected threshold for target recall₁={TARGET_RECALL_1:.2f}: {thr:.4f} (achieved recall₁={rec:.4f})")

    acc, p, r, f1, sup, cm, y_pred_tuned = eval_at_threshold(y_test, y_prob, thr)
    print("\n--- Metrics @ tuned threshold ---")
    print("Accuracy:", f"{acc:.4f}")
    print(classification_report(y_test, y_pred_tuned, digits=4))
    print("Confusion Matrix [rows=true 0/1, cols=pred 0/1]:")
    print(cm)

    # сохраняем артефакты
    preds_df = pd.DataFrame({
        "id": test_df["id"] if "id" in test_df.columns else np.arange(len(y_test)),
        "true_label": y_test,
        "proba_1": y_prob,
        "pred_default": y_pred_def,
        "pred_tuned": y_pred_tuned
    })
    preds_path = MODEL_DIR / "svd_rf_predictions.csv"
    preds_df.to_csv(preds_path, index=False, encoding="utf-8")

    meta = {
        "threshold": thr,
        "target_recall_1": TARGET_RECALL_1,
        "class_weight": {0:1, 1:CLASS_WEIGHT_1},
        "n_estimators": N_ESTIMATORS,
        "max_depth": MAX_DEPTH,
        "min_samples_leaf": MIN_SAMPLES_LEAF,
        "max_features": MAX_FEATURES,
        "n_components_svd": N_COMPONENTS,
        "ngram_range": list(NGRAM_RANGE),
        "tfidf_min_df": TFIDF_KW["min_df"],
        "tfidf_max_df": TFIDF_KW["max_df"]
    }
    with open(MODEL_DIR / "svd_rf_threshold.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Saved model: {model_path}")
    print(f"✅ Saved predictions: {preds_path}")
    print(f"✅ Saved threshold/meta: {MODEL_DIR / 'svd_rf_threshold.json'}")
    print(f"⏱  Total elapsed: {round(time.time() - t0, 2)} sec")

if __name__ == "__main__":
    main()
