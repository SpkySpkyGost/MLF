ML-based Intrusion Detection

This project contains a machine learning pipeline for network traffic / web request classification.
The goal is to distinguish between benign and malicious requests (SQLi, command injection etc.).

Project structure

* dataset/ → raw JSON datasets (*_detection_packet_train.json, *_test.json, *_label.json).

* processed/ → preprocessed CSVs with labels (*_train_prepared.csv, *_test_prepared.csv, *_label_map.json).

* modelFiles/ → trained models, predictions, metadata (model.joblib, predictions.csv, meta.json).

Feature Engineering

* TF-IDF over character n-grams (3–5).

* Truncated SVD for dimensionality reduction.

* Custom features: URL length, entropy, digits ratio, presence of SQL/XSS/command patterns, etc.

Model Training

* Random Forest classifier with class weighting.

* Binary datasets → tuned threshold to achieve target recall.

Outputs

* model.joblib → saved trained pipeline.

* predictions.csv → predictions on test set.

* meta.json → metadata (class map, thresholds, recall, mode).

* BERT files in the index folder (u will need 'pdfs' folder with files to train BERT)
