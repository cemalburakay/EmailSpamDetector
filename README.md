# Email Spam Detector

A machine learning model that classifies emails as **spam** or **not spam** using TF-IDF text features and logistic regression.

## How it works

1. **Load data:** reads `emails.csv` with pandas. The `text` column is the email body and `spam` is the label (1 = spam, 0 = not spam).
2. **Split:** 70% train / 30% test, stratified so both sets keep the same spam ratio (`random_state=42`).
3. **Vectorize:** `TfidfVectorizer` with English stop words removed and a 3,000-term vocabulary, fit on the training set only to avoid data leakage.
4. **Balance classes:** `RandomUnderSampler` from imbalanced-learn undersamples the majority class in the training set.
5. **Train:** `LogisticRegression(max_iter=1000)`.
6. **Evaluate:** prints accuracy and a classification report (precision, recall, F1) on the test set.

## Results

| Metric | Not spam | Spam |
|---|---|---|
| Precision | 1.00 | 0.93 |
| Recall | 0.98 | 1.00 |
| F1-score | 0.99 | 0.96 |

**Accuracy:** 98.2% on a held-out test set of 1,719 emails (1,308 not spam, 411 spam).

## Dataset

Download `emails.csv` from the [Spam Email Dataset on Kaggle](https://www.kaggle.com/datasets/jackksoncsie/spam-email-dataset) and place it next to `emailspam.py`. The file needs a `text` column and a `spam` column.

## Run it

```bash
pip install -r requirements.txt
python emailspam.py
```

## Tech

Python, pandas, scikit-learn, imbalanced-learn

## Possible improvements

- Compare against Naive Bayes and a linear SVM
- Tune the vocabulary size and add bigrams
- Save the trained model and add a small script to classify a new email
