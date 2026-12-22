# Spam and Ham Detection using Machine Learning

A text-classification project that predicts whether a message is **spam** or **ham** (legitimate).

## Model
- Text representation: TF-IDF (unigrams and bigrams)
- Classifier: Multinomial Naive Bayes
- Evaluation: accuracy, spam precision, spam recall, spam F1-score, classification report, confusion matrix
- Interface: Streamlit

## 1. Dataset

Download the UCI SMS Spam Collection dataset:
https://archive.ics.uci.edu/dataset/228/sms+spam+collection

Place the original tab-separated file named `SMSSpamCollection` in `dataset/`.

Alternatively, place a CSV named `spam.csv` in `dataset/`. It should have either:
- columns `label` and `message`, or
- columns `v1` and `v2` (the common Kaggle format), or
- the label in the first column and message in the second column.

Labels must be `ham` and `spam`.

## 2. Install dependencies

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 3. Train and evaluate

From the project root:

```bash
python train.py
```

This creates:
- `model/spam_classifier.pkl`
- `model/metrics.json`
- `model/class_distribution.png`
- `model/confusion_matrix.png`

## 4. Run the Streamlit app

```bash
streamlit run app.py
```

Open the local address printed by Streamlit (normally http://localhost:8501).

## 5. Project files

- `train.py`: loads data, cleans text, trains, evaluates, and saves the model.
- `notebook/spam_detection.ipynb`: notebook version of the workflow.
- `app.py`: interactive prediction interface.
- `dataset/`: place the downloaded dataset here.
- `model/`: generated model and evaluation artifacts.

## Notes
- The model's probabilities are estimates, not guarantees.
- The model is a learning project and should not be treated as a security filter.
- The dataset contains SMS messages. For email-specific classification, use a suitable labelled email dataset and retrain the model.
