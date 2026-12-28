# Fake News Detection

Classifying news articles as fake or real with NLP preprocessing, TF-IDF features and seven classical machine learning models. The best one, a Linear SVM, reaches about 97% accuracy on held-out test data.

## Files

| File | Description |
|---|---|
| `fake_news.ipynb` | Full workflow: cleaning, EDA, preprocessing, training, tuning, evaluation |
| `fake_news_model.pkl` | Tuned Linear SVM (`C=2`) |
| `tfidf_vectorizer.pkl` | Fitted TF-IDF vectorizer |
| `requirements.txt` | Python dependencies |

## Dataset

The project uses WELFake: 72,134 articles with a title, text and label, or 63,678 after removing duplicates. The CSV is 245 MB, over GitHub's file limit, so it is not in this repo. Search for "WELFake" on [Kaggle](https://www.kaggle.com/search?q=WELFake) or [Zenodo](https://zenodo.org/search?q=WELFake) and save it as `WELFake_Dataset.csv` next to the notebook.

### Label meaning

**In this CSV, `1` = fake and `0` = real.** The notebook's text, charts and reports name them the other way round. The data shows the correct direction: of 21,164 articles with a Reuters dateline, 21,161 are labelled `0`.

When reading the notebook, swap the "Fake News" and "Real News" names. Accuracy and macro-averaged scores are unaffected.

## Method

1. **Cleaning:** fill missing titles and text, drop duplicates.
2. **EDA:** class balance, title and article length, frequent words, word clouds.
3. **Preprocessing:** join title and text, lowercase, strip HTML, URLs and non-letters, tokenize, remove stopwords (keeping *no*, *not*, *nor*), lemmatize.
4. **Split:** 80/20, stratified.
5. **Features:** TF-IDF on unigrams and bigrams, 50,000 features, fitted on training data only.
6. **Models:** seven classifiers compared by macro F1. Gradient Boosting uses 300 TruncatedSVD components.
7. **Tuning:** 3-fold grid search on the best model.

## Results

Test set of 12,736 articles, default settings, macro-averaged:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Linear SVM** | **0.9728** | **0.9725** | **0.9725** | **0.9725** |
| Passive Aggressive | 0.9699 | 0.9698 | 0.9695 | 0.9697 |
| Logistic Regression | 0.9622 | 0.9619 | 0.9620 | 0.9619 |
| XGBoost | 0.9603 | 0.9592 | 0.9611 | 0.9600 |
| Random Forest | 0.9407 | 0.9416 | 0.9389 | 0.9400 |
| Gradient Boosting | 0.9108 | 0.9100 | 0.9100 | 0.9100 |
| Naive Bayes | 0.8854 | 0.8840 | 0.8865 | 0.8848 |

Grid search chose `C=2`. That saved model scores 0.9715 accuracy and 0.9712 macro F1 on the test set, slightly below the default `C=1`.

## Setup

```bash
git clone https://github.com/nani42346/Fake-News-Detection-NLP.git
cd Fake-News-Detection-NLP
pip install -r requirements.txt
jupyter notebook fake_news.ipynb
```

The notebook was run on Python 3.14. Gradient Boosting took about 75 minutes to train; skip that cell and remove the model from the later cells for a quicker run.

## Predict with the saved model

This does not need the dataset. Input must go through the same preprocessing as the training data.

```python
import re
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for package in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
    nltk.download(package, quiet=True)

model = joblib.load("fake_news_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

stop_words = set(stopwords.words("english")) - {"no", "not", "nor"}
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = re.sub(r"<.*?>", " ", text.lower())
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    tokens = nltk.word_tokenize(text)
    return " ".join(lemmatizer.lemmatize(w) for w in tokens if w not in stop_words)

title = "Your headline"
article = "Your article text"

label = model.predict(tfidf.transform([preprocess(title + " " + article)]))[0]
print("Fake" if label == 1 else "Real")
```

## Limitations

- The model learns writing style and source cues; it does not check facts. Reuters datelines appear almost only in real articles, so scores on other sources may be lower.
- The articles are mostly US political news in English.
- Treat predictions as a signal, not a verdict.
