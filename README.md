# Multi-Class Text Classification for Topic Assignment

An NLP system that assigns a topic label to unseen documents. It covers the full
pipeline requested in the course assignment: corpus collection, preprocessing
(stop words + stemming/lemmatization + TF-IDF encoding), supervised training,
held-out evaluation, progressive evaluation on growing subsets of the corpus,
and a command-line classifier for new documents from different text genres.

## Repository structure

```
src/
  data.py          # 20 Newsgroups loader + hand-written cross-domain samples
  preprocessing.py # tokenizer, stop-word removal, stemming/lemmatization, TF-IDF
  models.py        # Naive Bayes / Linear SVM / Logistic Regression pipelines
  evaluation.py    # metrics, plots, progressive learning-curve evaluation, softmax
  predict.py       # CLI for classifying raw text
experiments/
  run_experiments.py # preprocessing comparison, model comparison, learning curves
  demo_classify.py   # classify news / academic / social-media samples
report/report.md   # written analysis of the experiments
results/           # generated JSON metrics, plots, and saved model (gitignored artifacts can be committed)
```

## Setup

Requires Python 3.10+ (tested on 3.15).

```bash
uv venv --python 3.15 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Or with plain pip:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the 20 Newsgroups corpus (~14 MB) into
`~/scikit_learn_data/` via scikit-learn; later runs are offline.
For full WordNet lemmatization, run once:

```bash
.venv/bin/python -m nltk.downloader wordnet
```

If WordNet is unavailable, the analyzer gracefully falls back to Porter stemming
(this is recorded in the report).

## Running

```bash
# Full experiment suite (writes results/metrics.json, plots, best_model.joblib)
.venv/bin/python experiments/run_experiments.py

# Classify sample documents from news / academic / social-media genres
.venv/bin/python experiments/demo_classify.py

# Classify your own document
.venv/bin/python -m src.predict "NASA announced a new mission to Mars today."
.venv/bin/python -m src.predict --file path/to/article.txt
```

## Method summary

- **Corpus:** 20 Newsgroups, 20 topic classes; `train`/`test` splits provided by
  the dataset (11,314 / 7,532 documents). Headers, footers and quotes are
  stripped so classification is based on the message body only.
- **Preprocessing:** lowercasing, alphabetic tokenization, English stop-word
  removal, Porter stemming (with a lemmatization variant tested), TF-IDF with
  unigrams+bigrams, `min_df=2`, `max_df=0.85`, sublinear term frequency.
- **Models:** Multinomial Naive Bayes, Linear SVM, Logistic Regression; all
  trained inside a scikit-learn `Pipeline` to prevent train/test leakage.
- **Evaluation:** accuracy, weighted/macro precision, recall and F1 on the
  untouched test split; confusion matrix; explicit comparison of preprocessing
  variants; learning curves at 5%, 10%, 25%, 50% and 100% of the training data.
- **Cross-genre check:** five unseen documents (news article, academic abstract,
  and social-media posts) are classified with the saved model.

See `report/report.md` for the measured results and interpretation.
