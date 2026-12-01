# Report: Multi-Class Text Classification for Topic Assignment

## 1. Problem and approach

The task is to build a supervised NLP system that assigns one of several topic
labels to a document. Topic modeling is often unsupervised, but the assignment
specifies an **annotated corpus** and supervised algorithms, so the practical
framing is **multi-class text classification**: learn a mapping from text to
labels, then apply it to unseen documents.

The system is composed of five stages:

1. **Data collection** — a labeled corpus of text–tag pairs.
2. **Preprocessing** — normalize text, remove stop words, stem/lemmatize, encode as TF-IDF.
3. **Training** — several supervised classifiers, fitted on the training split only.
4. **Evaluation** — held-out metrics, confusion matrix, and progressive tests on growing subsets.
5. **Deployment demo** — classify unseen news, academic and social-media texts via a CLI.

Keeping steps 2–3 inside a scikit-learn `Pipeline` is deliberate: the vocabulary
and IDF weights are learned from training data only, which avoids data leakage.

## 2. Data

- **Corpus:** 20 Newsgroups (`sklearn.datasets.fetch_20newsgroups`), a standard
  benchmark of **11,314 training** and **7,532 test** documents across
  **20 topic classes**.
- **Metadata removal:** headers, footers and quoted text were stripped. Without
  this, a model can cheat by reading the `Newsgroups:` header instead of the body.
- **Labels:** the original newsgroup names are used directly as topics.

## 3. Preprocessing and encoding

For each document: lowercase → alphabetic tokenization (tokens of length ≥ 2) →
remove scikit-learn's English stop-word list → Porter stemming (or WordNet
lemmatization in the comparison) → TF-IDF encoding over unigrams and bigrams
(`min_df=2`, `max_df=0.85`, sublinear TF, `max_features=60000`). TF-IDF was chosen
over raw counts because it downweights ubiquitous words that carry little topic
signal, and it suits sparse linear models.

## 4. Models

| Model | Rationale |
|---|---|
| Multinomial Naive Bayes | Fast, strong baseline for word-count-like features |
| Linear SVM | Well suited to high-dimensional sparse text; strong margin-based classifier |
| Logistic Regression | Probabilistic, interpretable alternative |

All models use fixed random seeds for reproducibility.

## 5. Experiments and results

### 5.1 Preprocessing comparison (20% of the training corpus, Naive Bayes)

| Preprocessing | Accuracy | Weighted F1 | Fit time (s) |
|---|---:|---:|---:|
| Raw TF-IDF (no custom preprocessing) | 0.5794 | 0.5624 | 2.72 |
| Stop words removed | 0.6275 | 0.6162 | 1.62 |
| Stop words + stemming | 0.6348 | 0.6222 | 10.97 |
| Stop words + lemmatization | 0.6252 | 0.6127 | 3.70 |

On a 20% training subset, removing stop words gives the biggest jump. Stemming
adds a small additional gain over stop-word removal alone in this run, while
lemmatization is slightly behind stemming (and would need a properly installed
WordNet corpus to be fully fair).

### 5.2 Full-data model comparison

| Model | Accuracy | Weighted F1 | Macro F1 | Train time (s) |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.6977 | 0.6892 | 0.6757 | 13.55 |
| Linear SVM | 0.6972 | **0.6954** | **0.6849** | 14.84 |
| Logistic Regression | 0.6932 | 0.6919 | 0.6810 | 24.91 |

The best model by weighted F1 was **Linear SVM** (0.6954). Naive Bayes edges it
slightly on raw accuracy, but SVM has the best weighted and macro F1, which
better reflects balanced performance across the 20 classes. The full per-class
report is saved in `results/metrics.json`, and the confusion matrix is in
`results/confusion_matrix.png`.

### 5.3 Progressive evaluation (learning curves)

Each model was retrained on stratified subsets of the training corpus (5%, 10%,
25%, 50%, 100%) and evaluated on the **same** untouched test set.

| Model | 565 (5%) | 1,131 (10%) | 2,828 (25%) | 5,657 (50%) | 11,314 (100%) |
|---|---:|---:|---:|---:|---:|
| Naive Bayes (Acc / F1) | 0.5147 / 0.5040 | 0.5754 / 0.5640 | 0.6447 / 0.6328 | 0.6757 / 0.6645 | 0.6977 / 0.6892 |
| Linear SVM (Acc / F1) | 0.5187 / 0.5131 | 0.5765 / 0.5718 | 0.6398 / 0.6401 | 0.6710 / 0.6677 | 0.6972 / 0.6954 |
| Logistic Regression (Acc / F1) | 0.5216 / 0.5143 | 0.5777 / 0.5733 | 0.6387 / 0.6397 | 0.6719 / 0.6698 | 0.6932 / 0.6919 |

**Interpretation:** All three models improve steadily as the training set grows,
with the biggest gains between 5% and 25% and diminishing returns after 50%.
This is the expected learning-curve shape: early data supplies most of the
vocabulary/feature coverage, while later data mostly refines decision boundaries.
Logistic Regression and SVM have slightly better small-data F1, while Naive
Bayes catches up on accuracy at full scale. The curve also shows that more data
still helps at 100%, suggesting the ceiling has not been reached.

## 6. Cross-genre classification

The saved pipeline was applied to five unseen documents: two news-style articles,
one academic abstract, and two social-media posts (see
`experiments/demo_classify.py`). Results are in `results/domain_predictions.json`.

| Domain | Sample | Expected hint | Predicted | Confidence |
|---|---|---|---|---:|
| News article | space_mission | sci.space | sci.space | 0.58 |
| Academic abstract | medical_trial | sci.med | sci.med | 0.35 |
| Social media post | gpu_driver_rant | comp.graphics | comp.sys.ibm.pc.hardware | 0.12 |
| Social media post | crypto_tweet | sci.crypt | sci.crypt | 0.22 |
| News article | politics_budget | talk.politics.misc | sci.space | 0.08 |

The system correctly classified 3/5 samples. The misses are informative: the GPU
post was mapped to a neighboring computer-hardware class (low confidence), and
the short politics sample had very weak confidence and was misclassified, which
is plausible because the training corpus is 1990s Usenet text rather than modern
news or social posts. This is exactly why the assignment asks to test different
text types — it exposes domain shift and short-document ambiguity, not just test
accuracy on the same distribution.

## 7. Limitations and future work

- 20 Newsgroups contains 1990s Usenet posts; its vocabulary differs from modern
  news/social text, which explains some cross-genre errors.
- Short documents provide little lexical evidence, so confidence scores are lower.
- Future work: transformer encoders (e.g., BERT), active learning (Schröder et al.,
  2021), and POS-based features in the spirit of Schulman & Barbosa (2018).

## 8. References

- Jurafsky, D. & Martin, J. (2013). *Speech and Language Processing* (2nd ed.). Pearson.
- Schröder, C., Müller, L., Niekler, A., & Potthast, M. (2021). Small-Text: Active Learning for Text Classification in Python.
- Schulman, A. & Barbosa, S. (2018). Text Genre Classification Using only Parts of Speech. *CSCI 2018*.

Repository: `https://github.com/Chijiaku/topic-modeling-nlp-project` (not published yet; local repo prepared under that name)
