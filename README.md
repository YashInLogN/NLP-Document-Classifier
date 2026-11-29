# BBC News Category Classifier

A PyTorch NLP project that classifies a news article into one of five BBC topic categories: **business, entertainment, politics, sport, or tech**.

**Live demo:** [textit.streamlit.app](https://textit.streamlit.app)
**GitHub repository:** [YashInLogN/NLP-Document-Classifier](https://github.com/YashInLogN/NLP-Document-Classifier)

The deployed baseline uses a trainable word embedding, padding-aware mean pooling, and a linear classification layer. It predicts the article's topic; it does not verify whether the article's claims are true.

## Project status

- The embedding baseline has been trained and evaluated, its checkpoint is used by the prediction code, and the Streamlit app is deployed.
- The BiLSTM and Transformer/BERT notebooks and model modules are part of the repository's ongoing experiments and learning work. The deployed app currently uses the embedding baseline.
- Preprocessing tests are present. Further automated tests for checkpoint loading and prediction, broader robustness checks, and model comparisons remain useful next steps.

## Dataset and preprocessing

The project uses `data/raw/bbc-text.csv`, which contains article text and category labels. The saved workflow normalizes article text and removes duplicate normalized articles, leaving **2,123 articles** from the original 2,225 records. It then makes a stratified split:

| Split | Articles |
|---|---:|
| Training | 1,273 |
| Validation | 425 |
| Test | 425 |

Preprocessing lowercases text, replaces punctuation with spaces, and normalizes whitespace. The vocabulary is built from the training set only. Words are converted to IDs, sequences are truncated to 512 tokens, and padding uses a dedicated ID. Words missing from the training vocabulary map to an unknown-word ID.

## Model

1. A trainable embedding maps each token ID to a 64-dimensional vector.
2. A padding mask excludes padded positions from the average.
3. Mean pooling creates one vector for each article.
4. A linear layer produces scores for the five categories.

The saved notebook run used cross-entropy loss, Adam, a batch size of 32, and 10 training epochs.

## Evaluation results

In the saved run in `notebooks/06_bbc_dataset.ipynb`, the model correctly classified **406 of 425 held-out test articles (95.53% accuracy)**. Validation accuracy was 97.65%; training accuracy was 100%. The training score is higher than the held-out scores, so validation and test results are the better indicators of generalization.

| Category | Precision | Recall | F1-score | Test articles |
|---|---:|---:|---:|---:|
| Business | 0.89 | 0.96 | 0.92 | 101 |
| Entertainment | 0.99 | 0.93 | 0.96 | 74 |
| Politics | 0.95 | 0.95 | 0.95 | 81 |
| Sport | 1.00 | 1.00 | 1.00 | 100 |
| Tech | 0.97 | 0.91 | 0.94 | 69 |
| **Macro average** | **0.96** | **0.95** | **0.95** | **425** |
| **Weighted average** | **0.96** | **0.96** | **0.96** | **425** |

These figures describe the saved notebook run. Results may vary if the model is retrained or the data and preprocessing change.

## Run the app locally

Create a virtual environment, install the app dependencies, and start Streamlit from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

For the notebooks and development dependencies, install `requirements-dev.txt` instead:

```bash
python -m pip install -r requirements-dev.txt
jupyter lab
```

Open `notebooks/06_bbc_dataset.ipynb` for the saved end-to-end data preparation, training, validation, test evaluation, checkpoint, and sample prediction workflow.

## Checkpoint and prediction

The deployed prediction code loads `models/trained_bbc_text_classifier.pt`. The checkpoint contains the model weights, vocabulary, label mappings, and configuration needed to rebuild the classifier. Inference and text preprocessing are implemented in `src/training/predict.py`; the Streamlit interface is in the root-level `app.py`.

The app displays a softmax score for each category. These scores are useful for comparing the model's outputs, but they are **not calibrated probabilities** and do not guarantee that a prediction is correct.

## Repository layout

```text
app.py                              Streamlit prediction app
data/raw/bbc-text.csv               BBC article dataset
models/trained_bbc_text_classifier.pt
                                    Checkpoint loaded by the app
notebooks/                          PyTorch, NLP, and classifier notebooks
src/data/                           Data loading and preprocessing modules
src/models/                         Embedding, BiLSTM, BERT, and classifier modules
src/training/                       Training, evaluation, and prediction modules
tests/test_preprocessing.py         Preprocessing tests
requirements.txt                    App dependencies
requirements-dev.txt                Notebook and development dependencies
```

## Limitations and next steps

- The model was trained on BBC articles, so its performance on other publishers, newer reporting styles, or unrelated text may differ.
- Articles are truncated after 512 tokens; content after that point is ignored.
- Words outside the training vocabulary map to the unknown-word ID.
- The displayed softmax score is not calibrated and should not be interpreted as a guarantee of correctness.
- Expand automated coverage to checkpoint loading and prediction, assess errors on additional data, and compare the baseline with trained BiLSTM or pretrained Transformer models before reporting comparative results.
- Document the dataset's original source and check its applicable usage and redistribution terms before redistributing it.

## Project team

- Yash Chaudhary
- Rahul Bhardwaj
- Nikita Pancheshwar
