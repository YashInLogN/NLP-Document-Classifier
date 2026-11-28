# BBC News Document Classifier

A PyTorch NLP project that classifies BBC news articles into five topic categories. The current baseline uses a trainable word embedding, masked average pooling, and a linear classification layer.

> **Project status:** The BBC embedding-based baseline is implemented, evaluated, saved, and demonstrated in a notebook. BiLSTM, Transformer/BERT experiments, and a user-facing application are planned; they are not part of the current working model yet.

## Results

On the saved notebook run, the model achieved **95.53% test accuracy (406/425 articles)**. The test set contains 425 articles and was held out from training and validation.

| Category | Precision | Recall | F1-score | Test articles |
|---|---:|---:|---:|---:|
| Business | 0.89 | 0.96 | 0.92 | 101 |
| Entertainment | 0.99 | 0.93 | 0.96 | 74 |
| Politics | 0.95 | 0.95 | 0.95 | 81 |
| Sport | 1.00 | 1.00 | 1.00 | 100 |
| Tech | 0.97 | 0.91 | 0.94 | 69 |
| **Macro average** | **0.96** | **0.95** | **0.95** | **425** |
| **Weighted average** | **0.96** | **0.96** | **0.96** | **425** |

The notebook also reports **97.65% validation accuracy** and **100% training accuracy** for this run. The gap between training and validation performance suggests the model fits the training set closely; validation and test scores are the more useful indicators of generalization.

## Dataset and preprocessing

The project uses `data/raw/bbc-text.csv`, containing BBC news article text and category labels. After text normalization and removal of duplicate normalized articles, 2,123 examples remain. The data is split with stratification into:

- Training: 1,273 articles
- Validation: 425 articles
- Test: 425 articles

Text is lowercased, punctuation is replaced with spaces, and repeated whitespace is normalized. The vocabulary is built from the training split only. Articles are converted to token IDs, truncated to 512 tokens, and padded with a dedicated padding ID. Words outside the training vocabulary use an unknown-word ID.

The CSV is expected at the path above. Before redistributing the dataset, document its original source and check the applicable usage and redistribution terms.

## Model

The current classifier follows this pipeline:

1. A trainable embedding maps token IDs to 64-dimensional vectors.
2. A padding mask excludes padded positions from the average.
3. Mean pooling produces one vector per article.
4. A linear layer returns scores for the five categories: business, entertainment, politics, sport, and tech.

The notebook trains with cross-entropy loss and Adam using mini-batches. The saved baseline uses 10 epochs, a batch size of 32, and a fixed random seed for model initialization.

## Run the notebook

Create and activate a virtual environment, then install the notebook dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install torch pandas scikit-learn matplotlib jupyter
jupyter lab
```

Open `notebooks/06_bbc_dataset.ipynb` and run its cells from top to bottom. The notebook covers data inspection, preprocessing, vocabulary creation, training, validation, test evaluation, checkpoint saving/loading, and a sample prediction.

## Saved model

The notebook saves a checkpoint to `models/bbc_text_classifier.pt`. It contains the model state, vocabulary, category mappings, and configuration needed to reconstruct the classifier. The `BBCTextClassifier` class and matching preprocessing steps in the notebook are required when loading and using the checkpoint.

## Repository contents

```text
data/raw/bbc-text.csv                 BBC text dataset
notebooks/06_bbc_dataset.ipynb        Implemented baseline workflow
models/bbc_text_classifier.pt         Saved model checkpoint
src/                                  Model and workflow learning modules
app/app.py                            Reserved for a future application
```

Other notebooks and source modules document the broader learning path. The working, evaluated end-to-end classifier is currently in `notebooks/06_bbc_dataset.ipynb`.

## Limitations and next steps

- This is a small dataset-specific baseline; performance may differ on newer articles, other publishers, or text outside the BBC dataset.
- The model truncates each article after 512 tokens, so later content is ignored.
- The reported confidence is the model's softmax score and is not a guarantee of correctness or a calibrated probability.
- Review the data source and redistribution terms before publishing the dataset file.
- Planned work includes a prediction interface, a BiLSTM comparison, and Transformer/BERT experiments.

## Author

Yash Chaudhary
