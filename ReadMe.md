# Predicting Sitcom Laughter from Dialogue

Can a model tell from the script alone whether a line of sitcom dialogue gets a laugh? This project embeds multi-turn dialogue from *The Big Bang Theory* with **BERT** and **Sentence-BERT** and trains classifiers to predict whether the scene ends in a laugh track.

*Final project for CS 5990 Natural Language Processing, University of Vermont, by Cooper Sullivan and Giles Lemmon.*

## Data

The data comes from the **Multimodal Humor Dataset** (Patro et al., WACV 2021), included in [`data/big_bang_theory/`](data/big_bang_theory/). We use seasons 1–5 with a 5-turn dialogue context: **13,663 dialogues**, each labelled *humour* (followed by laughter) or *non-humour*. The classes are imbalanced, with 82.6% humour.

> B. N. Patro et al., "Multimodal Humor Dataset: Predicting Laughter Tracks for Sitcoms," *WACV 2021*.

## Approach

1. **Preprocessing:** join each dialogue's five turns into one sequence, with a separator token between turns.
2. **Embeddings:** encode each dialogue with
   - BERT (`bert-base-uncased`, 768-d [CLS] vector)
   - Sentence-BERT (`all-MiniLM-L6-v2`, 384-d)

   The embeddings are cached in [`bert_embeddings/`](bert_embeddings/).
3. **Exploration:** reduce the embeddings with PCA to 2-D and 3-D to see how the two classes separate.
4. **Classifiers**, on a stratified 70/30 split:
   - Random forest, with 5-fold cross-validation and a 40-iteration randomized hyperparameter search
   - Logistic regression baseline
   - A feed-forward neural network in PyTorch
   - Each with and without **SMOTE** oversampling to handle the class imbalance
5. **Unseen shows:** add laugh tracks to subtitle scripts the model has never seen (see below).

## Results

All scores are on the held-out test set of 4,099 dialogues.

| Embedding | Model | Test accuracy | ROC AUC |
|---|---|---|---|
| BERT | Logistic regression | 82.8% | 0.773 |
| BERT | Random forest (tuned) | 83.9% | 0.795 |
| S-BERT | Random forest (tuned) | 85.0% | 0.802 |
| **S-BERT + SMOTE** | **Random forest (tuned)** | **85.9%** | **0.837** |

- **Sentence-BERT beat classic BERT** with the tuned random forest, even though its embeddings are half the size. A likely reason is that embeddings trained for sentence similarity capture dialogue-level meaning better than a single [CLS] token.
- **SMOTE oversampling** gave the best overall model. It also traded some accuracy for better recall on the minority non-humour class (up to 0.61 with logistic regression).
- Humour detection from text alone is hard: always guessing "humour" scores 82.6%. The best model's AUC of 0.84 shows it learned a real signal beyond that, despite never seeing delivery, timing or facial expressions.

<img src="figures/S_BERT_2d_pca.png" width="550">

The full reports, with classification reports, ROC/PR curves, confusion matrices and k-fold results, are in [`trained_models/random_forest/final/`](trained_models/random_forest/final/).

## Adding laugh tracks to unseen shows

As a fun generalisation test, [`main.py`](main.py) takes subtitles from episodes outside the training data and slides a 5-line window over the script. After every line the model predicts is funny, it inserts `[HILARIOUS AUDIENCE LAUGHTER]`. [`subtitle_processing_util.py`](subtitle_processing_util.py) cleans raw `.srt` subtitles into one line of dialogue per row first.

```
Hey, Harvey, I-I'm kind of thirsty.
What do you say we go inside first a-and have a cold drink?

[HILARIOUS AUDIENCE LAUGHTER]

Good idea.
```
*The Honeymooners*, S1E37 (1955)

Generated scripts for *The Honeymooners* and *Young Sheldon* are in [`data/subtitles/`](data/subtitles/) (`*_cleaned_funny.txt`).

## Running it

```bash
pip install -r requirements.txt
```

Run each script from the repository root:

Trained models and cached embeddings are included, so you can start with the demo:

```bash
# Add laugh tracks to an unseen episode's script (writes data/subtitles/<script>_funny.txt)
python main.py

# Classify example dialogue with the saved BERT and S-BERT random forests
python use_trained_random_forest_model.py
```

To retrain from scratch:

```bash
# Random forests (BERT and S-BERT embeddings, SMOTE, k-fold + randomized search).
# Reports, ROC/PR curves and confusion matrices go to trained_models/random_forest/sandbox/
python create_train_random_forest_model.py

# PyTorch feed-forward classifier (saves trained_models/pytorch_model/trained_weights.pt)
python torch_model.py

# Recompute the BERT / S-BERT embeddings and PCA plots (slow)
python word_embeddings.py
```

## Layout

```
main.py                               add laugh tracks to unseen subtitle scripts
subtitle_processing_util.py           clean .srt subtitles into dialogue lines
corpus_utils.py                       load and flatten dialogues from the dataset JSON
word_embeddings.py                    BERT / S-BERT embeddings and PCA visualisation
create_train_random_forest_model.py   random forest + logistic regression training and reports
torch_model.py, dialog_dataloader.py  PyTorch classifier
use_trained_random_forest_model.py    classify new dialogue with a saved random forest
constants.py                          labels, paths and parameters
trained_models/                       saved random forests, PyTorch weights and reports
bert_embeddings/                      cached embeddings
figures/                              PCA plots
data/big_bang_theory/                 Multimodal Humor Dataset
data/subtitles/                       unseen-show scripts and generated laugh tracks
```
