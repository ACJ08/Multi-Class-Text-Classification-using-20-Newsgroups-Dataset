# Multi-Class Text Classification using 20 Newsgroups Dataset

A machine learning and NLP project that builds an end-to-end text classification pipeline using the **20 Newsgroups Dataset** to classify documents across **20 categories** and evaluate performance across multiple supervised learning models.

## Project Overview

This project explores text preprocessing, feature engineering, model evaluation, interpretability, and category abstraction using traditional machine learning techniques.

The workflow includes:

* Dataset analysis and semantic grouping
* TF-IDF feature engineering
* Metadata extraction from raw documents
* Multi-model training and benchmarking
* Error analysis and confusion analysis
* Super-category classification
* N-gram hypothesis space comparison

## Dataset

**20 Newsgroups Dataset**

* 18,846 text documents
* 20 topic categories
* Loaded using `sklearn.datasets.fetch_20newsgroups`

## Tech Stack

* Python
* scikit-learn
* NumPy
* TF-IDF Vectorization
* Matplotlib
* Sparse Matrices

## Features

### Data Preparation

* Class distribution analysis
* Stratified sampling
* 70/15/15 train-validation-test split

### Feature Engineering

* TF-IDF vectorization

  * max_features = 10,000
  * ngram_range = (1,2)
  * min_df = 2
  * max_df = 0.95
* Metadata extraction:

  * Document length
  * Average word length

### Models Evaluated

* Logistic Regression (OVR)
* SGD Classifier
* Random Forest

## Results

### 20-Class Classification

| Model               | Macro-F1 | Weighted-F1 |
| ------------------- | -------: | ----------: |
| Logistic Regression |    0.609 |       0.623 |
| SGD Classifier      |    0.525 |           — |
| Random Forest       |    0.551 |           — |

### Super-Category Classification (6 Classes)

| Model               |  Macro-F1 | Weighted-F1 |
| ------------------- | --------: | ----------: |
| Logistic Regression |     0.698 |       0.742 |
| SGD Classifier      | **0.726** |   **0.753** |
| Random Forest       |     0.588 |       0.626 |

## Key Findings

* Linear models outperformed Random Forest on sparse TF-IDF representations.
* Topic confusion mostly occurred between semantically related classes.
* Reducing classes improved classification performance.
* Unigram TF-IDF generalized slightly better than bi-grams in this experiment.

## Repository Structure

```
├── data/
├── notebooks/
├── src/
├── figures/
├── README.md
└── requirements.txt
```

## Future Improvements

* Transformer-based text classification (BERT)
* Hyperparameter tuning
* Topic modeling
* Explainable AI techniques
* Deployment as an inference API
