# Sentiment Classification & Resume Extractor (Objective 2)

A comprehensive natural language processing (NLP) and machine learning project demonstrating:
1. **Sentiment Classification on Custom Dataset**: Automating text preprocessing, feature representations (Bag of Words, TF-IDF), baseline evaluation (TextBlob), and training of multiple advanced classifiers (Naive Bayes, SVM, Random Forest) on the IMDB reviews dataset, along with visualizations of model benchmarks.
2. **Programmatic Resume Extractor**: Extracting structured fields (Name, Email, Phone, Skills, Education) from unstructured resume texts and outputting clean JSON payloads.

---

## 📊 Sentiment Classification Benchmarks

Using a stratified sample of 10,000 reviews from the IMDB dataset (50% positive, 50% negative) split into an `80% train / 20% test` configuration, we evaluated several classifier configurations:

| Model | Representation | Accuracy | Weighted F1-Score |
| :--- | :--- | :---: | :---: |
| **TextBlob Baseline** | Rule-based (Unsupervised) | 69.15% | 67.07% |
| **Naive Bayes** | Bag of Words | 84.00% | 83.99% |
| **Naive Bayes** | TF-IDF | 84.95% | 84.95% |
| **SVM (LinearSVC)** | Bag of Words | 81.40% | 81.40% |
| **SVM (LinearSVC)** | **TF-IDF** | **85.35%** | **85.35%** |
| **Random Forest** | Bag of Words | 82.90% | 82.90% |
| **Random Forest** | TF-IDF | 83.05% | 83.05% |

### Key Findings
- **Support Vector Machine (Linear SVM) using TF-IDF representation** yielded the highest classification accuracy and F1-score of **85.35%**.
- TF-IDF word representation consistently outperformed Bag of Words across all supervised classifiers, as it accounts for global word frequency to down-weight common non-sentimental words.

---

## 📈 Performance Visualizations
All performance plots are dynamically saved during execution in the `visualizations/` directory:
- **`model_accuracy_comparison.png`**: Horizontal bar plot showing the side-by-side accuracy comparison.
- **`confusion_matrix_svm_tf-idf.png`**: Confusion matrix heatmap of our top SVM model.

---

## 📂 Repository Structure & Files

- **`download_dataset.py`**: Automated script to download the IMDB dataset CSV from Google Drive.
- **`sentiment_classifier.py`**: Production NLP pipeline containing:
  - Text normalization, regex cleaning (URLs/HTML), tokenization, stopword filtering, and lemmatization using NLTK.
  - TF-IDF & Bag of Words vectorizers.
  - Training, evaluating, and generating Seaborn comparison charts.
  - Interactive prediction mode.
- **`sentiment_classification.ipynb`**: Fully-documented Jupyter Notebook containing rich cell breakdowns, theory explanations, and inline Seaborn heatmaps.
- **`resume_extractor.py`**: Regular expression and keyword parser to parse raw profiles into structured data schemas.
- **`output.json`**: Extracted output matching the target schema.
- **`visualizations/`**: Compiled output performance charts and confusion matrices.
- **`.gitignore`**: Excludes python cache files and the massive raw dataset from being tracked in git.

---

## 🚀 How to Run Locally

### 1. Install Dependencies
```bash
pip install pandas numpy scikit-learn nltk textblob matplotlib seaborn
```

### 2. Download the Dataset
```bash
python download_dataset.py
```

### 3. Run the ML Classification Pipeline
```bash
python sentiment_classifier.py
```

### 4. Run the Resume Extractor
```bash
python resume_extractor.py
```
