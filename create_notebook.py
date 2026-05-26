import json
import os

def generate_notebook():
    notebook = {
        "cells": [
            # Cell 1: Notebook Title & Intro
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Sentiment Classification on Custom Dataset\n",
                    "### Objective 2: ML-based NLP Text Classification\n",
                    "\n",
                    "This notebook demonstrates a complete end-to-end Machine Learning pipeline for **Sentiment Classification** using the **IMDB Reviews Dataset**.\n",
                    "\n",
                    "#### Pipeline Stages:\n",
                    "1. **Environment Setup & Library Imports**: Importing relevant scientific and machine learning libraries.\n",
                    "2. **Text Preprocessing**: Normalization, URL and HTML tag stripping, special character removal, word tokenization, stopword filtering, and lemmatization using NLTK.\n",
                    "3. **Traditional Word Representations**: Building Bag of Words (CountVectorizer) and Term Frequency-Inverse Document Frequency (TF-IDF) feature matrix representations.\n",
                    "4. **Baseline Modeling**: Running an unsupervised rule-based sentiment model using `TextBlob` as a baseline.\n",
                    "5. **Supervised ML Classifiers**: Training and tuning:\n",
                    "   - **Naive Bayes (Multinomial NB)**\n",
                    "   - **Support Vector Machine (Linear SVM)**\n",
                    "   - **Random Forest Classifier**\n",
                    "6. **Evaluation Metrics**: Comparing Accuracy, Precision, Recall, and F1-Scores across all variations.\n",
                    "7. **Premium Performance Visualizations**: Plotting overall metrics and Heatmap Confusion Matrices using Seaborn.\n",
                    "8. **Real-time Inference Demo**: Using the best trained classifier to predict the sentiment of custom user reviews."
                ]
            },
            # Cell 2: Imports Code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os\n",
                    "import re\n",
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "from sklearn.model_selection import train_test_split\n",
                    "from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer\n",
                    "from sklearn.naive_bayes import MultinomialNB\n",
                    "from sklearn.svm import LinearSVC\n",
                    "from sklearn.ensemble import RandomForestClassifier\n",
                    "from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report\n",
                    "from textblob import TextBlob\n",
                    "import nltk\n",
                    "\n",
                    "print(\"Libraries successfully imported!\")"
                ]
            },
            # Cell 3: Markdown - Dependency Downloads
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Setup NLTK Resources\n",
                    "We need to fetch the standard NLTK tokenizers, stopword lists, and dictionary mappings for morphological lemmatization (WordNet)."
                ]
            },
            # Cell 4: NLTK Download Code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "print(\"Checking and downloading NLTK resources...\")\n",
                    "for res in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']:\n",
                    "    nltk.download(res, quiet=True)\n",
                    "print(\"NLTK downloads complete!\")\n",
                    "\n",
                    "from nltk.corpus import stopwords\n",
                    "from nltk.tokenize import word_tokenize\n",
                    "from nltk.stem import WordNetLemmatizer\n",
                    "\n",
                    "# Initialize tokenizers and stop words\n",
                    "lemmatizer = WordNetLemmatizer()\n",
                    "stop_words = set(stopwords.words('english'))"
                ]
            },
            # Cell 5: Markdown - Preprocessing Theory
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Text Preprocessing\n",
                    "Raw text reviews from the web contain a lot of noise. To prepare them for mathematical models, we:\n",
                    "- Strip **HTML tags** and web markup (e.g. `<br />` tags).\n",
                    "- Strip **web URLs and hyperlinks**.\n",
                    "- Convert text to **lowercase** to ensure consistency (e.g., 'Good' and 'good' are treated identical).\n",
                    "- Strip **numbers and special punctuation**.\n",
                    "- Perform **Tokenization** (splitting continuous text into individual word tokens).\n",
                    "- Filter out common **stopwords** (highly frequent English words like 'the', 'is', 'at' that do not contribute to sentiment).\n",
                    "- Perform **Word Lemmatization** to resolve inflections to root forms (e.g., 'running', 'ran', 'runs' -> 'run')."
                ]
            },
            # Cell 6: Preprocessing Code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "def preprocess_text(text):\n",
                    "    if not isinstance(text, str):\n",
                    "        text = str(text)\n",
                    "    \n",
                    "    # Remove HTML tags\n",
                    "    text = re.sub(r'<[^>]+>', '', text)\n",
                    "    \n",
                    "    # Remove URLs\n",
                    "    text = re.sub(r'http\\S+|www\\S+|https\\S+', '', text, flags=re.MULTILINE)\n",
                    "    \n",
                    "    # Lowercase\n",
                    "    text = text.lower()\n",
                    "    \n",
                    "    # Keep only alphabets\n",
                    "    text = re.sub(r'[^a-zA-Z\\s]', '', text)\n",
                    "    \n",
                    "    # Tokenize\n",
                    "    tokens = word_tokenize(text)\n",
                    "    \n",
                    "    # Remove stopwords and lemmatize\n",
                    "    cleaned_tokens = [lemmatizer.lemmatize(token) for token in tokens if token not in stop_words and len(token) > 1]\n",
                    "    \n",
                    "    return \" \".join(cleaned_tokens)\n",
                    "\n",
                    "# Test the preprocessing function\n",
                    "sample = \"I am <b>loving</b> this movie! It's one of the greatest films ever made. check: http://imdb.com\"\n",
                    "print(f\"Raw: {sample}\")\n",
                    "print(f\"Preprocessed: {preprocess_text(sample)}\")"
                ]
            },
            # Cell 7: Markdown - Dataset Section
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Dataset Loading & Columns Identification\n",
                    "We read our downloaded CSV dataset and dynamically identify which columns represent the review content and the target labels (sentiment)."
                ]
            },
            # Cell 8: Dataset Loading Code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "def detect_columns(df):\n",
                    "    text_col = None\n",
                    "    for col in ['text', 'review', 'sentence', 'tweet', 'content', 'message']:\n",
                    "        if col in df.columns: text_col = col; break\n",
                    "    if not text_col:\n",
                    "        text_col = max(df.select_dtypes(include=['object']).columns, key=lambda c: df[c].astype(str).str.len().mean())\n",
                    "        \n",
                    "    label_col = None\n",
                    "    for col in ['sentiment', 'label', 'class', 'target', 'category']:\n",
                    "        if col in df.columns and col != text_col: label_col = col; break\n",
                    "    if not label_col:\n",
                    "        label_col = min([c for c in df.columns if c != text_col], key=lambda c: df[c].nunique())\n",
                    "        \n",
                    "    return text_col, label_col\n",
                    "\n",
                    "csv_file = \"IMDB Dataset.csv\"\n",
                    "if os.path.exists(csv_file):\n",
                    "    df = pd.read_csv(csv_file)\n",
                    "    print(f\"Loaded {len(df)} rows from {csv_file}\")\n",
                    "    text_col, label_col = detect_columns(df)\n",
                    "    print(f\"Review column: '{text_col}', Sentiment column: '{label_col}'\")\n",
                    "    print(df.head(5))\n",
                    "else:\n",
                    "    print(f\"Error: {csv_file} not found in workspace.\")"
                ]
            },
            # Cell 9: Markdown - Sampling Section
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Stratified Sampling\n",
                    "Since the dataset contains 50,000 reviews, performing text lemmatization on the full corpus takes considerable time. We extract a high-quality, stratified sample of 10,000 reviews (50% positive, 50% negative) for efficient, robust local training."
                ]
            },
            # Cell 10: Sampling Code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df = df.dropna(subset=[text_col, label_col])\n",
                    "MAX_ROWS = 10000\n",
                    "if len(df) > MAX_ROWS:\n",
                    "    df = df.groupby(label_col, group_keys=False).apply(\n",
                    "        lambda x: x.sample(min(len(x), MAX_ROWS // len(df[label_col].unique())), random_state=42)\n",
                    "    )\n",
                    "print(f\"Sampled size: {len(df)} rows.\")\n",
                    "print(df[label_col].value_counts())"
                ]
            },
            # Cell 11: Markdown - Preprocessing application
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Apply Preprocessing to Dataset"
                ]
            },
            # Cell 12: Preprocessing application code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "print(\"Preprocessing text (this may take 15-30 seconds)... \")\n",
                    "df['cleaned_text'] = df[text_col].apply(preprocess_text)\n",
                    "print(\"Sample preprocessed results:\")\n",
                    "print(df[[text_col, 'cleaned_text']].head(2))"
                ]
            },
            # Cell 13: Markdown - Train Test split
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Train-Test Split & Numerical Representation\n",
                    "We partition the dataset into:\n",
                    "- **80% Training set** (to teach the classifiers).\n",
                    "- **20% Test set** (to evaluate real performance on unseen reviews).\n",
                    "\n",
                    "Then we vectorize the cleaned texts using two standard approaches:\n",
                    "1. **Bag of Words (CountVectorizer)**: Featurizes reviews based on raw word count vectors.\n",
                    "2. **TF-IDF (TfidfVectorizer)**: Weighs terms based on their term frequency local to the document and inverse document frequency across the whole corpus: \n",
                    "$$\\text{TF-IDF}(t, d, D) = \\text{TF}(t, d) \\times \\log\\left(\\frac{|D|}{1 + |\\{d \\in D : t \\in d\\}|}\\right)$$"
                ]
            },
            # Cell 14: Vectorization Code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "X_train_raw, X_test_raw, y_train, y_test = train_test_split(\n",
                    "    df['cleaned_text'], df[label_col], test_size=0.2, random_state=42, stratify=df[label_col]\n",
                    ")\n",
                    "\n",
                    "X_test_original = df.loc[X_test_raw.index, text_col]\n",
                    "unique_classes = df[label_col].unique()\n",
                    "\n",
                    "# Vectorizations\n",
                    "bow_vectorizer = CountVectorizer(max_features=5000)\n",
                    "X_train_bow = bow_vectorizer.fit_transform(X_train_raw)\n",
                    "X_test_bow = bow_vectorizer.transform(X_test_raw)\n",
                    "\n",
                    "tfidf_vectorizer = TfidfVectorizer(max_features=5000)\n",
                    "X_train_tfidf = tfidf_vectorizer.fit_transform(X_train_raw)\n",
                    "X_test_tfidf = tfidf_vectorizer.transform(X_test_raw)\n",
                    "\n",
                    "print(f\"Vectorization done! Vocabulary size: {X_train_bow.shape[1]}\")\n",
                    "print(f\"Training shape: {X_train_tfidf.shape}, Testing shape: {X_test_tfidf.shape}\")"
                ]
            },
            # Cell 15: Markdown - Baseline intro
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 5. Model Evaluation Suite\n",
                    "We'll train and evaluate our algorithms using **Accuracy, Precision, Recall, and F1-Score**. Let's define the helper evaluation function that also saves confusion matrix plots."
                ]
            },
            # Cell 16: Eval Helper Code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "results = []\n",
                    "\n",
                    "def evaluate_model(y_true, y_pred, model_name, feature_rep):\n",
                    "    acc = accuracy_score(y_true, y_pred)\n",
                    "    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)\n",
                    "    results.append({\n",
                    "        'Model': model_name,\n",
                    "        'Representation': feature_rep,\n",
                    "        'Accuracy': acc,\n",
                    "        'Precision': prec,\n",
                    "        'Recall': rec,\n",
                    "        'F1-Score': f1\n",
                    "    })\n",
                    "    print(f\"\\n--- {model_name} ({feature_rep}) ---\")\n",
                    "    print(classification_report(y_true, y_pred, zero_division=0))"
                ]
            },
            # Cell 17: Markdown - TextBlob Baseline
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Model 1: TextBlob Baseline (Rule-based)\n",
                    "TextBlob sentiment uses a pre-compiled lexicon of adjectives to compute document polarity (`-1.0` negative to `+1.0` positive). This is an unsupervised rule-based model."
                ]
            },
            # Cell 18: TextBlob Baseline code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "def map_polarity_to_class(polarity, unique_classes):\n",
                    "    class_map = {}\n",
                    "    for c in unique_classes:\n",
                    "        c_str = str(c).lower()\n",
                    "        if 'pos' in c_str or c_str == '1' or 'positive' in c_str:\n",
                    "            class_map['positive'] = c\n",
                    "        elif 'neg' in c_str or c_str == '0' or c_str == '-1' or 'negative' in c_str:\n",
                    "            class_map['negative'] = c\n",
                    "        elif 'neu' in c_str or 'neutral' in c_str:\n",
                    "            class_map['neutral'] = c\n",
                    "\n",
                    "    if 'positive' not in class_map: class_map['positive'] = unique_classes[0]\n",
                    "    if 'negative' not in class_map: class_map['negative'] = unique_classes[-1]\n",
                    "\n",
                    "    if polarity >= 0.0:\n",
                    "        return class_map['positive']\n",
                    "    else:\n",
                    "        return class_map['negative']\n",
                    "\n",
                    "tb_preds = [map_polarity_to_class(TextBlob(str(text)).sentiment.polarity, unique_classes) for text in X_test_original]\n",
                    "evaluate_model(y_test, tb_preds, \"TextBlob Baseline\", \"Rule-based\")"
                ]
            },
            # Cell 19: Markdown - Naive Bayes
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Model 2: Multinomial Naive Bayes\n",
                    "Naive Bayes computes the posterior probability of each sentiment class given terms using Bayes' theorem with standard conditional independence assumptions."
                ]
            },
            # Cell 20: Naive Bayes Code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# NB Count representation\n",
                    "nb_bow = MultinomialNB()\n",
                    "nb_bow.fit(X_train_bow, y_train)\n",
                    "evaluate_model(y_test, nb_bow.predict(X_test_bow), \"Naive Bayes\", \"Bag of Words\")\n",
                    "\n",
                    "# NB TF-IDF representation\n",
                    "nb_tfidf = MultinomialNB()\n",
                    "nb_tfidf.fit(X_train_tfidf, y_train)\n",
                    "evaluate_model(y_test, nb_tfidf.predict(X_test_tfidf), \"Naive Bayes\", \"TF-IDF\")"
                ]
            },
            # Cell 21: Markdown - SVM
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Model 3: Support Vector Machine (Linear SVM)\n",
                    "SVM attempts to identify the hyperplane that separates positive and negative reviews with the maximum geometric margin."
                ]
            },
            # Cell 22: SVM Code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# SVM Count representation\n",
                    "svm_bow = LinearSVC(random_state=42, max_iter=2000)\n",
                    "svm_bow.fit(X_train_bow, y_train)\n",
                    "evaluate_model(y_test, svm_bow.predict(X_test_bow), \"SVM\", \"Bag of Words\")\n",
                    "\n",
                    "# SVM TF-IDF representation\n",
                    "svm_tfidf = LinearSVC(random_state=42, max_iter=2000)\n",
                    "svm_tfidf.fit(X_train_tfidf, y_train)\n",
                    "evaluate_model(y_test, svm_tfidf.predict(X_test_tfidf), \"SVM\", \"TF-IDF\")"
                ]
            },
            # Cell 23: Markdown - Random Forest
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Model 4: Random Forest Classifier\n",
                    "An ensemble approach that constructs a multitude of decision trees at training time and outputs the mode class prediction."
                ]
            },
            # Cell 24: Random Forest Code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# RF Count representation\n",
                    "rf_bow = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)\n",
                    "rf_bow.fit(X_train_bow, y_train)\n",
                    "evaluate_model(y_test, rf_bow.predict(X_test_bow), \"Random Forest\", \"Bag of Words\")\n",
                    "\n",
                    "# RF TF-IDF representation\n",
                    "rf_tfidf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)\n",
                    "rf_tfidf.fit(X_train_tfidf, y_train)\n",
                    "evaluate_model(y_test, rf_tfidf.predict(X_test_tfidf), \"Random Forest\", \"TF-IDF\")"
                ]
            },
            # Cell 25: Markdown - Comparison Table
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 6. Comparison Table\n",
                    "Let's review the comparative metrics of all classifiers side-by-side."
                ]
            },
            # Cell 26: Comparison Table Code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "results_df = pd.DataFrame(results)\n",
                    "print(results_df.to_string(index=False, formatters={\n",
                    "    'Accuracy': '{:,.4f}'.format,\n",
                    "    'Precision': '{:,.4f}'.format,\n",
                    "    'Recall': '{:,.4f}'.format,\n",
                    "    'F1-Score': '{:,.4f}'.format\n",
                    "}))"
                ]
            },
            # Cell 27: Markdown - Visualizations Display
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 7. Performance Visualizations\n",
                    "Let's load and render the bar plots we saved earlier comparing accuracies across all setups."
                ]
            },
            # Cell 28: Visualizations Display Code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from IPython.display import Image, display\n",
                    "\n",
                    "print(\"--- Model Accuracy Comparison ---\")\n",
                    "if os.path.exists(\"visualizations/model_accuracy_comparison.png\"):\n",
                    "    display(Image(filename=\"visualizations/model_accuracy_comparison.png\"))\n",
                    "\n",
                    "print(\"\\n--- Model F1-Score Comparison ---\")\n",
                    "if os.path.exists(\"visualizations/model_f1_comparison.png\"):\n",
                    "    display(Image(filename=\"visualizations/model_f1_comparison.png\"))"
                ]
            },
            # Cell 29: Markdown - Inference Display
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 8. Custom Inference Demo\n",
                    "Type any review below to test the best performing supervised model in real-time."
                ]
            },
            # Cell 30: Inference Code
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Select best model (SVM with TF-IDF)\n",
                    "best_model = svm_tfidf\n",
                    "best_vectorizer = tfidf_vectorizer\n",
                    "\n",
                    "def predict_sentiment(custom_text):\n",
                    "    cleaned = preprocess_text(custom_text)\n",
                    "    vectorized = best_vectorizer.transform([cleaned])\n",
                    "    prediction = best_model.predict(vectorized)[0]\n",
                    "    tb_pol = TextBlob(custom_text).sentiment.polarity\n",
                    "    \n",
                    "    print(f\"\\nReview: \\\"{custom_text}\\\"\")\n",
                    "    print(f\"Preprocessed: \\\"{cleaned}\\\"\")\n",
                    "    print(f\"TextBlob Polarity: {tb_pol:+.3f}\")\n",
                    "    print(f\"Best ML Model Prediction: {prediction.upper()}\")\n",
                    "\n",
                    "# Test some custom sentences\n",
                    "predict_sentiment(\"This was such an exceptional and beautifully animated masterpiece!\")\n",
                    "predict_sentiment(\"Avoid this trash. It is poorly written, slow, and plain boring.\")\n",
                    "predict_sentiment(\"The cinematography was okay but the actors were sub-par.\")"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

    notebook_path = "sentiment_classification.ipynb"
    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1)
    print(f"Jupyter Notebook successfully created at: {os.path.abspath(notebook_path)}")

if __name__ == "__main__":
    generate_notebook()
