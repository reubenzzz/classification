import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from textblob import TextBlob
import nltk

# Ensure NLTK resources are downloaded
print("Checking and downloading NLTK resources...")
for res in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']:
    try:
        nltk.download(res, quiet=True)
    except Exception as e:
        print(f"Warning downloading NLTK resource {res}: {e}")

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Initialize NLTK utilities
lemmatizer = WordNetLemmatizer()
try:
    stop_words = set(stopwords.words('english'))
except Exception:
    stop_words = set()

def preprocess_text(text):
    """
    Cleans, tokenizes, and lemmatizes raw text.
    """
    if not isinstance(text, str):
        text = str(text)
    
    # 1. Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    
    # 2. Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # 3. Lowercase
    text = text.lower()
    
    # 4. Remove special characters and numbers (keep only words and spaces)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # 5. Tokenize
    tokens = word_tokenize(text)
    
    # 6. Remove stopwords and lemmatize
    cleaned_tokens = [lemmatizer.lemmatize(token) for token in tokens if token not in stop_words and len(token) > 1]
    
    return " ".join(cleaned_tokens)

def detect_columns(df):
    """
    Dynamically detects the text column and label column in the dataframe.
    """
    print(f"Data columns found: {list(df.columns)}")
    
    # Detect text column
    text_col = None
    text_candidates = ['text', 'review', 'sentence', 'tweet', 'content', 'message', 'cleaned_text', 'phrase']
    for col in text_candidates:
        if col in df.columns:
            text_col = col
            break
    if not text_col:
        # Fallback to the object column with the longest average string length
        object_cols = df.select_dtypes(include=['object']).columns
        if len(object_cols) > 0:
            text_col = max(object_cols, key=lambda c: df[c].astype(str).str.len().mean())
        else:
            text_col = df.columns[0]
            
    # Detect label/sentiment column
    label_col = None
    label_candidates = ['sentiment', 'label', 'class', 'target', 'category', 'opinion', 'score']
    for col in label_candidates:
        if col in df.columns and col != text_col:
            label_col = col
            break
    if not label_col:
        # Fallback to a non-text column with the lowest unique values (cardinality)
        other_cols = [c for c in df.columns if c != text_col]
        if len(other_cols) > 0:
            label_col = min(other_cols, key=lambda c: df[c].nunique())
        else:
            raise ValueError("Could not automatically identify the label/sentiment column.")
            
    print(f"Detected Text Column: '{text_col}', Detected Label Column: '{label_col}'")
    return text_col, label_col

def map_polarity_to_class(polarity, unique_classes):
    """
    Dynamically maps continuous TextBlob polarity [-1.0, 1.0] to dataset classes.
    """
    class_map = {}
    for c in unique_classes:
        c_str = str(c).lower()
        if 'pos' in c_str or c_str == '1' or 'positive' in c_str:
            class_map['positive'] = c
        elif 'neg' in c_str or c_str == '0' or c_str == '-1' or 'negative' in c_str:
            class_map['negative'] = c
        elif 'neu' in c_str or 'neutral' in c_str:
            class_map['neutral'] = c

    # Fallbacks if class names are not easily matches
    if 'positive' not in class_map:
        class_map['positive'] = unique_classes[0]
    if 'negative' not in class_map:
        class_map['negative'] = unique_classes[-1] if len(unique_classes) > 1 else unique_classes[0]
    if 'neutral' not in class_map:
        class_map['neutral'] = unique_classes[1] if len(unique_classes) > 2 else None

    # Check if a neutral class is present in the dataset
    has_neutral = any('neu' in str(c).lower() for c in unique_classes)
    
    if has_neutral and class_map['neutral'] is not None:
        if polarity > 0.05:
            return class_map['positive']
        elif polarity < -0.05:
            return class_map['negative']
        else:
            return class_map['neutral']
    else:
        # Binary classification mapping
        if polarity >= 0.0:
            return class_map['positive']
        else:
            return class_map['negative']

def main():
    # Make sure output directories exist
    os.makedirs("visualizations", exist_ok=True)
    
    # 1. Locate dataset
    dataset_file = None
    for f in os.listdir("."):
        if f.endswith(".csv") or f.endswith(".xlsx") or f.endswith(".tsv"):
            if "download" not in f and "sentiment" in f.lower():
                dataset_file = f
                break
    
    if not dataset_file:
        # Check any CSV file if no specific sentiment file
        for f in os.listdir("."):
            if f.endswith(".csv"):
                dataset_file = f
                break
                
    if not dataset_file:
        print("Error: No dataset file (.csv, .xlsx, .tsv) found in workspace. Run download_dataset.py first!")
        return

    print(f"Loading dataset: {dataset_file}...")
    if dataset_file.endswith(".xlsx"):
        df = pd.read_excel(dataset_file)
    elif dataset_file.endswith(".tsv"):
        df = pd.read_csv(dataset_file, sep="\t")
    else:
        df = pd.read_csv(dataset_file)

    print(f"Successfully loaded {len(df)} rows.")
    
    # 2. Columns identification
    text_col, label_col = detect_columns(df)
    
    # Drop rows with missing text or labels
    df = df.dropna(subset=[text_col, label_col])
    print(f"Dataset size after dropping NaNs: {len(df)}")
    
    # Stratified sampling for large datasets to optimize training speed and resources
    MAX_ROWS = 10000
    if len(df) > MAX_ROWS:
        print(f"Dataset is large ({len(df)} rows). Sampling {MAX_ROWS} reviews (stratified by class) for quick execution...")
        df = df.groupby(label_col, group_keys=False).apply(
            lambda x: x.sample(min(len(x), MAX_ROWS // len(df[label_col].unique())), random_state=42)
        )
        print(f"Sampled size for training/evaluation: {len(df)} rows.")
    
    # Check class distributions
    unique_classes = df[label_col].unique()
    print("Class distribution:")
    print(df[label_col].value_counts())
    
    # 3. Text Preprocessing
    print("Preprocessing text reviews (cleaning, tokenization, lemmatization)...")
    df['cleaned_text'] = df[text_col].apply(preprocess_text)
    print("Preprocessing completed!")
    
    # 4. Train-Test Split (80% Train, 20% Test)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df['cleaned_text'], df[label_col], test_size=0.2, random_state=42, stratify=df[label_col]
    )
    print(f"Training set size: {len(X_train_raw)}, Testing set size: {len(X_test_raw)}")
    
    # Keep track of test raw texts for TextBlob baseline
    X_test_original = df.loc[X_test_raw.index, text_col]

    # 5. Feature Representation (Vectorization)
    print("Converting text to numerical representations...")
    # A. Bag of Words (CountVectorizer)
    bow_vectorizer = CountVectorizer(max_features=5000)
    X_train_bow = bow_vectorizer.fit_transform(X_train_raw)
    X_test_bow = bow_vectorizer.transform(X_test_raw)
    
    # B. TF-IDF
    tfidf_vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train_raw)
    X_test_tfidf = tfidf_vectorizer.transform(X_test_raw)
    print(f"Vocabulary size: {len(bow_vectorizer.get_feature_names_out())}")

    # 6. Evaluation Suite Definitions
    results = []

    def evaluate_model(y_true, y_pred, model_name, feature_rep):
        acc = accuracy_score(y_true, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
        results.append({
            'Model': model_name,
            'Representation': feature_rep,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1
        })
        print(f"\n--- {model_name} ({feature_rep}) ---")
        print(classification_report(y_true, y_pred, zero_division=0))
        
        # Save confusion matrix plot
        plt.figure(figsize=(6, 5))
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=unique_classes, yticklabels=unique_classes)
        plt.title(f'Confusion Matrix: {model_name} ({feature_rep})')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig(f"visualizations/confusion_matrix_{model_name.lower().replace(' ', '_')}_{feature_rep.lower()}.png", dpi=150)
        plt.close()

    # 7. Model 1: Baseline TextBlob Sentiment Analysis
    print("Evaluating TextBlob baseline on test set...")
    tb_preds = [map_polarity_to_class(TextBlob(text).sentiment.polarity, unique_classes) for text in X_test_original]
    evaluate_model(y_test, tb_preds, "TextBlob Baseline", "Rule-based")

    # 8. Model 2: Naive Bayes (MultinomialNB)
    print("Training Naive Bayes models...")
    nb_bow = MultinomialNB()
    nb_bow.fit(X_train_bow, y_train)
    evaluate_model(y_test, nb_bow.predict(X_test_bow), "Naive Bayes", "Bag of Words")

    nb_tfidf = MultinomialNB()
    nb_tfidf.fit(X_train_tfidf, y_train)
    evaluate_model(y_test, nb_tfidf.predict(X_test_tfidf), "Naive Bayes", "TF-IDF")

    # 9. Model 3: Support Vector Machine (LinearSVC)
    print("Training SVM models...")
    svm_bow = LinearSVC(random_state=42, max_iter=2000)
    svm_bow.fit(X_train_bow, y_train)
    evaluate_model(y_test, svm_bow.predict(X_test_bow), "SVM", "Bag of Words")

    svm_tfidf = LinearSVC(random_state=42, max_iter=2000)
    svm_tfidf.fit(X_train_tfidf, y_train)
    evaluate_model(y_test, svm_tfidf.predict(X_test_tfidf), "SVM", "TF-IDF")

    # 10. Model 4: Random Forest Classifier
    print("Training Random Forest models...")
    rf_bow = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_bow.fit(X_train_bow, y_train)
    evaluate_model(y_test, rf_bow.predict(X_test_bow), "Random Forest", "Bag of Words")

    rf_tfidf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_tfidf.fit(X_train_tfidf, y_train)
    evaluate_model(y_test, rf_tfidf.predict(X_test_tfidf), "Random Forest", "TF-IDF")

    # 11. Compile and Display Results Table
    results_df = pd.DataFrame(results)
    print("\n" + "="*50)
    print("               SUMMARY COMPARISON TABLE")
    print("="*50)
    print(results_df.to_string(index=False, formatters={
        'Accuracy': '{:,.4f}'.format,
        'Precision': '{:,.4f}'.format,
        'Recall': '{:,.4f}'.format,
        'F1-Score': '{:,.4f}'.format
    }))
    print("="*50)
    
    # Save results to CSV for notebook use
    results_df.to_csv("visualizations/model_results.csv", index=False)

    # 12. Create Visualizations
    print("Generating performance comparison bar charts...")
    
    # Accuracy Comparison Bar Chart
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    # Build unique names for plot
    results_df['Model & Features'] = results_df['Model'] + " (" + results_df['Representation'] + ")"
    results_df_sorted = results_df.sort_values(by='Accuracy', ascending=False)
    
    colors = sns.color_palette("viridis", len(results_df_sorted))
    ax = sns.barplot(x='Accuracy', y='Model & Features', data=results_df_sorted, palette=colors)
    
    plt.title("Model Performance Comparison (Accuracy)", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Accuracy Score", fontsize=12)
    plt.ylabel("Model & Representation", fontsize=12)
    plt.xlim(0, 1.05)
    
    # Add values to the bars
    for p in ax.patches:
        width = p.get_width()
        ax.text(width + 0.01, p.get_y() + p.get_height()/2 + 0.1, 
                f"{width:.4f}", ha="left", va="center", fontsize=10, fontweight='bold')
                
    plt.tight_layout()
    plt.savefig("visualizations/model_accuracy_comparison.png", dpi=150)
    plt.close()

    # F1-Score Comparison Bar Chart
    plt.figure(figsize=(10, 6))
    results_df_sorted_f1 = results_df.sort_values(by='F1-Score', ascending=False)
    ax = sns.barplot(x='F1-Score', y='Model & Features', data=results_df_sorted_f1, palette="magma")
    
    plt.title("Model Performance Comparison (Weighted F1-Score)", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Weighted F1-Score", fontsize=12)
    plt.ylabel("Model & Representation", fontsize=12)
    plt.xlim(0, 1.05)
    
    # Add values to the bars
    for p in ax.patches:
        width = p.get_width()
        ax.text(width + 0.01, p.get_y() + p.get_height()/2 + 0.1, 
                f"{width:.4f}", ha="left", va="center", fontsize=10, fontweight='bold')
                
    plt.tight_layout()
    plt.savefig("visualizations/model_f1_comparison.png", dpi=150)
    plt.close()
    
    print("\nVisualizations saved successfully in 'visualizations/' directory!")

    # 13. Interactive Inference Demo using the Best Supervised Model
    best_row = results_df.sort_values(by='Accuracy', ascending=False).iloc[0]
    best_model_name = best_row['Model']
    best_rep = best_row['Representation']
    print(f"\nBest Model selected for demo: {best_model_name} with {best_rep} representation (Accuracy: {best_row['Accuracy']:.4f})")
    
    # Get the actual model and vectorizer object
    best_vectorizer = tfidf_vectorizer if best_rep == "TF-IDF" else bow_vectorizer
    if best_model_name == "Naive Bayes":
        best_clf = nb_tfidf if best_rep == "TF-IDF" else nb_bow
    elif best_model_name == "SVM":
        best_clf = svm_tfidf if best_rep == "TF-IDF" else svm_bow
    else:
        best_clf = rf_tfidf if best_rep == "TF-IDF" else rf_bow

    # Quick demo tests
    demo_reviews = [
        "This product is outstanding! Highly recommended and works like a charm.",
        "Absolutely awful. Broke on the first day, complete waste of money.",
        "It is okay. Not great, but not terrible either. Standard quality."
    ]
    
    print("\n--- SAMPLE INFERENCE DEMO ---")
    for review in demo_reviews:
        cleaned = preprocess_text(review)
        vec = best_vectorizer.transform([cleaned])
        pred = best_clf.predict(vec)[0]
        tb_pol = TextBlob(review).sentiment.polarity
        print(f"Review: \"{review}\"")
        print(f" -> Preprocessed: \"{cleaned}\"")
        print(f" -> TextBlob Polarity: {tb_pol:+.3f}")
        print(f" -> Best Classifier Prediction: {pred}")
        print("-" * 40)

if __name__ == "__main__":
    main()
