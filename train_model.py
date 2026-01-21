"""
Spam Email Classifier - Model Training Script
This script trains a machine learning model to classify emails as spam or ham.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import re
import nltk
from nltk.corpus import stopwords

# Download required NLTK data
print("Downloading NLTK stopwords...")
nltk.download('stopwords', quiet=True)

class SpamClassifier:
    """Class to handle spam classification model training"""
    
    def __init__(self, algorithm='naive_bayes'):
        """
        Initialize the classifier
        Args:
            algorithm: 'naive_bayes' or 'svm'
        """
        self.algorithm = algorithm
        self.vectorizer = TfidfVectorizer(max_features=3000)
        
        if algorithm == 'naive_bayes':
            self.model = MultinomialNB()
        elif algorithm == 'svm':
            self.model = SVC(kernel='linear', probability=True)
        else:
            raise ValueError("Algorithm must be 'naive_bayes' or 'svm'")
    
    def preprocess_text(self, text):
        """
        Preprocess email text
        Args:
            text: Raw email text
        Returns:
            Cleaned text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove stopwords
        stop_words = set(stopwords.words('english'))
        words = text.split()
        words = [word for word in words if word not in stop_words]
        
        return ' '.join(words)
    
    def load_data(self, filepath='spam.csv'):
        """
        Load and preprocess the dataset
        Args:
            filepath: Path to the CSV file
        Returns:
            X, y: Features and labels
        """
        print(f"Loading dataset from {filepath}...")
        
        # Try different encodings
        try:
            df = pd.read_csv(filepath, encoding='latin-1')
        except:
            df = pd.read_csv(filepath, encoding='utf-8')
        
        # Dataset usually has columns: v1 (label), v2 (message)
        # Rename for clarity
        if 'v1' in df.columns and 'v2' in df.columns:
            df = df[['v1', 'v2']]
            df.columns = ['label', 'message']
        elif 'label' not in df.columns or 'message' not in df.columns:
            # Assume first two columns are label and message
            df.columns = ['label', 'message'] + list(df.columns[2:])
            df = df[['label', 'message']]
        
        # Remove duplicates
        df.drop_duplicates(inplace=True)
        
        print(f"Dataset loaded: {len(df)} emails")
        print(f"Spam: {sum(df['label'] == 'spam')}, Ham: {sum(df['label'] == 'ham')}")
        
        # Preprocess messages
        print("Preprocessing text...")
        df['processed_message'] = df['message'].apply(self.preprocess_text)
        
        # Convert labels to binary
        df['label'] = df['label'].map({'spam': 0, 'ham': 1})
        
        return df['processed_message'], df['label']
    
    def train(self, X_train, y_train):
        """
        Train the model
        Args:
            X_train: Training features (text)
            y_train: Training labels
        """
        print(f"\nTraining {self.algorithm} model...")
        
        # Transform text to TF-IDF features
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        
        # Train the model
        self.model.fit(X_train_tfidf, y_train)
        
        print("Training completed!")
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model
        Args:
            X_test: Test features (text)
            y_test: Test labels
        Returns:
            accuracy: Model accuracy
        """
        print("\nEvaluating model...")
        
        # Transform test data
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        # Make predictions
        y_pred = self.model.predict(X_test_tfidf)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\nAccuracy: {accuracy * 100:.2f}%")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Spam', 'Ham']))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        return accuracy
    
    def save_model(self, model_path='models/spam_classifier.pkl', 
                   vectorizer_path='models/tfidf_vectorizer.pkl'):
        """
        Save the trained model and vectorizer
        Args:
            model_path: Path to save the model
            vectorizer_path: Path to save the vectorizer
        """
        import os
        os.makedirs('models', exist_ok=True)
        
        print(f"\nSaving model to {model_path}...")
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        print(f"Saving vectorizer to {vectorizer_path}...")
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        
        print("Model and vectorizer saved successfully!")


def main():
    """Main training function"""
    
    print("=" * 60)
    print("SPAM EMAIL CLASSIFIER - TRAINING SCRIPT")
    print("=" * 60)
    
    # Choose algorithm (change to 'svm' for Support Vector Machine)
    ALGORITHM = 'naive_bayes'  # Options: 'naive_bayes' or 'svm'
    
    # Initialize classifier
    classifier = SpamClassifier(algorithm=ALGORITHM)
    
    # Load and preprocess data
    X, y = classifier.load_data('spam.csv')
    
    # Split data into training and testing sets
    print("\nSplitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {len(X_train)} emails")
    print(f"Testing set: {len(X_test)} emails")
    
    # Train the model
    classifier.train(X_train, y_train)
    
    # Evaluate the model
    accuracy = classifier.evaluate(X_test, y_test)
    
    # Save the model
    classifier.save_model()
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"Final Accuracy: {accuracy * 100:.2f}%")
    print("\nYou can now run the Streamlit app using:")
    print("streamlit run app.py")


if __name__ == "__main__":
    main()