"""
Spam Email Classifier - Streamlit Web Application
This app allows users to classify emails as spam or ham using a trained ML model.
"""

import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
import os

# Download stopwords if not already present
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords', quiet=True)

# Page configuration
st.set_page_config(
    page_title="Spam Email Classifier",
    page_icon="📧",
    layout="centered"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-title {
        text-align: center;
        color: #1F77B4;
        font-size: 2.5em;
        font-weight: bold;
        margin-bottom: 0.5em;
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.2em;
        margin-bottom: 2em;
    }
    .spam-result {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5em;
        font-weight: bold;
        margin-top: 20px;
        background-color: #ffebee;
        color: #c62828;
        border: 2px solid #c62828;
    }
    .ham-result {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5em;
        font-weight: bold;
        margin-top: 20px;
        background-color: #e8f5e9;
        color: #2e7d32;
        border: 2px solid #2e7d32;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 15px;
        border-radius: 5px;
        border-left: 4px solid #1976d2;
        margin-bottom: 20px;
    }
    .stButton>button {
        width: 100%;
        background-color: #1F77B4;
        color: white;
        font-size: 1.2em;
        padding: 0.5em;
        border-radius: 5px;
        border: none;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #145A8C;
    }
    </style>
""", unsafe_allow_html=True)


class SpamDetector:
    """Class to handle spam detection"""
    
    def __init__(self):
        """Initialize the detector by loading model and vectorizer"""
        self.model = None
        self.vectorizer = None
        self.load_model()
    
    def load_model(self):
        """Load the trained model and vectorizer"""
        try:
            with open('models/spam_classifier.pkl', 'rb') as f:
                self.model = pickle.load(f)
            
            with open('models/tfidf_vectorizer.pkl', 'rb') as f:
                self.vectorizer = pickle.load(f)
            
            return True
        except FileNotFoundError:
            return False
    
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
    
    def predict(self, text):
        """
        Predict if email is spam or ham
        Args:
            text: Email text
        Returns:
            prediction: 'Spam' or 'Not Spam'
            probability: Confidence score
        """
        # Preprocess the text
        processed_text = self.preprocess_text(text)
        
        # Transform to TF-IDF features
        text_tfidf = self.vectorizer.transform([processed_text])
        
        # Make prediction
        prediction = self.model.predict(text_tfidf)[0]
        
        # Get probability if available
        try:
            probability = self.model.predict_proba(text_tfidf)[0]
            confidence = max(probability) * 100
        except:
            confidence = None
        
        result = "Spam" if prediction == 0 else "Not Spam"
        
        return result, confidence


def main():
    """Main application function"""
    
    # Title and description
    st.markdown('<div class="main-title">📧 Spam Email Classifier</div>', 
                unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Detect spam emails using Machine Learning</div>', 
                unsafe_allow_html=True)
    
    # Initialize detector
    detector = SpamDetector()
    
    # Check if model is loaded
    if detector.model is None:
        st.error("⚠️ Model not found! Please train the model first by running: `python train_model.py`")
        st.info("""
        **Setup Instructions:**
        1. Make sure you have `spam.csv` in the project directory
        2. Run `python train_model.py` to train the model
        3. Restart this Streamlit app
        """)
        return
    
    # Info box
    st.markdown("""
    <div class="info-box">
        <strong>ℹ️ How to use:</strong><br>
        Enter or paste the email text below and click "Classify Email" to detect if it's spam or not.
    </div>
    """, unsafe_allow_html=True)
    
    # Text input area
    email_text = st.text_area(
        "Enter email text:",
        height=200,
        placeholder="Paste the email content here...",
        help="Enter the full email text you want to classify"
    )
    
    # Classify button
    if st.button("🔍 Classify Email"):
        if email_text.strip() == "":
            st.warning("⚠️ Please enter some email text to classify.")
        else:
            # Show spinner while processing
            with st.spinner("Analyzing email..."):
                # Make prediction
                result, confidence = detector.predict(email_text)
                
                # Display result with color coding
                if result == "Spam":
                    st.markdown(
                        '<div class="spam-result">🚫 SPAM DETECTED!</div>',
                        unsafe_allow_html=True
                    )
                    if confidence:
                        st.error(f"Confidence: {confidence:.2f}%")
                else:
                    st.markdown(
                        '<div class="ham-result">✅ NOT SPAM (Safe Email)</div>',
                        unsafe_allow_html=True
                    )
                    if confidence:
                        st.success(f"Confidence: {confidence:.2f}%")
    
    # Sidebar with additional information
    with st.sidebar:
        st.header("📊 About")
        st.write("""
        This spam classifier uses **Machine Learning** to identify spam emails.
        
        **Features:**
        - TF-IDF Vectorization
        - Naive Bayes / SVM Algorithm
        - Text Preprocessing
        - Real-time Classification
        """)
        
        st.header("🎯 Model Info")
        if os.path.exists('models/spam_classifier.pkl'):
            st.success("✅ Model loaded successfully")
            
            # Try to get model type
            try:
                model_type = type(detector.model).__name__
                st.info(f"**Algorithm:** {model_type}")
            except:
                pass
        else:
            st.error("❌ Model not found")
        
        st.header("💡 Examples")
        
        if st.button("Try Spam Example"):
            st.session_state.example_text = """
CONGRATULATIONS! You've won a $1000 Walmart gift card. 
Click here to claim your prize now! Limited time offer!
Call 555-0123 immediately or visit www.fake-prizes.com
"""
        
        if st.button("Try Ham Example"):
            st.session_state.example_text = """
Hi John,

I hope this email finds you well. I wanted to follow up on our 
meeting yesterday regarding the project timeline. Could we schedule 
a call this week to discuss the next steps?

Best regards,
Sarah
"""
    
    # Handle example text
    if 'example_text' in st.session_state:
        st.text_area("Example loaded:", 
                    value=st.session_state.example_text, 
                    height=150, 
                    key="example_display")
        if st.button("Clear Example"):
            del st.session_state.example_text
            st.rerun()


if __name__ == "__main__":
    main()
    