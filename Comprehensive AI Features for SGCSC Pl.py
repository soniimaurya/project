# Comprehensive AI Features for SGCSC Platform
# This file compiles all suggested AI add-ons into one Python script.
# Each feature is implemented as a function or class for easy integration.
# Requirements: Install via pip if needed (but in code_execution tool, they are available):
# - numpy, pandas, scikit-learn, statsmodels, shap, nltk, openai
# Note: For OpenAI, set your API key in environment variables.
# For MongoDB integration, use pymongo (assumed installed).

import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import shap
from openai import OpenAI
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from statsmodels.tsa.arima.model import ARIMA
import os

# Download NLTK data if needed
nltk.download('vader_lexicon', quiet=True)

# Initialize OpenAI client (replace with your key or use env)
 # Set your key here if not in env
client = OpenAI(api_key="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")
client = OpenAI(api_key=os.getenv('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'))

client = OpenAI(api_key=os.getenv('something'))
client = OpenAI(api_key=os.getenv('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'))

# Feature 1: Enhanced Personalized Course Recommendations
def recommend_courses(student_id, data_df):
    """
    Uses collaborative filtering with SVD.
    data_df: Pandas DataFrame with columns ['student_id', 'course_id', 'rating']
    Returns: List of recommended course_ids
    """
    utility_matrix = data_df.pivot(index='student_id', columns='course_id', values='rating').fillna(0)
    svd = TruncatedSVD(n_components=2)
    matrix_reduced = svd.fit_transform(utility_matrix)
    predicted = np.dot(matrix_reduced, svd.components_)
    
    student_idx = utility_matrix.index.get_loc(student_id) if student_id in utility_matrix.index else 0
    preds = predicted[student_idx]
    recommendations = sorted(range(len(preds)), key=lambda i: preds[i], reverse=True)[:3]
    course_ids = utility_matrix.columns[recommendations]
    return list(course_ids)

# Feature 2: Advanced Dropout Prediction with Explainability
class DropoutPredictor:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100)
        self.explainer = None
    
    def train(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        self.model.fit(X_train, y_train)
        self.explainer = shap.TreeExplainer(self.model)
        preds = self.model.predict(X_test)
        print(f"Accuracy: {accuracy_score(y_test, preds)}")
    
    def predict(self, new_student_df):
        pred_prob = self.model.predict_proba(new_student_df)[0][1]
        shap_values = self.explainer.shap_values(new_student_df)
        return pred_prob, shap_values[1]

# Feature 3: AI-Powered Chatbot for Student Support
def get_chatbot_response(query, context="You are a helpful assistant for SGCSC coaching institute. Answer about courses, admissions, and tips."):
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": context},
            {"role": "user", "content": query}
        ]
    )
    return response.choices[0].message.content

# Feature 4: Sentiment Analysis on Student Feedback
def analyze_sentiment(feedbacks):
    sia = SentimentIntensityAnalyzer()
    sentiments = [sia.polarity_scores(f)['compound'] for f in feedbacks]
    avg = sum(sentiments) / len(sentiments) if sentiments else 0
    return sentiments, avg

# Feature 5: Predictive Enrollment Forecasting
def forecast_enrollments(time_series_data):
    """
    time_series_data: Pandas Series with datetime index and enrollment values
    Returns: Forecast for next 3 periods
    """
    model = ARIMA(time_series_data, order=(1,1,1))
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=3)
    return forecast

# Example Usage (Simulate Data - Replace with MongoDB queries)
if __name__ == "__main__":
    # Example for Recommendations
    rec_data = pd.DataFrame({
        'student_id': [1,1,1,2,2,3,3,3],
        'course_id': [101,102,103,101,103,102,103,104],
        'rating': [4.5, 3.0, 5.0, 4.0, 2.5, 3.5, 4.0, 5.0]
    })
    print("Recommended courses for student 1:", recommend_courses(1, rec_data))
    
    # Example for Dropout Prediction
    drop_data = pd.DataFrame({
        'attendance': [90, 70, 85, 60, 95],
        'grades': [85, 65, 75, 50, 90],
        'courses_completed': [3, 1, 2, 0, 4],
        'dropped_out': [0, 1, 0, 1, 0]
    })
    X = drop_data.drop('dropped_out', axis=1)
    y = drop_data['dropped_out']
    predictor = DropoutPredictor()
    predictor.train(X, y)
    new_student = pd.DataFrame({'attendance': [65], 'grades': [55], 'courses_completed': [1]})
    prob, shap_vals = predictor.predict(new_student)
    print(f"Dropout Probability: {prob}, SHAP: {shap_vals}")
    
    # Example for Chatbot
    print(get_chatbot_response("What courses for IT beginners?"))
    
    # Example for Sentiment
    feedbacks = ["Great course!", "Needs improvement."]
    sents, avg = analyze_sentiment(feedbacks)
    print(f"Sentiments: {sents}, Avg: {avg}")
    
    # Example for Forecasting
    ts_data = pd.Series([100, 120, 110, 130, 140, 150], index=pd.date_range('2025-01', periods=6, freq='M'))
    print("Enrollment Forecast:", forecast_enrollments(ts_data))