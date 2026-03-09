# ============================================================
# Comprehensive AI Features for SGCSC Platform (FIXED VERSION)
# ============================================================

import os
import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import shap
from openai import OpenAI
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from statsmodels.tsa.arima.model import ARIMA

# ----------------------------
# Setup
# ----------------------------

# Download NLTK data (only first time)
nltk.download('vader_lexicon', quiet=True)

# Secure OpenAI Initialization
if not os.getenv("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"):
    raise ValueError("OPENAI_API_KEY not found. Please set it using environment variables.")

client = OpenAI()

# ============================================================
# Feature 1: Personalized Course Recommendations (SVD)
# ============================================================

def recommend_courses(student_id, data_df):
    utility_matrix = data_df.pivot(
        index='student_id',
        columns='course_id',
        values='rating'
    ).fillna(0)

    svd = TruncatedSVD(n_components=2)
    matrix_reduced = svd.fit_transform(utility_matrix)
    predicted = np.dot(matrix_reduced, svd.components_)

    if student_id not in utility_matrix.index:
        return []

    student_idx = utility_matrix.index.get_loc(student_id)
    preds = predicted[student_idx]

    recommendations = sorted(
        range(len(preds)),
        key=lambda i: preds[i],
        reverse=True
    )[:3]

    course_ids = utility_matrix.columns[recommendations]
    return list(course_ids)

# ============================================================
# Feature 2: Dropout Prediction with SHAP Explainability
# ============================================================

class DropoutPredictor:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.explainer = None

    def train(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        self.model.fit(X_train, y_train)
        self.explainer = shap.TreeExplainer(self.model)

        preds = self.model.predict(X_test)
        print("Dropout Model Accuracy:", accuracy_score(y_test, preds))

    def predict(self, new_student_df):
        pred_prob = self.model.predict_proba(new_student_df)[0][1]
        shap_values = self.explainer.shap_values(new_student_df)
        return pred_prob, shap_values[1]

# ============================================================
# Feature 3: AI Chatbot (Updated Model)
# ============================================================

def get_chatbot_response(query):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant for SGCSC coaching institute. Answer about courses, admissions, and student guidance."
            },
            {"role": "user", "content": query}
        ]
    )

    return response.choices[0].message.content

# ============================================================
# Feature 4: Sentiment Analysis
# ============================================================

def analyze_sentiment(feedbacks):
    sia = SentimentIntensityAnalyzer()
    sentiments = [sia.polarity_scores(f)['compound'] for f in feedbacks]
    avg = sum(sentiments) / len(sentiments) if sentiments else 0
    return sentiments, avg

# ============================================================
# Feature 5: Enrollment Forecasting (ARIMA)
# ============================================================

def forecast_enrollments(time_series_data):
    model = ARIMA(time_series_data, order=(1, 1, 1))
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=3)
    return forecast

# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":

    print("\n===== Course Recommendation =====")
    rec_data = pd.DataFrame({
        'student_id': [1,1,1,2,2,3,3,3],
        'course_id': [101,102,103,101,103,102,103,104],
        'rating': [4.5, 3.0, 5.0, 4.0, 2.5, 3.5, 4.0, 5.0]
    })
    print("Recommended courses for student 1:",
          recommend_courses(1, rec_data))

    print("\n===== Dropout Prediction =====")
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

    new_student = pd.DataFrame({
        'attendance': [65],
        'grades': [55],
        'courses_completed': [1]
    })

    prob, shap_vals = predictor.predict(new_student)
    print("Dropout Probability:", prob)
    print("SHAP Values:", shap_vals)

    print("\n===== AI Chatbot =====")
    print(get_chatbot_response("What courses are best for IT beginners?"))

    print("\n===== Sentiment Analysis =====")
    feedbacks = ["Great course!", "Needs improvement."]
    sents, avg = analyze_sentiment(feedbacks)
    print("Sentiments:", sents)
    print("Average Sentiment:", avg)

    print("\n===== Enrollment Forecast =====")
    ts_data = pd.Series(
        [100, 120, 110, 130, 140, 150],
        index=pd.date_range('2025-01', periods=6, freq='M')
    )
    print("Enrollment Forecast:")
    print(forecast_enrollments(ts_data))