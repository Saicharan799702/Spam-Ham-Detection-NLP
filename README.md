# SMS Spam Detection using NLP

This project detects whether a message is **Spam** or **Ham (Not Spam)** using Natural Language Processing and Machine Learning.

## Project Overview

Spam messages such as promotional offers, lottery scams, and advertisements can be automatically detected using machine learning models trained on labeled SMS data.

This system takes a text message as input and predicts whether it is spam or not.

## Technologies Used

* Python
* Pandas
* Scikit-learn
* TF-IDF Vectorizer
* Logistic Regression
* Streamlit

## Machine Learning Workflow

1. Load SMS dataset
2. Text preprocessing
3. Convert text to numerical vectors using TF-IDF
4. Train a classification model
5. Save trained model using Pickle
6. Create a Streamlit interface for predictions

## Example

Input Message:
WIN FREE TICKET NOW

Prediction:
Spam

## How to Run the Project

Install dependencies:
pip install -r requirements.txt

Run the application:
streamlit run app.py

## Files in this Project

* app.py → Streamlit user interface
* model.py → Model training code
* spam.csv → Dataset
* spam_model.pkl → Trained ML model
* vectorizer.pkl → TF-IDF vectorizer
