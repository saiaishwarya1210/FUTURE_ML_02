# Support Ticket Classification & Prioritization System

## Project Overview
This project automatically classifies customer support tickets into categories and predicts ticket priority levels using Natural Language Processing (NLP) and Machine Learning.

## Features
- Text Cleaning and Preprocessing
- Tokenization and Stopword Removal
- TF-IDF Feature Extraction
- Ticket Category Classification
- Ticket Priority Prediction
- Model Evaluation
- Confusion Matrix Visualization

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook

## Dataset
Customer Support Ticket Dataset

## Machine Learning Workflow
1. Load Dataset
2. Clean Ticket Text
3. Combine Subject and Description
4. Convert Text to TF-IDF Features
5. Train Logistic Regression Models for Category and Priority
6. Predict Ticket Type
7. Predict Ticket Priority
8. Evaluate Performance with accuracy, precision, recall, and confusion matrix

## Streamlit Demo
- `app.py` is a web interface for entering ticket subject and description
- The app predicts category and urgency priority in real time
- Models are loaded from the `models/` directory

## Results
The notebook is updated to use a validated training pipeline with:
- TF-IDF text features
- Logistic regression classifiers
- Category classification into ticket types
- Priority mapping into High / Medium / Low

## Project Structure
FUTURE_ML_02
├── data
├── models
├── notebook
├── requirements.txt
├── README.md
├── app.py
└── train_ticket_models.py

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Train models: `python train_ticket_models.py`
3. Launch Streamlit app: `streamlit run app.py`

## Future Improvements
- Add model cross-validation and hyperparameter tuning
- Improve text preprocessing with lemmatization
- Add more business-aware priority features
- Use transformer-based text embeddings for stronger accuracy