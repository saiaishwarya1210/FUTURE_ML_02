import json
from pathlib import Path

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Support Ticket Classification and Prioritization\n",
                "This notebook loads the customer support ticket dataset, cleans text, trains category and priority classifiers, evaluates results, and saves trained models.\n"
            ]
        },
        {
            "cell_type": "code",
            "metadata": {"language": "python"},
            "source": [
                "import re\n",
                "from pathlib import Path\n",
                "\n",
                "import nltk\n",
                "import pandas as pd\n",
                "from nltk.corpus import stopwords\n",
                "from sklearn.feature_extraction.text import TfidfVectorizer\n",
                "from sklearn.linear_model import SGDClassifier\n",
                "from sklearn.metrics import accuracy_score, classification_report, confusion_matrix\n",
                "from sklearn.model_selection import train_test_split\n",
                "from sklearn.pipeline import Pipeline\n",
                "import joblib\n",
                "\n",
                "nltk.download('stopwords', quiet=True)\n",
                "STOP_WORDS = set(stopwords.words('english'))\n",
                "DATA_PATH = Path('..') / 'data' / 'customer_support_tickets.csv'\n",
                "MODEL_DIR = Path('..') / 'models'\n",
                "MODEL_DIR.mkdir(exist_ok=True)\n"
            ]
        },
        {
            "cell_type": "code",
            "metadata": {"language": "python"},
            "source": [
                "def clean_text(text: str) -> str:\n",
                "    text = str(text).lower()\n",
                "    text = re.sub(r'https?://\\S+|www\\.\\S+', ' ', text)\n",
                "    text = re.sub(r'[^a-z0-9\\s]', ' ', text)\n",
                "    text = re.sub(r'\\s+', ' ', text).strip()\n",
                "    tokens = [word for word in text.split() if word and word not in STOP_WORDS]\n",
                "    return ' '.join(tokens)\n",
                "\n",
                "PRIORITY_MAP = {'Critical': 'High', 'High': 'High', 'Medium': 'Medium', 'Low': 'Low'}\n",
                "\n",
                "def load_data(path: Path) -> pd.DataFrame:\n",
                "    df = pd.read_csv(path)\n",
                "    df = df[['Ticket Subject', 'Ticket Description', 'Ticket Type', 'Ticket Priority']].copy()\n",
                "    df.dropna(subset=['Ticket Description', 'Ticket Type', 'Ticket Priority'], inplace=True)\n",
                "    df['Ticket Priority'] = df['Ticket Priority'].map(PRIORITY_MAP)\n",
                "    df.dropna(subset=['Ticket Priority'], inplace=True)\n",
                "    df['combined_text'] = df['Ticket Subject'].fillna('') + ' ' + df['Ticket Description'].fillna('')\n",
                "    df['clean_text'] = df['combined_text'].apply(clean_text)\n",
                "    return df\n"
            ]
        },
        {
            "cell_type": "code",
            "metadata": {"language": "python"},
            "source": [
                "df = load_data(DATA_PATH)\n",
                "print('Dataset shape:', df.shape)\n",
                "print('\nSample rows:')\n",
                "display(df.head(5))\n",
                "print('\nCategory distribution:')\n",
                "print(df['Ticket Type'].value_counts())\n",
                "print('\nPriority distribution:')\n",
                "print(df['Ticket Priority'].value_counts())\n"
            ]
        },
        {
            "cell_type": "code",
            "metadata": {"language": "python"},
            "source": [
                "def build_pipeline():\n",
                "    return Pipeline([\n",
                "        ('tfidf', TfidfVectorizer(max_features=7000, ngram_range=(1, 2), stop_words='english')),\n",
                "        ('clf', SGDClassifier(loss='log_loss', max_iter=2000, class_weight='balanced', random_state=42)),\n",
                "    ])\n",
                "\n",
                "category_pipeline = build_pipeline()\n",
                "priority_pipeline = build_pipeline()\n"
            ]
        },
        {
            "cell_type": "code",
            "metadata": {"language": "python"},
            "source": [
                "X = df['clean_text']\n",
                "y_category = df['Ticket Type']\n",
                "y_priority = df['Ticket Priority']\n",
                "\n",
                "X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(\n",
                "    X, y_category, test_size=0.2, random_state=42, stratify=y_category\n",
                ")\n",
                "X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(\n",
                "    X, y_priority, test_size=0.2, random_state=42, stratify=y_priority\n",
                ")\n",
                "\n",
                "category_pipeline.fit(X_train_c, y_train_c)\n",
                "priority_pipeline.fit(X_train_p, y_train_p)\n",
                "\n",
                "print('Training completed for category and priority models.')\n"
            ]
        },
        {
            "cell_type": "code",
            "metadata": {"language": "python"},
            "source": [
                "def evaluate(model, X_test, y_test, label):\n",
                "    preds = model.predict(X_test)\n",
                "    print(f'--- {label} Evaluation ---')\n",
                "    print('Accuracy:', round(accuracy_score(y_test, preds), 4))\n",
                "    print('\nClassification report:')\n",
                "    print(classification_report(y_test, preds, zero_division=0))\n",
                "    cm = confusion_matrix(y_test, preds, labels=model.classes_)\n",
                "    cm_df = pd.DataFrame(cm, index=model.classes_, columns=model.classes_)\n",
                "    print('\nConfusion matrix:')\n",
                "    display(cm_df)\n",
                "\n",
                "evaluate(category_pipeline, X_test_c, y_test_c, 'Ticket Category')\n",
                "evaluate(priority_pipeline, X_test_p, y_test_p, 'Ticket Priority')\n"
            ]
        },
        {
            "cell_type": "code",
            "metadata": {"language": "python"},
            "source": [
                "joblib.dump(category_pipeline, MODEL_DIR / 'category_model.pkl')\n",
                "joblib.dump(priority_pipeline, MODEL_DIR / 'priority_model.pkl')\n",
                "print('Saved category_model.pkl and priority_model.pkl')\n"
            ]
        },
        {
            "cell_type": "code",
            "metadata": {"language": "python"},
            "source": [
                "sample_text = 'Payment failed during checkout and I need a refund for the order.'\n",
                "cleaned = clean_text(sample_text)\n",
                "print('Raw text:', sample_text)\n",
                "print('Clean text:', cleaned)\n",
                "print('Predicted category:', category_pipeline.predict([cleaned])[0])\n",
                "print('Predicted priority:', priority_pipeline.predict([cleaned])[0])\n"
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
    "nbformat_minor": 5
}

Path('notebook/ticket_classification.ipynb').write_text(json.dumps(nb, indent=2))
print('Notebook updated successfully.')
