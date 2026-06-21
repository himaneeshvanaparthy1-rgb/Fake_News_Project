# Veritas AI: Fake News Detection with Explainable AI

Veritas AI is a production-ready, startup-grade Natural Language Processing (NLP) dashboard that classifies news articles as **Real** or **Fake**, parses linguistic analytics, and explains **WHY** predictions are made using mathematical local attribution explanations (linear SHAP-like calculations).

---

## Key Features

1. **Robust Fake News Predictor:** Integrates machine learning models (Logistic Regression, Random Forest Classifier, and XGBoost) to classify articles based on TF-IDF word vectors.
2. **Trust Score Engine:** A multi-factor linguistic engine calculating a score from 0 to 100 based on Clickbait pattern checks, Emotional intensity wording, Factual attributions density (digits, citations, quotes), and classifier validation.
3. **Explainable AI (XAI) Dashboard:** Computes the mathematical word contribution of terms inside the article, separating them into Positive contributors (Real news drivers) and Negative contributors (Fake news drivers).
4. **NLP Analytics Suite:** Performs Named Entity Recognition (NER), Flesch Reading Ease/Flesch-Kincaid Grade Level calculations, sentiment polarity mapping, and thematic keyword extraction.
5. **Interactive Model Comparisons:** Leverages Chart.js to compare model accuracy, precision, recall, F1, and training speed to show real-time trade-offs.
6. **SQLite History Database:** Keeps a searchable historical record of analyzed articles, labels, and trust ratings.
7. **Premium Glassmorphic UI:** Full SPA styled with translucent panels, responsive flex grids, custom speedometers, and unified light/dark modes.

---

## Technical Architecture

```mermaid
graph TD
    A[News Article Title & Text] --> B[NLP Preprocessing Engine]
    B --> C[TF-IDF Vectorizer]
    C --> D[ML Classifiers - LR / RF / XGB]
    D --> E[Inference Classification Probability]
    A --> F[Linguistic Rule Checkers]
    F --> G[Clickbait, Emotional, Factual Metrics]
    E & G --> H[Trust Score Engine]
    C & D --> I[SHAP-like Feature Explainer]
    B --> J[Readability, NER, Keyword Extractor]
    H & I & J --> K[Flask JSON API]
    K --> L[SQLite Database Cache]
    K --> M[Glassmorphic Web Dashboard UI]
```

### 1. NLP Text Preprocessing
- Lowercasing, URL removal, HTML tag stripping, and punctuation deletion.
- Tokenization and lemmatization using NLTK's `WordNetLemmatizer`.
- Stopword cleaning with automated NLTK downloading.

### 2. Trust Score Formula
The trust score (0-100) starts with a base of 50 and is adjusted dynamically:
- **Clickbait Phrases Check (Max -25 pts):** Scans headline/body for sensationalist click-seeking phrases (e.g., *"you won't believe"*, *"shocking truth"*).
- **Sensational Wording Density (Max -25 pts):** Scans for emotionally loaded keywords (e.g., *"horrific"*, *"insane"*, *"conspiracy"*).
- **Factual Attribution Bonus (Max +25 pts):** Checks for citations (*"according to"*, *"reported by"*), quotes, and number/date statistics.
- **Formatting Issues Check (Max -10 pts):** Checks for excessive exclamation marks or full CAPS locking.
- **Model Classifier Alignment (Max ±25 pts):** Incorporates the ML classifier's probability of the news being real.

### 3. Local Explanation Attributions (SHAP-like)
To bypass heavy, slow third-party C++ dependencies (and support environment boundaries), Veritas AI uses mathematical coefficients:
- For **Logistic Regression**, the contribution of word $w$ is defined exactly as:
  $$\text{Contribution}(w) = \text{Coefficient}(w) \times \text{TF-IDF}(w)$$
  Positive values support the "Real News" outcome, while negative values support the "Fake News" outcome.
- For **Naive Bayes**, we calculate the log-odds ratio:
  $$\text{Contribution}(w) = \text{TF-IDF}(w) \times (\log P(w | \text{Real}) - \log P(w | \text{Fake}))$$

---

## Folder Structure

```
Fake_News_Project/
│
├── app.py                      # Flask Server Entrypoint
├── train.py                    # Dual-Mode Model Training Pipeline
├── requirements.txt            # Python Dependencies
├── README.md                   # Complete Documentation
│
├── models/                     # Pickled weights & training metrics
│   ├── best_model.pkl
│   ├── vectorizer.pkl
│   └── model_metrics.json
│
├── utils/                      # Modular analysis engines
│   ├── fallback_ml.py          # Native pure-Python TF-IDF and Naive Bayes classes
│   ├── nlp_engine.py           # Word Count, NER, Readability, Sentiment
│   ├── trust_score.py          # Clickbait, Emotional, Factual ratings
│   └── explainer.py            # Local SHAP-like attribution calculator
│
├── database/                   # Historical database scripts
│   └── db_manager.py
│
├── templates/                  # Frontend HTML layout
│   └── index.html
│
└── static/                     # Assets and static controllers
    ├── css/
    │   └── style.css           # Custom CSS stylesheet
    └── js/
        └── main.js            # Frontend interactions and Chart.js graphs
```

---

## REST API Documentation

### 1. Run Classification and Analysis
* **Endpoint:** `POST /predict`
* **Request Format:** JSON
  ```json
  {
    "title": "Breaking: Scandal uncovered in city hall",
    "text": "A new audit reveals shocking truth and furious panic among officials..."
  }
  ```
* **Response Format:** JSON
  ```json
  {
    "prediction": "Fake News",
    "confidence": 92.4,
    "trust_score": 18,
    "reasons": [
      "Suspicious clickbait phrasing detected (-15 pts)",
      "Sensational or emotionally charged language detected (-8 pts)",
      "Low density of numbers, dates, or source citations (-10 pts)"
    ],
    "highlights": [
      {"text": "shocking truth", "type": "clickbait"},
      {"text": "panic", "type": "emotional"}
    ],
    "nlp": {
      "word_count": 12,
      "readability_score": 52.4,
      "readability_label": "High School (Fairly Difficult)",
      "sentiment_score": -0.8,
      "keywords": ["audit", "scandal", "uncovered", "officials"],
      "entities": [
        {"text": "city hall", "label": "ORG"}
      ]
    },
    "explanation": {
      "real_contributors": [],
      "fake_contributors": [
        {"word": "scandal", "weight": -0.42, "tfidf": 0.35}
      ]
    }
  }
  ```

### 2. Parse Text File Uploads
* **Endpoint:** `POST /upload`
* **Request Format:** Multipart Form (`file` parameter)
* **Response Format:** JSON
  ```json
  {
    "title": "Article Filename",
    "text": "Parsed raw text file content..."
  }
  ```

---

## Installation and Setup

### Prerequisites
- Python 3.8 to 3.14 (fully compatible).
- Git installed on your system.

### Steps
1. **Clone the Repository:**
   ```bash
   git clone https://github.com/himaneeshvanaparthy1-rgb/Fake_News_Project.git
   cd Fake_News_Project
   ```

2. **Set up Virtual Environment:**
   ```bash
   python -m venv venv
   # On Windows (cmd/powershell):
   venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the Models:**
   Run the training script to preprocess the data, evaluate models on test splits, select the best model, and save files.
   ```bash
   python train.py
   ```
   *Note: If scikit-learn is not installed, the script dynamically trains a custom-coded pure-Python TF-IDF and Naive Bayes model.*

5. **Start Flask Server:**
   ```bash
   python app.py
   ```
   Open your browser and navigate to `http://127.0.0.1:5000` to access the Veritas AI dashboard.

---

## License & Showcase
This project is built as a production-grade portfolio showcase demonstrating:
- Advanced NLP Preprocessing, Readability formulas, and Entity extraction heuristics.
- Explainable AI attributions mapping features to outputs.
- Professional Glassmorphic UX and responsive Single Page App designs.
