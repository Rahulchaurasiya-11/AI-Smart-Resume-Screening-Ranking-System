# AI Smart Resume Screening & Candidate Recommendation System

An AI-powered end-to-end Resume Screening, Candidate Ranking, and Interview Recommendation System built with Python, Machine Learning, Deep Learning (LSTM), Natural Language Processing (NLP), Retrieval-Augmented Generation (RAG), and Streamlit.

---

## 🌟 Key Features

1. **Multi-Format Resume Parser**:
   - Parses PDF, DOCX, and TXT files using `pdfplumber`, `PyPDF2`, `python-docx`, and spaCy/regex.
   - Extracts Candidate Name, Email, Phone, 100+ categorized Technical Skills, Education, Experience (in years), Projects, and Certifications.

2. **Dual Machine Learning & Deep Learning Role Classifier**:
   - **Traditional ML Pipeline**: TF-IDF Vectorizer + Calibrated Multi-Class Classifier with probability confidence.
   - **Deep Learning Bi-LSTM**: Word Embeddings + Bidirectional LSTM + Dense Softmax neural network.
   - Real-time model consensus and probability distribution charts.

3. **ATS (Applicant Tracking System) Score Engine**:
   - Evaluates resume structure, keyword density, quantifiable impact, and formatting on a **0-100** scale.
   - Provides section-by-section breakdown (Skills, Experience, Education, Projects, Contact/Certs) and actionable optimization tips.

4. **Resume vs Job Description Matcher**:
   - Semantic & TF-IDF similarity calculation.
   - Identifies matching skills (green) and missing required skills (red).

5. **Candidate Ranking System**:
   - Global Candidate Ranking Formula:
     $$\text{Rank Score} = (\text{ATS Score} \times 0.40) + (\text{Job Match} \times 0.40) + (\text{Experience Score} \times 0.20)$$

6. **RAG & Generative AI Evaluation**:
   - FAISS Vector Database with `all-MiniLM-L6-v2` Sentence Transformer embeddings.
   - Generates Candidate Strengths, Weaknesses, Career Progression Advice, and Tailored Technical Interview Questions with answer guidelines.
   - Hybrid GenAI backend: Google Gemini API, Local Ollama, and high-grade Offline Expert System.

7. **Recruiter Analytics Dashboard**:
   - Interactive Plotly visualizations for Skill Distribution, Role Breakdown, ATS Metrics, and Candidate Ranking Leaderboard with CSV export.

---

## 🚀 How to Run the Project

### 1. Activate the Virtual Environment
```powershell
.\venv\Scripts\Activate.ps1
```

### 2. Run the Streamlit Web Application
```powershell
.\venv\Scripts\streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 3. Run Automated Tests
```powershell
.\venv\Scripts\python -m unittest tests/test_core.py
```

### 4. (Optional) Retrain ML & LSTM Models
```powershell
.\venv\Scripts\python models/train_models.py
```

---

## 📂 Project Structure

```
AI_SMART_RESUME_SCANNING/
│
├── app.py                      # Main Streamlit Multi-tab Web Application
├── requirements.txt            # Project dependencies
├── .env.example                # Configuration for Gemini API / Ollama
├── README.md                   # Project documentation
│
├── database/
│   ├── __init__.py
│   ├── db_manager.py           # SQLite persistence layer
│   └── resume.db               # SQLite database file
│
├── data/
│   ├── resumes.csv             # Kaggle-format multi-category dataset
│   ├── jobs.csv                # Sample Job Descriptions
│   ├── generate_dataset.py     # Dataset generator script
│   └── sample_resumes/         # Pre-built sample resumes for 1-click demo
│
├── models/
│   ├── train_models.py         # Training pipeline for ML & Bi-LSTM
│   ├── role_classifier.pkl     # Trained ML Classifier
│   ├── tfidf_vectorizer.pkl    # Trained TF-IDF Vectorizer
│   ├── label_encoder.pkl       # Category Label Encoder
│   ├── lstm_model.keras        # Trained Keras Bi-LSTM Neural Network
│   └── tokenizer.pkl           # Keras Tokenizer
│
├── rag/
│   ├── __init__.py
│   ├── vector_store.py         # FAISS Vector Store + SentenceTransformers
│   └── faiss_index/            # Persisted Vector Indices
│
├── utils/
│   ├── __init__.py
│   ├── parser.py               # Text & entity resume parser
│   ├── nlp_processor.py        # Tokenizer, Lemmatizer, Stopwords, TF-IDF
│   ├── ats.py                  # ATS scoring algorithm & suggestions
│   ├── matcher.py              # Resume-Job matcher & ranking formula
│   ├── predictor.py            # Dual ML & LSTM inference wrapper
│   └── rag_engine.py           # RAG retrieval & LLM evaluation engine
│
└── tests/
    └── test_core.py            # Automated unittest suite
```
