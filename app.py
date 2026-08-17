"""
AI Smart Resume Screening & Candidate Recommendation System.
Full-featured Streamlit Application combining ML, LSTM Deep Learning, NLP, RAG, and Recruiter Dashboard.
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Path configuration
APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)

from database.db_manager import DatabaseManager
from utils.parser import parse_resume, extract_text, extract_skills
from utils.nlp_processor import clean_text_for_nlp, preprocess_pipeline
from utils.ats import calculate_ats_score
from utils.matcher import match_resume_to_job, compute_ranking_score
from utils.predictor import RolePredictor
from utils.rag_engine import RAGEngine
from rag.vector_store import VectorStore

# ----------------- Streamlit Page Configuration -----------------
st.set_page_config(
    page_title="AI Smart Resume Screening System",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- Custom Styling & CSS -----------------
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Outfit:wght@400;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    h1, h2, h3, .main-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
    }
    
    /* Hero Header */
    .hero-container {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #311042 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 28px 32px;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
    }
    
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #60a5fa, #c084fc, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 6px;
    }
    
    .hero-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-bottom: 0px;
    }
    
    /* Custom Card Style */
    .metric-glass-card {
        background: rgba(30, 41, 59, 0.6);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 15px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .metric-glass-card:hover {
        border-color: rgba(147, 51, 234, 0.4);
        transform: translateY(-2px);
    }
    
    .card-title {
        color: #94a3b8;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
        margin-bottom: 4px;
    }
    
    .card-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #f8fafc;
    }
    
    /* Skill Chips */
    .skill-chip {
        display: inline-block;
        background: rgba(59, 130, 246, 0.15);
        color: #93c5fd;
        border: 1px solid rgba(59, 130, 246, 0.3);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.82rem;
        font-weight: 500;
        margin: 3px 4px 3px 0px;
    }
    
    .skill-chip-match {
        background: rgba(34, 197, 94, 0.15);
        color: #86efac;
        border: 1px solid rgba(34, 197, 94, 0.35);
    }
    
    .skill-chip-missing {
        background: rgba(239, 68, 68, 0.15);
        color: #fca5a5;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }
    
    /* Custom tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        border-radius: 8px 8px 0px 0px;
        padding-top: 10px;
        padding-bottom: 10px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ----------------- Lazy Resources & Singletons -----------------
@st.cache_resource
def get_database():
    db = DatabaseManager()
    # Pre-populate sample job descriptions if empty
    jobs = db.get_all_jobs()
    if not jobs:
        jobs_csv = os.path.join(APP_DIR, "data", "jobs.csv")
        if os.path.exists(jobs_csv):
            try:
                df = pd.read_csv(jobs_csv)
                for _, row in df.iterrows():
                    skills = json.loads(row["required_skills"]) if isinstance(row["required_skills"], str) else []
                    db.insert_job(
                        title=row["title"],
                        department=row.get("department", "Engineering"),
                        experience_req=float(row.get("experience_required", 3.0)),
                        required_skills=skills,
                        raw_text=row["raw_text"]
                    )
            except Exception as e:
                print(f"Error seeding jobs: {e}")
    return db

@st.cache_resource
def get_predictor():
    return RolePredictor()

@st.cache_resource
def get_vector_store():
    vs = VectorStore()
    vs.load()
    return vs

def get_rag_engine(api_key: str = ""):
    return RAGEngine(gemini_api_key=api_key)


# Initialize singletons
db = get_database()
predictor = get_predictor()
vector_store = get_vector_store()

# ----------------- Session State Initialization -----------------
if "current_resume" not in st.session_state:
    st.session_state["current_resume"] = None
if "current_ats" not in st.session_state:
    st.session_state["current_ats"] = None
if "current_predictions" not in st.session_state:
    st.session_state["current_predictions"] = None
if "current_match" not in st.session_state:
    st.session_state["current_match"] = None
if "selected_job_id" not in st.session_state:
    st.session_state["selected_job_id"] = None


# ----------------- Sidebar -----------------
with st.sidebar:
    st.image("https://img.icons8.com/isometric/512/artificial-intelligence.png", width=70)
    st.markdown("### **AI Smart Resume Screener**")
    st.caption("Machine Learning • LSTM • NLP • RAG • ATS")
    
    st.markdown("---")
    st.subheader("⚙️ AI Configuration")
    api_key_input = st.text_input(
        "Google Gemini API Key (Optional)",
        type="password",
        value=os.getenv("GEMINI_API_KEY", ""),
        help="Optional: Enter a Gemini API key for live generative evaluations. If empty, the high-grade offline AI rule engine will be used seamlessly."
    )
    
    st.markdown("---")
    st.subheader("📊 System Stats")
    all_resumes = db.get_all_resumes()
    all_jobs = db.get_all_jobs()
    
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Resumes", len(all_resumes))
    with c2:
        st.metric("Job Postings", len(all_jobs))

    st.markdown("---")
    st.subheader("⚡ Quick Sample Resumes")
    sample_options = {
        "-- Select a Sample Resume --": "",
        "Data Scientist (Python, ML, PyTorch)": "data_scientist_resume.txt",
        "Full Stack Java Dev (Spring, Kafka)": "java_developer_resume.txt",
        "Cloud DevOps Engineer (AWS, K8s)": "devops_cloud_resume.txt"
    }
    selected_sample = st.selectbox("Load Pre-built Resume", list(sample_options.keys()))
    
    if selected_sample and sample_options[selected_sample]:
        sample_path = os.path.join(APP_DIR, "data", "sample_resumes", sample_options[selected_sample])
        if os.path.exists(sample_path):
            with open(sample_path, "r", encoding="utf-8") as f:
                sample_text = f.read()
                
            parsed = parse_resume(sample_path, sample_options[selected_sample])
            parsed["raw_text"] = sample_text
            
            # Predict roles & ATS
            pred_both = predictor.predict_both(sample_text)
            ats_res = calculate_ats_score(parsed)
            
            st.session_state["current_resume"] = parsed
            st.session_state["current_predictions"] = pred_both
            st.session_state["current_ats"] = ats_res
            
            st.success(f"Loaded {parsed['candidate_name']}!")
            st.rerun()

    st.markdown("---")
    if st.button("🗑️ Reset Database", use_container_width=True):
        db.clear_all_data()
        st.session_state["current_resume"] = None
        st.session_state["current_ats"] = None
        st.session_state["current_predictions"] = None
        st.session_state["current_match"] = None
        st.success("Database cleared!")
        st.rerun()


# ----------------- Hero Banner -----------------
st.markdown("""
<div class="hero-container">
    <div class="hero-title">AI Smart Resume Screening & Ranking System</div>
    <div class="hero-subtitle">
        Automated parsing, Dual ML/LSTM Role Prediction, ATS Scoring Engine, Semantic Job Matching & RAG-Powered Candidate Insights.
    </div>
</div>
""", unsafe_allow_html=True)


# ----------------- Main Tabs -----------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📂 1. Upload & Parse",
    "🧠 2. ML & LSTM Prediction",
    "🎯 3. ATS Score & Optimizer",
    "🔍 4. Job Matcher & Gap Analysis",
    "🤖 5. AI Candidate Evaluation (RAG)",
    "📊 6. Recruiter Dashboard & Rankings"
])


# ==============================================================================
# TAB 1: UPLOAD & PARSE RESUME
# ==============================================================================
with tab1:
    st.subheader("Upload & Parse Candidate Resumes")
    st.write("Upload PDF, DOCX, or TXT resume files to extract candidate contact details, skills, experience, and educational background.")
    
    col_up1, col_up2 = st.columns([1.2, 1.8])
    
    with col_up1:
        uploaded_files = st.file_uploader(
            "Choose Resume File(s)",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            help="Supports standard PDF, Word (.docx), and Plain Text (.txt) formats."
        )
        
        if uploaded_files:
            if len(uploaded_files) == 1:
                uploaded_file = uploaded_files[0]
                if st.button("🚀 Process & Parse Resume", type="primary", use_container_width=True):
                    with st.spinner("Extracting text and analyzing candidate entities..."):
                        parsed = parse_resume(uploaded_file, uploaded_file.name)
                        if not parsed["raw_text"]:
                            st.error("Could not extract readable text from the file. Please ensure it's not a scanned image PDF.")
                        else:
                            # Run ML & ATS immediately
                            pred_both = predictor.predict_both(parsed["raw_text"])
                            ats_res = calculate_ats_score(parsed)
                            
                            # Save to session
                            st.session_state["current_resume"] = parsed
                            st.session_state["current_predictions"] = pred_both
                            st.session_state["current_ats"] = ats_res
                            
                            # Auto-save to SQLite Database
                            res_id = db.insert_resume({
                                "filename": parsed["filename"],
                                "candidate_name": parsed["candidate_name"],
                                "email": parsed["email"],
                                "phone": parsed["phone"],
                                "skills": parsed["skills"],
                                "education": parsed["education"],
                                "experience": parsed["experience"],
                                "experience_years": parsed["experience_years"],
                                "certifications": parsed["certifications"],
                                "projects": parsed["projects"],
                                "raw_text": parsed["raw_text"],
                                "predicted_role": pred_both["consensus_role"],
                                "ml_role_confidence": pred_both["ml_prediction"]["confidence"],
                                "lstm_role": pred_both["lstm_prediction"]["role"],
                                "lstm_confidence": pred_both["lstm_prediction"]["confidence"],
                                "ats_score": ats_res["ats_score"]
                            })
                            st.session_state["current_resume"]["id"] = res_id
                            
                            # Add to FAISS Vector Store
                            vector_store.add_resume(
                                resume_id=res_id,
                                candidate_name=parsed["candidate_name"],
                                text=parsed["raw_text"],
                                skills=parsed["skills"]
                            )
                            vector_store.save()
                            
                            st.success(f"✅ Successfully parsed and saved **{parsed['candidate_name']}** to database!")
                            st.rerun()
            else:
                # Batch Upload
                st.info(f"📁 {len(uploaded_files)} files selected for Batch Processing.")
                if st.button("⚡ Process All Batch Resumes", type="primary", use_container_width=True):
                    progress_bar = st.progress(0)
                    for idx, f in enumerate(uploaded_files):
                        parsed = parse_resume(f, f.name)
                        if parsed["raw_text"]:
                            pred_both = predictor.predict_both(parsed["raw_text"])
                            ats_res = calculate_ats_score(parsed)
                            res_id = db.insert_resume({
                                "filename": parsed["filename"],
                                "candidate_name": parsed["candidate_name"],
                                "email": parsed["email"],
                                "phone": parsed["phone"],
                                "skills": parsed["skills"],
                                "education": parsed["education"],
                                "experience": parsed["experience"],
                                "experience_years": parsed["experience_years"],
                                "certifications": parsed["certifications"],
                                "projects": parsed["projects"],
                                "raw_text": parsed["raw_text"],
                                "predicted_role": pred_both["consensus_role"],
                                "ml_role_confidence": pred_both["ml_prediction"]["confidence"],
                                "lstm_role": pred_both["lstm_prediction"]["role"],
                                "lstm_confidence": pred_both["lstm_prediction"]["confidence"],
                                "ats_score": ats_res["ats_score"]
                            })
                            vector_store.add_resume(res_id, parsed["candidate_name"], parsed["raw_text"], parsed["skills"])
                        progress_bar.progress((idx + 1) / len(uploaded_files))
                    vector_store.save()
                    st.success(f"Batch processed and saved {len(uploaded_files)} resumes!")
                    st.rerun()

    # Display Current Parsed Resume Details
    with col_up2:
        curr = st.session_state.get("current_resume")
        if curr:
            st.markdown(f"### 👤 Candidate: **{curr.get('candidate_name', 'Anonymous')}**")
            
            # Contact Information Badges
            c_info1, c_info2, c_info3 = st.columns(3)
            with c_info1:
                st.markdown(f"📧 **Email:**<br>`{curr.get('email') or 'Not Detected'}`", unsafe_allow_html=True)
            with c_info2:
                st.markdown(f"📞 **Phone:**<br>`{curr.get('phone') or 'Not Detected'}`", unsafe_allow_html=True)
            with c_info3:
                st.markdown(f"⏱️ **Experience:**<br>`{curr.get('experience_years', 0.0):.1f} Years`", unsafe_allow_html=True)
            
            st.markdown("---")
            st.markdown("#### 🛠️ Extracted Skills")
            skills = curr.get("skills", [])
            if skills:
                chips_html = "".join([f'<span class="skill-chip">{s}</span>' for s in skills])
                st.markdown(chips_html, unsafe_allow_html=True)
            else:
                st.warning("No standard technical skills detected.")
                
            st.markdown("---")
            col_sec1, col_sec2 = st.columns(2)
            with col_sec1:
                st.markdown("#### 🎓 Education")
                edu_list = curr.get("education", [])
                if edu_list:
                    for e in edu_list:
                        st.markdown(f"• {e}")
                else:
                    st.caption("No specific degree title parsed.")
            
            with col_sec2:
                st.markdown("#### 📜 Certifications")
                certs = curr.get("certifications", [])
                if certs:
                    for c in certs:
                        st.markdown(f"• {c}")
                else:
                    st.caption("No certifications found.")
                    
            with st.expander("📄 View Raw Resume Text Preview"):
                st.text_area("Extracted Plain Text", curr.get("raw_text", ""), height=220)
        else:
            st.info("👈 Upload a resume or select a sample from the sidebar to inspect parsed data.")


# ==============================================================================
# TAB 2: ML & LSTM JOB ROLE PREDICTION
# ==============================================================================
with tab2:
    st.subheader("Job Role Prediction Engine")
    st.write("Compare Traditional Machine Learning (TF-IDF + Calibrated Classifier) against Deep Learning (Bidirectional LSTM) predictions.")
    
    curr = st.session_state.get("current_resume")
    preds = st.session_state.get("current_predictions")
    
    if not curr:
        st.warning("Please upload or load a resume from Tab 1 to view role predictions.")
    else:
        if not preds:
            preds = predictor.predict_both(curr.get("raw_text", ""))
            st.session_state["current_predictions"] = preds
            
        ml_pred = preds["ml_prediction"]
        lstm_pred = preds["lstm_prediction"]
        
        # Top Comparison Cards
        col_pred1, col_pred2, col_pred3 = st.columns(3)
        
        with col_pred1:
            st.markdown("""
            <div class="metric-glass-card">
                <div class="card-title">Traditional ML Prediction</div>
                <div class="card-value" style="color: #60a5fa;">{}</div>
                <p style="color: #cbd5e1; margin-top: 4px;">Confidence: <b>{:.1f}%</b> (TF-IDF)</p>
            </div>
            """.format(ml_pred["role"], ml_pred["confidence"]), unsafe_allow_html=True)
            
        with col_pred2:
            st.markdown("""
            <div class="metric-glass-card">
                <div class="card-title">Deep Learning (LSTM) Prediction</div>
                <div class="card-value" style="color: #c084fc;">{}</div>
                <p style="color: #cbd5e1; margin-top: 4px;">Confidence: <b>{:.1f}%</b> (Bi-LSTM)</p>
            </div>
            """.format(lstm_pred["role"], lstm_pred["confidence"]), unsafe_allow_html=True)
            
        with col_pred3:
            agreement_color = "#22c55e" if preds["models_agree"] else "#f59e0b"
            agreement_text = "Consensus Match ✅" if preds["models_agree"] else "Differing Weights ⚠️"
            st.markdown(f"""
            <div class="metric-glass-card">
                <div class="card-title">Model Agreement Status</div>
                <div class="card-value" style="color: {agreement_color};">{agreement_text}</div>
                <p style="color: #cbd5e1; margin-top: 4px;">Recommended: <b>{preds['consensus_role']}</b></p>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("---")
        
        # Probability Distribution Visualizations
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.markdown("#### 📊 ML Class Probability Breakdown (Top 5)")
            ml_probs = ml_pred.get("probabilities", [])
            if ml_probs:
                df_ml = pd.DataFrame(ml_probs)
                fig_ml = px.bar(
                    df_ml,
                    x="confidence",
                    y="role",
                    orientation="h",
                    color="confidence",
                    color_continuous_scale="Blues",
                    text="confidence",
                    labels={"confidence": "Confidence (%)", "role": "Role"}
                )
                fig_ml.update_layout(yaxis=dict(autorange="reversed"), template="plotly_dark", height=320, margin=dict(l=0, r=0, t=20, b=0))
                fig_ml.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
                st.plotly_chart(fig_ml, use_container_width=True)
                
        with col_chart2:
            st.markdown("#### 🧠 LSTM Probability Breakdown (Top 5)")
            lstm_probs = lstm_pred.get("probabilities", [])
            if lstm_probs:
                df_lstm = pd.DataFrame(lstm_probs)
                fig_lstm = px.bar(
                    df_lstm,
                    x="confidence",
                    y="role",
                    orientation="h",
                    color="confidence",
                    color_continuous_scale="Purples",
                    text="confidence",
                    labels={"confidence": "Confidence (%)", "role": "Role"}
                )
                fig_lstm.update_layout(yaxis=dict(autorange="reversed"), template="plotly_dark", height=320, margin=dict(l=0, r=0, t=20, b=0))
                fig_lstm.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
                st.plotly_chart(fig_lstm, use_container_width=True)

        st.markdown("---")
        with st.expander("🔍 Deep NLP Pipeline Pipeline Inspection"):
            clean_text, lemmas = preprocess_pipeline(curr.get("raw_text", ""))
            st.write(f"**Cleaned Tokens Count:** {len(lemmas)}")
            st.write(f"**Sample Lemmatized Tokens:** {', '.join(lemmas[:30])}...")


# ==============================================================================
# TAB 3: ATS SCORE CALCULATION & OPTIMIZER
# ==============================================================================
with tab3:
    st.subheader("ATS (Applicant Tracking System) Score & Optimization")
    st.write("Comprehensive 0-100 ATS scoring analysis evaluating keyword density, experience clarity, education, projects, and formatting.")
    
    curr = st.session_state.get("current_resume")
    ats = st.session_state.get("current_ats")
    
    if not curr:
        st.warning("Please upload a resume in Tab 1 to evaluate ATS score.")
    else:
        if not ats:
            ats = calculate_ats_score(curr)
            st.session_state["current_ats"] = ats
            
        score = ats["ats_score"]
        
        # Gauge Chart
        col_ats1, col_ats2 = st.columns([1.2, 1.8])
        
        with col_ats1:
            gauge_fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=score,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': f"<b>ATS Score: {score}%</b><br><span style='font-size:0.9em;color:#94a3b8;'>{ats['grade']}</span>", 'font': {'size': 18, 'color': '#ffffff'}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#ffffff"},
                    'bar': {'color': "#8b5cf6", 'thickness': 0.3},
                    'bgcolor': "rgba(0,0,0,0)",
                    'borderwidth': 2,
                    'bordercolor': "#334155",
                    'steps': [
                        {'range': [0, 50], 'color': 'rgba(239, 68, 68, 0.25)'},
                        {'range': [50, 75], 'color': 'rgba(245, 158, 11, 0.25)'},
                        {'range': [75, 100], 'color': 'rgba(34, 197, 94, 0.25)'}
                    ],
                    'threshold': {
                        'line': {'color': "#22c55e", 'width': 4},
                        'thickness': 0.75,
                        'value': 80
                    }
                }
            ))
            gauge_fig.update_layout(template="plotly_dark", height=280, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(gauge_fig, use_container_width=True)
            
            st.markdown(f"**Evaluation Summary:** {ats['summary_feedback']}")

        with col_ats2:
            st.markdown("#### 📋 Section-by-Section ATS Breakdown")
            breakdown = ats["breakdown"]
            
            sections_data = [
                {"Section": "🛠️ Technical Skills", "Score": breakdown["skills"]["score"], "Max": breakdown["skills"]["max"]},
                {"Section": "💼 Work Experience", "Score": breakdown["experience"]["score"], "Max": breakdown["experience"]["max"]},
                {"Section": "🎓 Education", "Score": breakdown["education"]["score"], "Max": breakdown["education"]["max"]},
                {"Section": "🚀 Projects", "Score": breakdown["projects"]["score"], "Max": breakdown["projects"]["max"]},
                {"Section": "📞 Contact & Certifications", "Score": breakdown["contact_and_certs"]["score"], "Max": breakdown["contact_and_certs"]["max"]}
            ]
            
            for item in sections_data:
                pct = (item["Score"] / item["Max"]) * 100
                st.write(f"**{item['Section']}** ({item['Score']:.1f} / {item['Max']:.1f} pts)")
                st.progress(int(pct))
                
        st.markdown("---")
        st.markdown("#### 💡 Actionable ATS Optimization Recommendations")
        suggestions = ats.get("suggestions", [])
        if suggestions:
            for s in suggestions:
                st.markdown(f"• {s}")
        else:
            st.success("🎉 Excellent! Your resume satisfies all key ATS screening requirements with optimal keyword distribution.")


# ==============================================================================
# TAB 4: RESUME VS JOB DESCRIPTION MATCHING & GAP ANALYSIS
# ==============================================================================
with tab4:
    st.subheader("Resume vs Job Description Matching & Skill Gap Analysis")
    st.write("Match candidate resume against target Job Descriptions using Hybrid Semantic & TF-IDF similarity.")
    
    curr = st.session_state.get("current_resume")
    all_jobs = db.get_all_jobs()
    
    col_jd1, col_jd2 = st.columns([1.2, 1.8])
    
    with col_jd1:
        job_options = {f"{j['title']} ({j['department']})": j["id"] for j in all_jobs}
        job_options["-- Custom Job Description --"] = -1
        
        selected_job_label = st.selectbox("Select Target Job Opening", list(job_options.keys()))
        selected_job_id = job_options[selected_job_label]
        
        if selected_job_id != -1:
            job_obj = db.get_job_by_id(selected_job_id)
            target_job_title = job_obj["title"]
            target_job_text = job_obj["raw_text"]
            target_job_skills = job_obj["required_skills"]
            target_exp_req = float(job_obj["experience_required"])
        else:
            target_job_title = st.text_input("Job Title", "Senior Full Stack Engineer")
            target_exp_req = st.number_input("Required Experience (Years)", min_value=0.0, max_value=20.0, value=3.0)
            target_job_text = st.text_area(
                "Paste Custom Job Description",
                "Looking for a Senior Software Engineer skilled in Python, Django, PostgreSQL, Docker, and AWS.",
                height=160
            )
            target_job_skills = extract_skills(target_job_text)
            
        if st.button("🎯 Calculate Job Match & Skills Gap", type="primary", use_container_width=True):
            if not curr:
                st.error("Please load or upload a candidate resume first.")
            else:
                match_results = match_resume_to_job(
                    resume_text=curr["raw_text"],
                    candidate_skills=curr["skills"],
                    job_text=target_job_text,
                    job_required_skills=target_job_skills
                )
                
                ats_score = st.session_state["current_ats"]["ats_score"] if st.session_state.get("current_ats") else 75.0
                ranking_score = compute_ranking_score(
                    ats_score=ats_score,
                    match_percentage=match_results["match_percentage"],
                    experience_years=curr["experience_years"],
                    experience_required=target_exp_req
                )
                
                match_results["ranking_score"] = ranking_score
                match_results["target_job_title"] = target_job_title
                match_results["target_exp_req"] = target_exp_req
                st.session_state["current_match"] = match_results
                
                # Save evaluation to database if candidate and job exist in DB
                if curr.get("id") and selected_job_id != -1:
                    db.insert_or_update_evaluation(
                        resume_id=curr["id"],
                        job_id=selected_job_id,
                        ats_score=ats_score,
                        match_score=match_results["match_percentage"],
                        experience_years=curr["experience_years"],
                        ranking_score=ranking_score,
                        matching_skills=match_results["matching_skills"],
                        missing_skills=match_results["missing_skills"],
                        ai_feedback="",
                        interview_questions=[]
                    )
                st.success("Match calculation completed!")

    with col_jd2:
        m = st.session_state.get("current_match")
        if m:
            st.markdown(f"### Match Analysis for: **{m['target_job_title']}**")
            
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                st.markdown(f"""
                <div class="metric-glass-card">
                    <div class="card-title">Overall Job Match</div>
                    <div class="card-value" style="color: #22c55e;">{m['match_percentage']}%</div>
                </div>
                """, unsafe_allow_html=True)
            with mc2:
                st.markdown(f"""
                <div class="metric-glass-card">
                    <div class="card-title">Candidate Rank Score</div>
                    <div class="card-value" style="color: #60a5fa;">{m['ranking_score']:.1f}</div>
                </div>
                """, unsafe_allow_html=True)
            with mc3:
                st.markdown(f"""
                <div class="metric-glass-card">
                    <div class="card-title">Skill Overlap Ratio</div>
                    <div class="card-value" style="color: #c084fc;">{m['skill_match_ratio']}%</div>
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown("---")
            st.markdown("#### ✅ Matching Candidate Skills")
            if m["matching_skills"]:
                chips = "".join([f'<span class="skill-chip skill-chip-match">✓ {s}</span>' for s in m["matching_skills"]])
                st.markdown(chips, unsafe_allow_html=True)
            else:
                st.caption("No direct skill overlaps identified.")
                
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("#### ❌ Missing / Recommended Skills")
            if m["missing_skills"]:
                chips = "".join([f'<span class="skill-chip skill-chip-missing">✗ {s}</span>' for s in m["missing_skills"]])
                st.markdown(chips, unsafe_allow_html=True)
            else:
                st.success("Candidate covers 100% of required technical skills!")
                
            st.markdown("---")
            st.caption(f"Semantic Embedding Similarity: {m['semantic_similarity']}% | TF-IDF Keyword Match: {m['tfidf_similarity']}%")
        else:
            st.info("👈 Choose a job opening and click **Calculate Job Match** to view skill gap breakdown.")


# ==============================================================================
# TAB 5: AI EVALUATION & INTERVIEW GENERATOR (RAG)
# ==============================================================================
with tab5:
    st.subheader("AI-Powered Candidate Evaluation & Interview Generator")
    st.write("Generative AI & RAG analysis utilizing retrieved candidate context, identifying strengths, weaknesses, and tailored interview questions.")
    
    curr = st.session_state.get("current_resume")
    if not curr:
        st.warning("Please upload a resume in Tab 1 to run AI evaluations.")
    else:
        rag_eng = get_rag_engine(api_key=api_key_input)
        target_role = curr.get("predicted_role") or "Software Engineer"
        
        col_rag1, col_rag2 = st.columns([1, 1])
        
        with col_rag1:
            if st.button("🤖 Generate AI Candidate Evaluation", type="primary", use_container_width=True):
                with st.spinner("Retrieving resume chunks and running AI evaluation..."):
                    # Vector search for context
                    retrieved_chunks = vector_store.search(f"{curr['candidate_name']} {target_role} skills experience", top_k=3)
                    context_text = "\n---\n".join([c["content"] for c in retrieved_chunks]) if retrieved_chunks else curr["raw_text"][:1500]
                    
                    eval_out = rag_eng.evaluate_candidate(
                        candidate_name=curr["candidate_name"],
                        skills=curr["skills"],
                        experience_years=curr["experience_years"],
                        target_role=target_role,
                        resume_text=curr["raw_text"],
                        vector_context=context_text
                    )
                    st.session_state["current_ai_eval"] = eval_out
                    
            ai_eval = st.session_state.get("current_ai_eval")
            if ai_eval:
                st.markdown("#### 🌟 Executive Recruiter Summary")
                st.info(ai_eval.get("executive_summary", ""))
                
                st.markdown("#### 💪 Key Strengths")
                for s in ai_eval.get("strengths", []):
                    st.markdown(f"• {s}")
                    
                st.markdown("#### ⚠️ Areas for Improvement & Gaps")
                for w in ai_eval.get("weaknesses", []):
                    st.markdown(f"• {w}")
                    
                st.markdown("#### 🚀 Career & Role Recommendations")
                for r in ai_eval.get("suitable_roles", []):
                    st.markdown(f"• **{r}**")

        with col_rag2:
            st.markdown("#### 🎙️ AI Technical Interview Question Generator")
            num_qs = st.slider("Number of Questions", min_value=3, max_value=8, value=5)
            
            if st.button("⚡ Generate Tailored Interview Questions", use_container_width=True):
                with st.spinner("Generating targeted questions based on candidate skills..."):
                    questions = rag_eng.generate_interview_questions(
                        candidate_name=curr["candidate_name"],
                        skills=curr["skills"],
                        target_role=target_role,
                        num_questions=num_qs
                    )
                    st.session_state["current_interview_qs"] = questions
                    
            iqs = st.session_state.get("current_interview_qs")
            if iqs:
                for idx, q in enumerate(iqs):
                    with st.expander(f"Q{idx+1} [{q.get('skill', 'Core')} - {q.get('difficulty', 'Mid')}]: {q.get('question')}", expanded=True):
                        st.markdown(f"**Question:** {q.get('question')}")
                        st.markdown(f"**Evaluation Criteria:** `{q.get('sample_answer_hint')}`")


# ==============================================================================
# TAB 6: RECRUITER DASHBOARD & CANDIDATE RANKING
# ==============================================================================
with tab6:
    st.subheader("Recruiter Analytics Dashboard & Candidate Leaderboard")
    
    all_resumes = db.get_all_resumes()
    all_jobs = db.get_all_jobs()
    
    if not all_resumes:
        st.info("No candidates in the database yet. Upload resumes in Tab 1 to populate the dashboard.")
    else:
        # High-level KPIs
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        with kpi1:
            st.markdown(f"""
            <div class="metric-glass-card">
                <div class="card-title">Total Resumes</div>
                <div class="card-value">{len(all_resumes)}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with kpi2:
            avg_ats = np.mean([r.get("ats_score", 0.0) for r in all_resumes])
            st.markdown(f"""
            <div class="metric-glass-card">
                <div class="card-title">Average ATS Score</div>
                <div class="card-value" style="color: #60a5fa;">{avg_ats:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
            
        with kpi3:
            avg_exp = np.mean([r.get("experience_years", 0.0) for r in all_resumes])
            st.markdown(f"""
            <div class="metric-glass-card">
                <div class="card-title">Avg Experience</div>
                <div class="card-value" style="color: #c084fc;">{avg_exp:.1f} Yrs</div>
            </div>
            """, unsafe_allow_html=True)
            
        with kpi4:
            st.markdown(f"""
            <div class="metric-glass-card">
                <div class="card-title">Active Job Roles</div>
                <div class="card-value" style="color: #22c55e;">{len(all_jobs)}</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("---")
        
        # Recruiter Visual Analytics
        dash_c1, dash_c2 = st.columns(2)
        
        with dash_c1:
            st.markdown("#### 🏆 Most In-Demand Skills in Candidate Pool")
            skill_counts = {}
            for r in all_resumes:
                for s in r.get("skills", []):
                    skill_counts[s] = skill_counts.get(s, 0) + 1
                    
            if skill_counts:
                top_skills = sorted(skill_counts.items(), key=lambda x: x[1], reverse=True)[:10]
                df_skills = pd.DataFrame(top_skills, columns=["Skill", "Count"])
                fig_s = px.bar(
                    df_skills, x="Count", y="Skill", orientation="h",
                    color="Count", color_continuous_scale="Viridis", text="Count"
                )
                fig_s.update_layout(yaxis=dict(autorange="reversed"), template="plotly_dark", height=320, margin=dict(l=0, r=0, t=20, b=0))
                st.plotly_chart(fig_s, use_container_width=True)
                
        with dash_c2:
            st.markdown("#### 🎯 Predicted Role Distribution")
            role_counts = {}
            for r in all_resumes:
                role = r.get("predicted_role", "Unassigned")
                role_counts[role] = role_counts.get(role, 0) + 1
                
            if role_counts:
                df_roles = pd.DataFrame(list(role_counts.items()), columns=["Role", "Count"])
                fig_r = px.pie(df_roles, names="Role", values="Count", hole=0.45, color_discrete_sequence=px.colors.qualitative.Pastel)
                fig_r.update_layout(template="plotly_dark", height=320, margin=dict(l=0, r=0, t=20, b=0))
                st.plotly_chart(fig_r, use_container_width=True)

        st.markdown("---")
        
        # Candidate Leaderboard for Selected Job
        st.markdown("### 🥇 Candidate Ranking Leaderboard")
        st.caption("Rank Formula: Score = (ATS × 0.40) + (Job Match × 0.40) + (Experience × 0.20)")
        
        job_map = {f"{j['title']} ({j['department']})": j["id"] for j in all_jobs}
        if job_map:
            chosen_job_lbl = st.selectbox("Select Job to View Candidate Ranking", list(job_map.keys()), key="rank_job_select")
            chosen_jid = job_map[chosen_job_lbl]
            
            # Compute rankings across all resumes for this job
            job_obj = db.get_job_by_id(chosen_jid)
            leaderboard = []
            
            for r in all_resumes:
                match_res = match_resume_to_job(
                    resume_text=r["raw_text"],
                    candidate_skills=r["skills"],
                    job_text=job_obj["raw_text"],
                    job_required_skills=job_obj["required_skills"]
                )
                rank_score = compute_ranking_score(
                    ats_score=r["ats_score"],
                    match_percentage=match_res["match_percentage"],
                    experience_years=r["experience_years"],
                    experience_required=float(job_obj["experience_required"])
                )
                leaderboard.append({
                    "Candidate": r["candidate_name"],
                    "Email": r["email"],
                    "Predicted Role": r["predicted_role"],
                    "Experience": f"{r['experience_years']:.1f} Yrs",
                    "ATS Score": f"{r['ats_score']:.1f}%",
                    "Job Match": f"{match_res['match_percentage']:.1f}%",
                    "Rank Score": rank_score
                })
                
            leaderboard = sorted(leaderboard, key=lambda x: x["Rank Score"], reverse=True)
            df_leaderboard = pd.DataFrame(leaderboard)
            
            st.dataframe(
                df_leaderboard.style.background_gradient(subset=["Rank Score"], cmap="Greens"),
                use_container_width=True,
                height=260
            )
            
            # Export Report
            csv_data = df_leaderboard.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export Candidate Rankings to CSV",
                data=csv_data,
                file_name=f"candidate_rankings_{job_obj['title'].lower().replace(' ', '_')}.csv",
                mime="text/csv",
                use_container_width=True
            )
