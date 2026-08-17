"""
Resume vs Job Description Matching Engine.
Calculates similarity score, identifies matching vs missing skills, and computes candidate ranking.
"""

import re
from typing import Dict, List, Any, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .nlp_processor import preprocess_pipeline
from .parser import extract_skills

# Optional SentenceTransformers for semantic matching
try:
    from sentence_transformers import SentenceTransformer, util
    _st_model = None
    def get_sentence_transformer():
        global _st_model
        if _st_model is None:
            try:
                _st_model = SentenceTransformer('all-MiniLM-L6-v2')
            except Exception:
                _st_model = False
        return _st_model
except ImportError:
    def get_sentence_transformer():
        return False


def calculate_tfidf_similarity(text1: str, text2: str) -> float:
    """Calculates cosine similarity between two texts using TF-IDF representation."""
    if not text1.strip() or not text2.strip():
        return 0.0
    
    clean1, _ = preprocess_pipeline(text1)
    clean2, _ = preprocess_pipeline(text2)
    
    if not clean1 or not clean2:
        return 0.0
    
    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
        tfidf_matrix = vectorizer.fit_transform([clean1, clean2])
        sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return float(sim)
    except Exception:
        return 0.0


def calculate_semantic_similarity(text1: str, text2: str) -> float:
    """Calculates semantic embedding similarity using Sentence Transformers if available."""
    st_model = get_sentence_transformer()
    if st_model and st_model is not False:
        try:
            emb1 = st_model.encode(text1, convert_to_tensor=True)
            emb2 = st_model.encode(text2, convert_to_tensor=True)
            cos_sim = util.cos_sim(emb1, emb2).item()
            return max(0.0, min(1.0, float(cos_sim)))
        except Exception:
            pass
    return calculate_tfidf_similarity(text1, text2)


def match_resume_to_job(resume_text: str, candidate_skills: List[str],
                        job_text: str, job_required_skills: List[str] = None) -> Dict[str, Any]:
    """
    Compares candidate resume against a job description.
    
    Returns:
    - match_percentage (0 - 100%)
    - matching_skills (List[str])
    - missing_skills (List[str])
    - tfidf_similarity (0 - 1)
    - semantic_similarity (0 - 1)
    """
    if not job_required_skills:
        job_required_skills = extract_skills(job_text)
    
    if not candidate_skills:
        candidate_skills = extract_skills(resume_text)

    # Normalize skill sets (case insensitive matching)
    cand_skills_lower = {s.lower(): s for s in candidate_skills}
    job_skills_lower = {s.lower(): s for s in job_required_skills}
    
    # Also check if job required skills are directly mentioned in raw resume text
    resume_lower = resume_text.lower()
    for s_low, s_orig in job_skills_lower.items():
        if s_low in resume_lower and s_low not in cand_skills_lower:
            cand_skills_lower[s_low] = s_orig

    matching_skills = []
    missing_skills = []
    
    for s_low, s_orig in job_skills_lower.items():
        if s_low in cand_skills_lower:
            matching_skills.append(s_orig)
        else:
            missing_skills.append(s_orig)

    # Skill match ratio
    if job_skills_lower:
        skill_match_ratio = len(matching_skills) / len(job_skills_lower)
    else:
        skill_match_ratio = 0.5

    # Text similarities
    tfidf_sim = calculate_tfidf_similarity(resume_text, job_text)
    sem_sim = calculate_semantic_similarity(resume_text, job_text)

    # Weighted Composite Match Score:
    # 50% Skill overlap + 25% Semantic similarity + 25% TF-IDF keyword similarity
    composite_score = (skill_match_ratio * 0.50) + (sem_sim * 0.25) + (tfidf_sim * 0.25)
    match_percentage = round(composite_score * 100, 1)
    match_percentage = max(0.0, min(100.0, match_percentage))

    return {
        "match_percentage": match_percentage,
        "matching_skills": sorted(matching_skills),
        "missing_skills": sorted(missing_skills),
        "skill_match_ratio": round(skill_match_ratio * 100, 1),
        "tfidf_similarity": round(tfidf_sim * 100, 1),
        "semantic_similarity": round(sem_sim * 100, 1)
    }


def compute_ranking_score(ats_score: float, match_percentage: float,
                          experience_years: float, experience_required: float = 3.0) -> float:
    """
    Ranking Formula:
    Ranking Score = (ATS Score * 0.4) + (Job Match * 0.4) + (Experience Score * 0.2)
    
    Where Experience Score is normalized (0-100) based on required experience.
    """
    if experience_required <= 0:
        experience_required = 3.0

    exp_ratio = min(experience_years / experience_required, 1.5) / 1.5
    exp_score_100 = exp_ratio * 100.0

    ranking_score = (ats_score * 0.40) + (match_percentage * 0.40) + (exp_score_100 * 0.20)
    return round(max(0.0, min(100.0, ranking_score)), 2)
