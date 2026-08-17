"""
Automated Test Suite for AI Smart Resume Screening System.
Tests NLP processor, Resume Parser, ATS Scorer, Job Matcher, Database, and Predictor.
"""

import os
import sys
import unittest
import tempfile

# Add project root to path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from utils.nlp_processor import clean_text_for_nlp, tokenize_text, remove_stopwords, lemmatize_tokens, preprocess_pipeline
from utils.parser import extract_email, extract_phone, extract_name, extract_skills, extract_education, extract_experience_years, parse_resume
from utils.ats import calculate_ats_score
from utils.matcher import match_resume_to_job, compute_ranking_score
from utils.rag_engine import RAGEngine
from database.db_manager import DatabaseManager


class TestNLPProcessor(unittest.TestCase):
    def test_text_cleaning(self):
        text = "Contact me at user@example.com! Visit https://example.com. Developed C++, C#, and Python algorithms."
        cleaned = clean_text_for_nlp(text)
        self.assertNotIn("http", cleaned)
        self.assertNotIn("@", cleaned)
        self.assertIn("c++", cleaned)
        self.assertIn("c#", cleaned)
        self.assertIn("python", cleaned)

    def test_tokenization_and_lemmatization(self):
        text = "The software engineers developed multiple high-performance microservices."
        proc_text, lemmas = preprocess_pipeline(text)
        self.assertTrue(len(lemmas) > 0)
        self.assertIn("engineer", lemmas)
        self.assertIn("microservice", lemmas)


class TestResumeParser(unittest.TestCase):
    def setUp(self):
        self.sample_text = """
Rahul Sharma
rahul.sharma@example.com | +91-9876543210
Bangalore, India

SUMMARY
Senior Python and Machine Learning Engineer with 5+ years of experience in AI, TensorFlow, and Docker.

TECHNICAL SKILLS
Python, Machine Learning, Deep Learning, TensorFlow, Scikit-Learn, SQL, Docker, FastAPI, Git

EXPERIENCE
Lead ML Engineer | Tech Corp | 2021 - Present
- Designed predictive deep learning models with 94% accuracy.
- Optimized REST API throughput using FastAPI and Docker.

EDUCATION
B.Tech in Computer Science - IIT Bombay

CERTIFICATIONS
- AWS Certified Machine Learning Specialist
"""

    def test_email_extraction(self):
        email = extract_email(self.sample_text)
        self.assertEqual(email, "rahul.sharma@example.com")

    def test_phone_extraction(self):
        phone = extract_phone(self.sample_text)
        self.assertTrue(len(phone) >= 10)

    def test_name_extraction(self):
        name = extract_name(self.sample_text)
        self.assertEqual(name, "Rahul Sharma")

    def test_skills_extraction(self):
        skills = extract_skills(self.sample_text)
        self.assertIn("Python", skills)
        self.assertIn("Machine Learning", skills)
        self.assertIn("Docker", skills)
        self.assertIn("FastAPI", skills)

    def test_experience_years(self):
        exp_years = extract_experience_years(self.sample_text)
        self.assertGreaterEqual(exp_years, 3.0)


class TestATSScorer(unittest.TestCase):
    def test_ats_calculation(self):
        parsed = {
            "raw_text": "Experienced Python Engineer with 5 years experience. B.Tech degree. AWS Certified. Projects on GitHub.",
            "skills": ["Python", "Django", "PostgreSQL", "Docker", "Git", "Redis", "FastAPI", "Linux"],
            "education": ["B.Tech in Computer Science"],
            "experience": ["5 years at Tech Corp"],
            "experience_years": 5.0,
            "projects": ["Project Alpha", "Project Beta"],
            "certifications": ["AWS Certified Developer"],
            "email": "test@test.com",
            "phone": "+91-9876543210"
        }
        res = calculate_ats_score(parsed)
        self.assertIn("ats_score", res)
        self.assertGreater(res["ats_score"], 70.0)
        self.assertIn("breakdown", res)


class TestMatcherAndRanking(unittest.TestCase):
    def test_job_matching(self):
        resume_text = "Python developer with Django, PostgreSQL, Docker, and REST API experience."
        cand_skills = ["Python", "Django", "PostgreSQL", "Docker"]
        job_text = "Looking for Senior Python Developer with Python, Django, FastAPI, Docker, and Kubernetes."
        job_skills = ["Python", "Django", "FastAPI", "Docker", "Kubernetes"]
        
        match_res = match_resume_to_job(resume_text, cand_skills, job_text, job_skills)
        self.assertGreater(match_res["match_percentage"], 40.0)
        self.assertIn("Python", match_res["matching_skills"])
        self.assertIn("Kubernetes", match_res["missing_skills"])

    def test_ranking_formula(self):
        rank = compute_ranking_score(ats_score=85.0, match_percentage=80.0, experience_years=4.0, experience_required=3.0)
        self.assertTrue(0 <= rank <= 100)


class TestDatabaseManager(unittest.TestCase):
    def setUp(self):
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
        self.temp_db.close()
        self.db = DatabaseManager(self.temp_db.name)

    def tearDown(self):
        if os.path.exists(self.temp_db.name):
            try:
                os.remove(self.temp_db.name)
            except Exception:
                pass

    def test_db_crud(self):
        res_id = self.db.insert_resume({
            "filename": "test.pdf",
            "candidate_name": "Test Candidate",
            "email": "candidate@test.com",
            "phone": "9998887776",
            "skills": ["Python", "SQL"],
            "education": ["B.Tech"],
            "experience_years": 3.5,
            "raw_text": "Sample text",
            "predicted_role": "Python Developer",
            "ml_role_confidence": 92.5,
            "ats_score": 84.0
        })
        self.assertIsInstance(res_id, int)
        
        fetched = self.db.get_resume_by_id(res_id)
        self.assertEqual(fetched["candidate_name"], "Test Candidate")
        self.assertIn("Python", fetched["skills"])

        job_id = self.db.insert_job("Python Dev", "Eng", 3.0, ["Python", "SQL"], "Job description text")
        self.assertIsInstance(job_id, int)

        eval_id = self.db.insert_or_update_evaluation(
            resume_id=res_id, job_id=job_id, ats_score=84.0, match_score=90.0,
            experience_years=3.5, ranking_score=88.0, matching_skills=["Python"],
            missing_skills=[], ai_feedback="Good candidate", interview_questions=["Q1"]
        )
        self.assertIsInstance(eval_id, int)

        rankings = self.db.get_rankings_for_job(job_id)
        self.assertEqual(len(rankings), 1)
        self.assertEqual(rankings[0]["candidate_name"], "Test Candidate")


class TestRAGEngine(unittest.TestCase):
    def test_offline_eval_and_questions(self):
        engine = RAGEngine()
        evaluation = engine.evaluate_candidate(
            candidate_name="Test Dev",
            skills=["Python", "Machine Learning", "Docker"],
            experience_years=3.0,
            target_role="Data Scientist",
            resume_text="Resume text"
        )
        self.assertIn("strengths", evaluation)
        self.assertIn("weaknesses", evaluation)
        self.assertIn("suitable_roles", evaluation)

        questions = engine.generate_interview_questions(
            candidate_name="Test Dev",
            skills=["Python", "Machine Learning"],
            target_role="Data Scientist",
            num_questions=4
        )
        self.assertTrue(len(questions) >= 1)
        self.assertIn("question", questions[0])


if __name__ == "__main__":
    unittest.main()
