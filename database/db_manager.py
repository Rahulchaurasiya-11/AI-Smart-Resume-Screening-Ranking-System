"""
SQLite Database Manager for AI Smart Resume Screening System.
Manages resumes, job postings, candidate evaluations, and rankings.
"""

import sqlite3
import json
import os
from datetime import datetime
from typing import List, Dict, Any, Optional

DB_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(DB_DIR, "resume.db")


class DatabaseManager:
    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.init_db()

    def get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self):
        """Initializes database schema."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Resumes Table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS resumes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT,
                candidate_name TEXT,
                email TEXT,
                phone TEXT,
                skills TEXT,             -- JSON list
                education TEXT,          -- JSON list
                experience TEXT,         -- JSON list
                experience_years REAL DEFAULT 0.0,
                certifications TEXT,     -- JSON list
                projects TEXT,           -- JSON list
                raw_text TEXT,
                predicted_role TEXT,
                ml_role_confidence REAL DEFAULT 0.0,
                lstm_role TEXT,
                lstm_confidence REAL DEFAULT 0.0,
                ats_score REAL DEFAULT 0.0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """)

            # Job Descriptions Table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS job_descriptions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                department TEXT,
                experience_required REAL DEFAULT 0.0,
                required_skills TEXT,     -- JSON list
                raw_text TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """)

            # Candidate Evaluations Table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                resume_id INTEGER,
                job_id INTEGER,
                ats_score REAL DEFAULT 0.0,
                match_score REAL DEFAULT 0.0,
                experience_years REAL DEFAULT 0.0,
                ranking_score REAL DEFAULT 0.0,
                matching_skills TEXT,     -- JSON list
                missing_skills TEXT,      -- JSON list
                ai_feedback TEXT,
                interview_questions TEXT, -- JSON list
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (resume_id) REFERENCES resumes(id) ON DELETE CASCADE,
                FOREIGN KEY (job_id) REFERENCES job_descriptions(id) ON DELETE CASCADE
            );
            """)
            conn.commit()

    # --- Resume Operations ---
    def insert_resume(self, data: Dict[str, Any]) -> int:
        """Inserts or updates a candidate resume record."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO resumes (
                filename, candidate_name, email, phone, skills, education,
                experience, experience_years, certifications, projects,
                raw_text, predicted_role, ml_role_confidence,
                lstm_role, lstm_confidence, ats_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                data.get("filename", "unknown"),
                data.get("candidate_name", "Anonymous Candidate"),
                data.get("email", ""),
                data.get("phone", ""),
                json.dumps(data.get("skills", [])),
                json.dumps(data.get("education", [])),
                json.dumps(data.get("experience", [])),
                float(data.get("experience_years", 0.0)),
                json.dumps(data.get("certifications", [])),
                json.dumps(data.get("projects", [])),
                data.get("raw_text", ""),
                data.get("predicted_role", "Unassigned"),
                float(data.get("ml_role_confidence", 0.0)),
                data.get("lstm_role", "Unassigned"),
                float(data.get("lstm_confidence", 0.0)),
                float(data.get("ats_score", 0.0))
            ))
            conn.commit()
            return cursor.lastrowid

    def update_resume_predictions(self, resume_id: int, ml_role: str, ml_conf: float,
                                  lstm_role: str, lstm_conf: float, ats_score: float):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            UPDATE resumes
            SET predicted_role = ?, ml_role_confidence = ?,
                lstm_role = ?, lstm_confidence = ?, ats_score = ?
            WHERE id = ?
            """, (ml_role, ml_conf, lstm_role, lstm_conf, ats_score, resume_id))
            conn.commit()

    def get_all_resumes(self) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM resumes ORDER BY id DESC")
            rows = cursor.fetchall()
            results = []
            for row in rows:
                item = dict(row)
                item["skills"] = json.loads(item["skills"]) if item.get("skills") else []
                item["education"] = json.loads(item["education"]) if item.get("education") else []
                item["experience"] = json.loads(item["experience"]) if item.get("experience") else []
                item["certifications"] = json.loads(item["certifications"]) if item.get("certifications") else []
                item["projects"] = json.loads(item["projects"]) if item.get("projects") else []
                results.append(item)
            return results

    def get_resume_by_id(self, resume_id: int) -> Optional[Dict[str, Any]]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM resumes WHERE id = ?", (resume_id,))
            row = cursor.fetchone()
            if not row:
                return None
            item = dict(row)
            item["skills"] = json.loads(item["skills"]) if item.get("skills") else []
            item["education"] = json.loads(item["education"]) if item.get("education") else []
            item["experience"] = json.loads(item["experience"]) if item.get("experience") else []
            item["certifications"] = json.loads(item["certifications"]) if item.get("certifications") else []
            item["projects"] = json.loads(item["projects"]) if item.get("projects") else []
            return item

    def delete_resume(self, resume_id: int):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM resumes WHERE id = ?", (resume_id,))
            cursor.execute("DELETE FROM evaluations WHERE resume_id = ?", (resume_id,))
            conn.commit()

    # --- Job Description Operations ---
    def insert_job(self, title: str, department: str, experience_req: float,
                   required_skills: List[str], raw_text: str) -> int:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO job_descriptions (title, department, experience_required, required_skills, raw_text)
            VALUES (?, ?, ?, ?, ?)
            """, (title, department, experience_req, json.dumps(required_skills), raw_text))
            conn.commit()
            return cursor.lastrowid

    def get_all_jobs(self) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM job_descriptions ORDER BY id DESC")
            rows = cursor.fetchall()
            results = []
            for row in rows:
                item = dict(row)
                item["required_skills"] = json.loads(item["required_skills"]) if item.get("required_skills") else []
                results.append(item)
            return results

    def get_job_by_id(self, job_id: int) -> Optional[Dict[str, Any]]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM job_descriptions WHERE id = ?", (job_id,))
            row = cursor.fetchone()
            if not row:
                return None
            item = dict(row)
            item["required_skills"] = json.loads(item["required_skills"]) if item.get("required_skills") else []
            return item

    # --- Evaluation & Ranking Operations ---
    def insert_or_update_evaluation(self, resume_id: int, job_id: int,
                                    ats_score: float, match_score: float,
                                    experience_years: float, ranking_score: float,
                                    matching_skills: List[str], missing_skills: List[str],
                                    ai_feedback: str, interview_questions: List[str]) -> int:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # Check if exists
            cursor.execute("SELECT id FROM evaluations WHERE resume_id = ? AND job_id = ?", (resume_id, job_id))
            row = cursor.fetchone()
            if row:
                eval_id = row["id"]
                cursor.execute("""
                UPDATE evaluations SET
                    ats_score = ?, match_score = ?, experience_years = ?, ranking_score = ?,
                    matching_skills = ?, missing_skills = ?, ai_feedback = ?, interview_questions = ?,
                    created_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """, (
                    ats_score, match_score, experience_years, ranking_score,
                    json.dumps(matching_skills), json.dumps(missing_skills),
                    ai_feedback, json.dumps(interview_questions), eval_id
                ))
            else:
                cursor.execute("""
                INSERT INTO evaluations (
                    resume_id, job_id, ats_score, match_score, experience_years,
                    ranking_score, matching_skills, missing_skills, ai_feedback, interview_questions
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    resume_id, job_id, ats_score, match_score, experience_years,
                    ranking_score, json.dumps(matching_skills), json.dumps(missing_skills),
                    ai_feedback, json.dumps(interview_questions)
                ))
                eval_id = cursor.lastrowid
            conn.commit()
            return eval_id

    def get_rankings_for_job(self, job_id: int) -> List[Dict[str, Any]]:
        """Returns ranked candidates for a specific job description."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT e.*, r.candidate_name, r.email, r.phone, r.predicted_role, r.skills as candidate_skills
            FROM evaluations e
            JOIN resumes r ON e.resume_id = r.id
            WHERE e.job_id = ?
            ORDER BY e.ranking_score DESC, e.match_score DESC
            """, (job_id,))
            rows = cursor.fetchall()
            results = []
            for row in rows:
                item = dict(row)
                item["matching_skills"] = json.loads(item["matching_skills"]) if item.get("matching_skills") else []
                item["missing_skills"] = json.loads(item["missing_skills"]) if item.get("missing_skills") else []
                item["interview_questions"] = json.loads(item["interview_questions"]) if item.get("interview_questions") else []
                item["candidate_skills"] = json.loads(item["candidate_skills"]) if item.get("candidate_skills") else []
                results.append(item)
            return results

    def clear_all_data(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM evaluations")
            cursor.execute("DELETE FROM resumes")
            cursor.execute("DELETE FROM job_descriptions")
            conn.commit()
