"""
RAG (Retrieval-Augmented Generation) & LLM Candidate Evaluation Engine.
Provides candidate summaries, strengths, weaknesses, career recommendations, and tailored interview questions.
Supports Google Gemini API, Local Ollama, and an advanced Offline Expert System.
"""

import os
import json
import re
import urllib.request
import urllib.parse
from typing import Dict, List, Any, Optional
from dotenv import load_dotenv

load_dotenv()

try:
    import google.generativeai as genai
except ImportError:
    genai = None

# Curated Technical Interview Questions Bank for High-Grade Offline Generator
INTERVIEW_QUESTION_BANK = {
    "python": [
        "Explain the difference between deep copy and shallow copy in Python.",
        "How does Python memory management and garbage collection (reference counting & cyclic GC) work?",
        "What are Python decorators and generators? Provide a practical real-world use case for each.",
        "How do GIL (Global Interpreter Lock) and multiprocessing vs multithreading impact CPU-bound Python tasks?"
    ],
    "java": [
        "Explain the internal working of HashMap in Java (buckets, hashing, collision resolution & treeify).",
        "What is the difference between Spring Bean scopes: Singleton vs Prototype?",
        "How does JPA Hibernate handle Lazy Loading vs Eager Loading, and how do you resolve the N+1 select problem?",
        "Explain ACID properties and how distributed transactions are handled in microservices (Saga pattern)."
    ],
    "machine learning": [
        "Explain the bias-variance tradeoff and methods to mitigate overfitting in complex models.",
        "What is the difference between Bagging (Random Forests) and Boosting (XGBoost/LightGBM)?",
        "How do you handle severe class imbalance in classification datasets (SMOTE, focal loss, class weights)?",
        "Explain precision, recall, F1-score, and ROC-AUC curve. When would you prioritize recall over precision?"
    ],
    "deep learning": [
        "Explain the vanishing gradient problem and how Residual connections (ResNets) or LSTM gates solve it.",
        "What is the difference between Batch Normalization and Layer Normalization?",
        "How does the Self-Attention mechanism in Transformers calculate Query, Key, and Value weights?",
        "Explain the architecture of an LSTM cell (Forget Gate, Input Gate, Cell State, Output Gate)."
    ],
    "nlp": [
        "Explain the difference between Word2Vec, TF-IDF, and contextual Transformer embeddings like BERT.",
        "How does Retrieval-Augmented Generation (RAG) improve LLM factual accuracy and prevent hallucinations?",
        "What is the difference between extractive and generative summarization?",
        "Explain tokenization subword algorithms such as Byte-Pair Encoding (BPE) and WordPiece."
    ],
    "sql": [
        "What is the difference between clustered and non-clustered indexes in SQL databases?",
        "Explain SQL Window Functions: ROW_NUMBER(), RANK(), and DENSE_RANK() with examples.",
        "How would you optimize a slow-running SQL query with multiple joins?",
        "Explain database isolation levels and the phantom read phenomenon."
    ],
    "react": [
        "Explain the Virtual DOM reconciliation algorithm and React Fiber architecture.",
        "What is the difference between useEffect, useMemo, and useCallback hooks?",
        "How do you manage complex global state in modern React applications (Redux Toolkit vs Zustand vs Context)?",
        "How does Server-Side Rendering (SSR) in Next.js differ from Client-Side Rendering (CSR)?"
    ],
    "docker": [
        "What is the difference between a Docker Image layer and a running Container?",
        "How do multi-stage Docker builds optimize image size and security in production?",
        "Explain Docker networking modes (bridge, host, overlay, macvlan).",
        "How do you manage persistent volumes and stateful services in Docker?"
    ],
    "kubernetes": [
        "Explain the core components of the Kubernetes Control Plane (API Server, etcd, Scheduler, Controller Manager).",
        "What is the difference between a Deployment, StatefulSet, and DaemonSet?",
        "How does Kubernetes Ingress differ from NodePort and LoadBalancer services?",
        "Explain how Kubernetes Horizontal Pod Autoscaler (HPA) works with custom metrics."
    ],
    "aws": [
        "Explain the difference between Amazon S3 storage tiers and lifecycle policies.",
        "How do VPC peering, NAT Gateways, and Security Groups work to secure multi-tier architectures?",
        "What is the difference between AWS Lambda event sources and provisioned concurrency?",
        "How do IAM Roles, Policies, and AssumeRole work in cross-account access?"
    ],
    "devops": [
        "Explain how Blue-Green and Canary deployment strategies minimize downtime and deployment risk.",
        "What is Infrastructure as Code (IaC) and how does Terraform manage remote state and state locking?",
        "How do you build a secure CI/CD pipeline incorporating SAST, DAST, and container vulnerability scanning?",
        "Explain Prometheus scraping architecture and alerting rules."
    ],
    "cyber security": [
        "Explain the OWASP Top 10 vulnerabilities with focus on SQL Injection and Cross-Site Scripting (XSS).",
        "What is the difference between symmetric and asymmetric encryption (RSA, AES, Elliptic Curves)?",
        "How does a Security Operations Center (SOC) prioritize and triage SIEM alerts?",
        "Explain zero-trust security architecture principles."
    ]
}


class RAGEngine:
    def __init__(self, gemini_api_key: Optional[str] = None, ollama_url: str = "http://localhost:11434"):
        self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY", "")
        self.ollama_url = ollama_url
        self._setup_gemini()

    def _setup_gemini(self):
        if self.gemini_api_key and genai:
            try:
                genai.configure(api_key=self.gemini_api_key)
            except Exception as e:
                print(f"[RAGEngine] Gemini config error: {e}")

    def call_gemini(self, prompt: str) -> Optional[str]:
        """Calls Google Gemini API."""
        if not self.gemini_api_key or not genai:
            return None
        try:
            model = genai.GenerativeModel("gemini-1.5-flash")
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            print(f"[RAGEngine] Gemini API request failed: {e}")
            return None

    def call_ollama(self, prompt: str, model_name: str = "llama3") -> Optional[str]:
        """Calls local Ollama instance if active."""
        try:
            url = f"{self.ollama_url}/api/generate"
            payload = json.dumps({"model": model_name, "prompt": prompt, "stream": False}).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode())
                return data.get("response")
        except Exception:
            return None

    def evaluate_candidate(self, candidate_name: str, skills: List[str],
                           experience_years: float, target_role: str,
                           resume_text: str, vector_context: str = "") -> Dict[str, Any]:
        """
        Performs candidate evaluation (Strengths, Weaknesses, Missing Skills, Suitable Roles, Career Recommendations).
        Uses Gemini API -> Ollama -> Offline Expert System.
        """
        prompt = f"""
You are an expert Executive Technical Recruiter and Career Advisor.
Evaluate this candidate resume against the target role '{target_role}':

Candidate Name: {candidate_name}
Target Role: {target_role}
Experience: {experience_years} years
Skills: {", ".join(skills)}

Resume Snippet Context:
{vector_context or resume_text[:1500]}

Provide structured evaluation in JSON format with keys:
- strengths: List of 3-4 bullet points highlighting key advantages.
- weaknesses: List of 2-3 areas for improvement.
- missing_skills: List of recommended skills to learn for {target_role}.
- suitable_roles: List of 3-4 other matching job roles.
- career_suggestions: 2-3 strategic tips for career progression.
- executive_summary: A 3-sentence professional recruiter summary.
"""
        # Try Gemini
        gemini_out = self.call_gemini(prompt)
        if gemini_out:
            parsed = self._extract_json_or_parse(gemini_out)
            if parsed:
                return parsed

        # Try Ollama
        ollama_out = self.call_ollama(prompt)
        if ollama_out:
            parsed = self._extract_json_or_parse(ollama_out)
            if parsed:
                return parsed

        # Offline Expert Fallback
        return self._offline_candidate_evaluation(candidate_name, skills, experience_years, target_role, resume_text)

    def generate_interview_questions(self, candidate_name: str, skills: List[str],
                                    target_role: str, num_questions: int = 5) -> List[Dict[str, str]]:
        """
        Generates tailored technical and behavioral interview questions based on skills and role.
        """
        prompt = f"""
Generate {num_questions} targeted technical and problem-solving interview questions for {candidate_name} applying for {target_role}.
Candidate Skills: {", ".join(skills)}

Output format: JSON array of objects, where each object has:
- "skill": The specific technology or domain tested
- "question": The detailed interview question
- "difficulty": "Junior", "Mid", or "Senior"
- "sample_answer_hint": Key concepts the candidate should mention
"""
        gemini_out = self.call_gemini(prompt)
        if gemini_out:
            try:
                clean_json = re.sub(r'```json\s*|\s*```', '', gemini_out).strip()
                data = json.loads(clean_json)
                if isinstance(data, list) and len(data) > 0:
                    return data
            except Exception:
                pass

        # Offline Question Generator
        return self._offline_interview_questions(skills, target_role, num_questions)

    def _offline_candidate_evaluation(self, candidate_name: str, skills: List[str],
                                     experience_years: float, target_role: str,
                                     resume_text: str) -> Dict[str, Any]:
        """Offline Expert Rule Engine for Candidate Evaluation."""
        skills_set = {s.lower() for s in skills}
        
        # Strengths
        strengths = []
        if len(skills) >= 6:
            strengths.append(f"Demonstrates a diverse technical toolkit with {len(skills)} verified skills across core stacks.")
        if experience_years >= 3.0:
            strengths.append(f"Solid industry tenure of ~{experience_years:.1f} years showcasing sustained professional experience.")
        else:
            strengths.append("High foundational potential with relevant academic and project exposure.")
            
        if any(k in skills_set for k in ["docker", "kubernetes", "aws", "ci/cd"]):
            strengths.append("Strong cloud-native and DevOps deployment competencies.")
        if any(k in skills_set for k in ["machine learning", "deep learning", "tensorflow", "pytorch", "nlp", "llm"]):
            strengths.append("Expertise in modern AI, Machine Learning, and predictive pipeline modeling.")
        if any(k in skills_set for k in ["react", "node.js", "django", "spring boot", "fastapi"]):
            strengths.append("Practical experience building scalable full-stack and backend microservices.")

        if not strengths:
            strengths.append("Good foundational baseline with adaptable software engineering principles.")

        # Weaknesses / Skill Gaps
        weaknesses = []
        missing_skills = []
        target_role_lower = target_role.lower()
        
        if "data" in target_role_lower or "ml" in target_role_lower or "ai" in target_role_lower:
            expected = ["Python", "PyTorch", "TensorFlow", "Docker", "MLOps", "SQL", "LangChain"]
        elif "java" in target_role_lower:
            expected = ["Java", "Spring Boot", "Microservices", "Docker", "Kafka", "MySQL"]
        elif "devops" in target_role_lower or "cloud" in target_role_lower:
            expected = ["AWS", "Docker", "Kubernetes", "Terraform", "CI/CD", "Linux"]
        elif "security" in target_role_lower:
            expected = ["Cyber Security", "SIEM", "Penetration Testing", "Wireshark", "Firewall"]
        else:
            expected = ["Python", "JavaScript", "Docker", "PostgreSQL", "REST API", "Git"]

        for exp_skill in expected:
            if exp_skill.lower() not in skills_set:
                missing_skills.append(exp_skill)

        if missing_skills:
            weaknesses.append(f"Key skill gaps detected for {target_role}: {', '.join(missing_skills[:3])}.")
        if experience_years < 2.0:
            weaknesses.append("Early career profile; would benefit from open-source contributions and production system designs.")
        if not weaknesses:
            weaknesses.append("Could benefit from acquiring advanced certifications or publishing technical case studies.")

        # Suitable Job Roles
        suitable_roles = [target_role]
        if any(k in skills_set for k in ["python", "machine learning", "scikit-learn"]):
            suitable_roles.extend(["Data Scientist", "ML Engineer", "AI Specialist"])
        elif any(k in skills_set for k in ["java", "spring boot"]):
            suitable_roles.extend(["Java Backend Developer", "Enterprise Software Engineer", "Microservices Architect"])
        elif any(k in skills_set for k in ["docker", "kubernetes", "aws"]):
            suitable_roles.extend(["DevOps Engineer", "Cloud Infrastructure Architect", "Site Reliability Engineer"])
        elif any(k in skills_set for k in ["react", "javascript", "html"]):
            suitable_roles.extend(["Full Stack Developer", "Frontend Engineer", "UI/UX Developer"])
        else:
            suitable_roles.extend(["Software Engineer", "Technical Consultant", "Systems Analyst"])

        suitable_roles = list(dict.fromkeys(suitable_roles))[:4]

        # Career Suggestions
        career_suggestions = [
            f"Gain practical hands-on experience in missing tools: {', '.join(missing_skills[:2]) if missing_skills else 'Advanced Cloud Patterns'}.",
            "Build and publish end-to-end portfolio projects with public GitHub repositories and live demo deployments.",
            "Prepare for technical system design interviews focusing on scalability, caching, and database indexing."
        ]

        summary = (
            f"{candidate_name} presents a promising candidate profile tailored for {target_role} "
            f"with {experience_years:.1f} years of demonstrated experience and core competency in {', '.join(skills[:4])}. "
            f"Candidate is well-positioned for intermediate technical roles with continuous upskilling in {missing_skills[0] if missing_skills else 'architecture'}."
        )

        return {
            "strengths": strengths,
            "weaknesses": weaknesses,
            "missing_skills": missing_skills[:5],
            "suitable_roles": suitable_roles,
            "career_suggestions": career_suggestions,
            "executive_summary": summary
        }

    def _offline_interview_questions(self, skills: List[str], target_role: str, num_questions: int) -> List[Dict[str, str]]:
        """Offline high-quality question selector based on extracted candidate skills."""
        questions = []
        skills_lower = [s.lower() for s in skills]

        # Scan question bank for matched candidate skills
        for skill_key, q_list in INTERVIEW_QUESTION_BANK.items():
            if any(skill_key in s for s in skills_lower) or skill_key in target_role.lower():
                for q in q_list:
                    questions.append({
                        "skill": skill_key.title(),
                        "question": q,
                        "difficulty": "Mid-to-Senior",
                        "sample_answer_hint": f"Evaluate depth of knowledge in {skill_key.title()} architectural fundamentals, edge cases, and best practices."
                    })

        # Add general engineering questions if not enough
        if len(questions) < num_questions:
            general_qs = [
                {"skill": "System Design", "question": "How would you design a scalable rate limiter for an API with high throughput?", "difficulty": "Mid", "sample_answer_hint": "Token Bucket or Leaky Bucket algorithm, Redis storage."},
                {"skill": "Data Structures", "question": "Explain when you would choose an LRU cache vs an LFU cache, and how to implement LRU in O(1).", "difficulty": "Mid", "sample_answer_hint": "Doubly linked list + Hash Map."},
                {"skill": "Architecture", "question": "What are the trade-offs between monolithic and microservices architecture?", "difficulty": "Mid", "sample_answer_hint": "Deployment independence, network latency, distributed transactions."},
                {"skill": "Testing", "question": "How do you structure unit tests, integration tests, and mock external API dependencies?", "difficulty": "Junior", "sample_answer_hint": "Test pyramid, mocking frameworks, deterministic test cases."}
            ]
            questions.extend(general_qs)

        # Slice to requested number
        return questions[:num_questions]

    def _extract_json_or_parse(self, text: str) -> Optional[Dict[str, Any]]:
        """Attempts to extract JSON block from LLM output."""
        try:
            clean = re.sub(r'```json\s*|\s*```', '', text).strip()
            # Find first { and last }
            start = clean.find('{')
            end = clean.rfind('}')
            if start != -1 and end != -1:
                json_str = clean[start:end+1]
                return json.loads(json_str)
        except Exception:
            pass
        return None
