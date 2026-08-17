"""
Resume Parsing Engine for AI Smart Resume Screening System.
Extracts raw text, candidate details, skills, education, experience, certifications, and projects from PDF and DOCX files.
"""

import io
import os
import re
from typing import Dict, List, Any, Optional

# Optional imports with safe fallbacks
try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    import PyPDF2
except ImportError:
    PyPDF2 = None

try:
    import docx
except ImportError:
    docx = None

try:
    import spacy
    try:
        nlp_spacy = spacy.load("en_core_web_sm")
    except Exception:
        nlp_spacy = None
except ImportError:
    nlp_spacy = None

# Curated, comprehensive skills taxonomies
SKILLS_TAXONOMY = {
    # Programming & Scripting
    "python", "java", "c++", "c#", "c", "r", "golang", "go", "rust", "scala", "kotlin", "swift",
    "javascript", "typescript", "php", "ruby", "perl", "bash", "shell", "powershell", "sql", "pl/sql",
    
    # AI / Machine Learning / Data Science
    "machine learning", "deep learning", "nlp", "natural language processing", "computer vision",
    "tensorflow", "keras", "pytorch", "scikit-learn", "sklearn", "pandas", "numpy", "scipy",
    "opencv", "huggingface", "transformers", "langchain", "faiss", "xgboost", "lightgbm",
    "llm", "large language models", "generative ai", "genai", "rag", "ollama", "bert", "gpt",
    "data science", "data analysis", "data visualization", "tableau", "power bi", "matplotlib", "seaborn",
    "spark", "apache spark", "pyspark", "hadoop", "kafka", "dbt", "airflow",
    
    # Web & Full Stack
    "html", "html5", "css", "css3", "sass", "bootstrap", "tailwind", "tailwindcss",
    "react", "react.js", "reactjs", "angular", "angularjs", "vue", "vue.js", "vuejs", "next.js", "nextjs",
    "node.js", "nodejs", "express", "express.js", "django", "flask", "fastapi", "spring", "spring boot",
    "asp.net", ".net", ".net core", "laravel", "graphql", "rest api", "soap", "json", "microservices",
    
    # Cloud & DevOps
    "aws", "amazon web services", "azure", "gcp", "google cloud", "docker", "kubernetes", "k8s",
    "terraform", "ansible", "jenkins", "gitlab ci", "github actions", "ci/cd", "helm", "prometheus",
    "grafana", "nginx", "apache", "linux", "ubuntu", "unix",
    
    # Databases & Storage
    "mysql", "postgresql", "postgres", "sqlite", "oracle", "mongodb", "redis", "cassandra",
    "dynamodb", "elasticsearch", "neo4j", "snowflake", "bigquery", "redshift",
    
    # Cyber Security & Networking
    "cyber security", "network security", "penetration testing", "ethical hacking", "siem",
    "wireshark", "metasploit", "burp suite", "firewall", "cryptography", "soc", "owasp", "incident response",
    
    # Testing & Tools
    "selenium", "junit", "pytest", "cypress", "postman", "jira", "git", "github", "bitbucket",
    "agile", "scrum", "kanban", "devops", "sdlc"
}

DEGREE_PATTERNS = [
    r"\b(b\.?tech|m\.?tech|b\.?e|m\.?e|b\.?sc|m\.?sc|bca|mca|bba|mba|ph\.?d|doctor of philosophy)\b",
    r"\b(bachelor|master|doctorate)\s+of\s+[a-zA-Z\s]+",
    r"\b(bachelor'?s|master'?s|associate'?s)\s+degree\b",
    r"\bhigh\s+school|secondary\s+school|diploma\b"
]


def extract_text_from_pdf(file_input: Any) -> str:
    """Extracts clean text from PDF file object or file path."""
    text = ""
    
    # Method 1: pdfplumber
    if pdfplumber:
        try:
            if isinstance(file_input, (str, os.PathLike)):
                with pdfplumber.open(file_input) as pdf:
                    text = "\n".join([page.extract_text() or "" for page in pdf.pages])
            else:
                with pdfplumber.open(io.BytesIO(file_input.getvalue() if hasattr(file_input, 'getvalue') else file_input.read())) as pdf:
                    text = "\n".join([page.extract_text() or "" for page in pdf.pages])
            if text.strip():
                return text
        except Exception:
            pass

    # Method 2: PyPDF2 fallback
    if PyPDF2:
        try:
            if isinstance(file_input, (str, os.PathLike)):
                with open(file_input, "rb") as f:
                    reader = PyPDF2.PdfReader(f)
                    text = "\n".join([page.extract_text() or "" for page in reader.pages])
            else:
                reader = PyPDF2.PdfReader(io.BytesIO(file_input.getvalue() if hasattr(file_input, 'getvalue') else file_input.read()))
                text = "\n".join([page.extract_text() or "" for page in reader.pages])
            if text.strip():
                return text
        except Exception:
            pass

    return text


def extract_text_from_docx(file_input: Any) -> str:
    """Extracts clean text from DOCX file object or file path."""
    if not docx:
        return ""
    try:
        if isinstance(file_input, (str, os.PathLike)):
            doc = docx.Document(file_input)
        else:
            doc = docx.Document(io.BytesIO(file_input.getvalue() if hasattr(file_input, 'getvalue') else file_input.read()))
        
        full_text = []
        for para in doc.paragraphs:
            if para.text:
                full_text.append(para.text)
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text:
                        full_text.append(cell.text)
        return "\n".join(full_text)
    except Exception:
        return ""


def extract_text(file_obj: Any, filename: str) -> str:
    """General dispatcher to extract text based on extension."""
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_obj)
    elif ext in [".docx", ".doc"]:
        return extract_text_from_docx(file_obj)
    elif ext == ".txt":
        if hasattr(file_obj, 'getvalue'):
            return file_obj.getvalue().decode('utf-8', errors='ignore')
        elif hasattr(file_obj, 'read'):
            return file_obj.read().decode('utf-8', errors='ignore')
    return ""


def extract_email(text: str) -> str:
    """Extracts email address using regex."""
    pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
    matches = re.findall(pattern, text)
    if matches:
        # Filter out obvious false positives like '.png@' or '.jpg@'
        for m in matches:
            if not m.endswith(('.png', '.jpg', '.jpeg', '.gif')):
                return m.strip()
    return ""


def extract_phone(text: str) -> str:
    """Extracts phone number supporting international and Indian formats."""
    # Pattern matches: +91-9876543210, +1 (123) 456-7890, 9876543210, (123) 456-7890, etc.
    patterns = [
        r'(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}',
        r'\+?\d{1,3}[-.\s]?\d{10}',
        r'\b\d{10}\b'
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text)
        for m in matches:
            cleaned_digits = re.sub(r'\D', '', m)
            if 10 <= len(cleaned_digits) <= 13:
                return m.strip()
    return ""


def extract_name(text: str) -> str:
    """
    Extracts candidate name using spaCy NER or heuristic regex from the top of the resume.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "Candidate"

    # Strategy 1: spaCy NER on top 5 lines
    if nlp_spacy:
        top_chunk = " \n ".join(lines[:6])
        doc = nlp_spacy(top_chunk)
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                name = ent.text.strip()
                # Exclude if contains noise words
                if not re.search(r'\b(resume|cv|curriculum|vitae|page|profile|email|phone|skills)\b', name, re.IGNORECASE):
                    if 2 <= len(name.split()) <= 4:
                        return name.title()

    # Strategy 2: Heuristic inspection of the first 3 lines
    for line in lines[:4]:
        # Filter out email, phone, links, labels
        if "@" in line or "http" in line or "www" in line or re.search(r'\d{5,}', line):
            continue
        clean_line = re.sub(r'[^a-zA-Z\s]', '', line).strip()
        words = clean_line.split()
        if 2 <= len(words) <= 4:
            # Check against resume header noise words
            bad_words = {'resume', 'curriculum', 'vitae', 'biodata', 'profile', 'summary', 'contact', 'developer', 'engineer'}
            if not any(w.lower() in bad_words for w in words):
                return clean_line.title()

    return "Candidate"


def extract_skills(text: str) -> List[str]:
    """
    Extracts technical and soft skills by matching against SKILLS_TAXONOMY.
    Uses whole-word and multi-word phrase matching.
    """
    found_skills = set()
    text_lower = f" {text.lower()} "
    
    # Normalize some common punctuation for matching
    normalized = re.sub(r'[\/\\,\(\)]', ' ', text_lower)
    
    # Sort skills by length descending to match multi-word phrases first (e.g. "machine learning")
    sorted_skills = sorted(list(SKILLS_TAXONOMY), key=lambda x: len(x), reverse=True)
    
    for skill in sorted_skills:
        # Match as whole token / bounded phrase
        escaped_skill = re.escape(skill)
        # Handle special characters like c++, c#, .net
        if skill in ["c++", "c#", ".net"]:
            pattern = rf'(?:^|[\s,;/]){escaped_skill}(?:$|[\s,;/])'
        else:
            pattern = rf'\b{escaped_skill}\b'
        
        if re.search(pattern, normalized):
            # Canonical display format
            display_name = skill.title()
            if skill.lower() in ["sql", "html", "css", "aws", "gcp", "nlp", "llm", "ci/cd", "qa", "ui", "ux", "rest api", "json"]:
                display_name = skill.upper()
            elif skill.lower() in ["c++", "c#", ".net", "react.js", "node.js", "vue.js", "next.js", "express.js"]:
                display_name = skill
            elif skill.lower() == "fastapi":
                display_name = "FastAPI"
            elif skill.lower() == "mongodb":
                display_name = "MongoDB"
            elif skill.lower() == "postgresql":
                display_name = "PostgreSQL"
            elif skill.lower() == "scikit-learn":
                display_name = "Scikit-Learn"
            elif skill.lower() == "tensorflow":
                display_name = "TensorFlow"
            elif skill.lower() == "pytorch":
                display_name = "PyTorch"
            elif skill.lower() == "docker":
                display_name = "Docker"
            elif skill.lower() == "kubernetes":
                display_name = "Kubernetes"
            
            found_skills.add(display_name)

    return sorted(list(found_skills))


def extract_education(text: str) -> List[str]:
    """Extracts degree and education mentions."""
    found_degrees = []
    lines = text.splitlines()
    for line in lines:
        for pattern in DEGREE_PATTERNS:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                clean_entry = line.strip()
                if len(clean_entry) < 120 and clean_entry not in found_degrees:
                    found_degrees.append(clean_entry)
                break
    
    if not found_degrees:
        # Check overall text
        for pattern in DEGREE_PATTERNS:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for m in matches:
                span_text = m.group(0).strip()
                if span_text not in found_degrees:
                    found_degrees.append(span_text.title())
    
    return found_degrees[:5]


def extract_experience_years(text: str) -> float:
    """
    Estimates total years of experience from text patterns:
    E.g. '5+ years of experience', '3 years working with Python',
    or calculates from year date ranges (e.g. 2019 - 2023).
    """
    # Pattern 1: Direct statement 'X+ years'
    exp_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:\+)?\s*(?:years?|yrs?)\b(?:\s+of\s+experience)?', text, re.IGNORECASE)
    years = []
    for m in exp_matches:
        try:
            val = float(m)
            if 0 < val < 40:
                years.append(val)
        except Exception:
            pass

    if years:
        return max(years)

    # Pattern 2: Year ranges (e.g. 2018 - 2023, 2021 - Present)
    year_ranges = re.findall(r'\b(20\d{2}|19\d{2})\s*(?:-|–|to)\s*(20\d{2}|present|current)\b', text, re.IGNORECASE)
    total_range_years = 0.0
    for start, end in year_ranges:
        try:
            start_yr = int(start)
            end_yr = 2026 if end.lower() in ['present', 'current'] else int(end)
            if end_yr >= start_yr:
                diff = end_yr - start_yr
                total_range_years += max(diff, 1.0)
        except Exception:
            pass

    if total_range_years > 0:
        return min(total_range_years, 30.0)

    return 0.0


def extract_sections(text: str) -> Dict[str, List[str]]:
    """Segments resume into Projects, Certifications, and Experience blocks."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    
    sections = {
        "projects": [],
        "certifications": [],
        "experience": []
    }
    
    current_sec = None
    
    for line in lines:
        lower_line = line.lower()
        if re.search(r'^(?:key\s+)?projects?\b', lower_line):
            current_sec = "projects"
            continue
        elif re.search(r'^(?:certifications?|licenses?|courses?)\b', lower_line):
            current_sec = "certifications"
            continue
        elif re.search(r'^(?:work\s+experience|professional\s+experience|employment|experience)\b', lower_line):
            current_sec = "experience"
            continue
        elif re.search(r'^(?:education|skills|summary|objective|hobbies|languages)\b', lower_line):
            current_sec = None
            continue
            
        if current_sec and len(line) > 5:
            sections[current_sec].append(line)
            
    return {
        "projects": sections["projects"][:10],
        "certifications": sections["certifications"][:8],
        "experience": sections["experience"][:15]
    }


def parse_resume(file_obj: Any, filename: str) -> Dict[str, Any]:
    """
    High-level parser interface:
    Extracts text, parses entities, contacts, skills, education, experience, certifications, and projects.
    """
    raw_text = extract_text(file_obj, filename)
    if not raw_text:
        return {
            "filename": filename,
            "candidate_name": "Unknown Candidate",
            "email": "",
            "phone": "",
            "skills": [],
            "education": [],
            "experience": [],
            "experience_years": 0.0,
            "certifications": [],
            "projects": [],
            "raw_text": ""
        }

    email = extract_email(raw_text)
    phone = extract_phone(raw_text)
    name = extract_name(raw_text)
    skills = extract_skills(raw_text)
    education = extract_education(raw_text)
    exp_years = extract_experience_years(raw_text)
    sections = extract_sections(raw_text)

    return {
        "filename": filename,
        "candidate_name": name,
        "email": email,
        "phone": phone,
        "skills": skills,
        "education": education,
        "experience": sections.get("experience", []),
        "experience_years": exp_years,
        "certifications": sections.get("certifications", []),
        "projects": sections.get("projects", []),
        "raw_text": raw_text
    }
