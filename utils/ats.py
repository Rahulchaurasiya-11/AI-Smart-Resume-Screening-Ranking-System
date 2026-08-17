"""
ATS (Applicant Tracking System) Scoring Engine.
Calculates overall ATS score (0-100) based on skills, education, experience, projects, certifications, and formatting.
Provides actionable suggestions for resume optimization.
"""

import re
from typing import Dict, List, Any


def calculate_ats_score(parsed_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calculates detailed ATS score (0-100) and section-wise breakdown.
    
    Weights:
    - Skills (35%)
    - Work Experience (25%)
    - Education (15%)
    - Projects (15%)
    - Contact & Certifications (10%)
    """
    raw_text = parsed_data.get("raw_text", "")
    skills = parsed_data.get("skills", [])
    education = parsed_data.get("education", [])
    experience = parsed_data.get("experience", [])
    exp_years = float(parsed_data.get("experience_years", 0.0))
    projects = parsed_data.get("projects", [])
    certifications = parsed_data.get("certifications", [])
    email = parsed_data.get("email", "")
    phone = parsed_data.get("phone", "")

    suggestions = []
    
    # 1. Skills Scoring (Max 35 points)
    skills_score = 0.0
    num_skills = len(skills)
    if num_skills >= 10:
        skills_score = 35.0
    elif num_skills >= 7:
        skills_score = 28.0
    elif num_skills >= 4:
        skills_score = 20.0
    elif num_skills >= 1:
        skills_score = 12.0
    else:
        skills_score = 0.0
        suggestions.append("⚠️ Add a dedicated 'Skills' section with key technical tools, frameworks, and programming languages.")

    if 0 < num_skills < 6:
        suggestions.append("💡 Expand your technical skills list to include at least 8-10 relevant technologies.")

    # 2. Experience Scoring (Max 25 points)
    exp_score = 0.0
    has_exp_section = len(experience) > 0 or re.search(r'\b(experience|employment|work history)\b', raw_text, re.IGNORECASE)
    
    if has_exp_section:
        exp_score += 10.0
    else:
        suggestions.append("⚠️ Include a clear 'Work Experience' or 'Employment History' section with role titles and dates.")

    if exp_years >= 3.0:
        exp_score += 10.0
    elif exp_years >= 1.0:
        exp_score += 7.0
    elif exp_years > 0:
        exp_score += 4.0

    # Check for quantifiable achievements (numbers, percentages, metrics)
    quantifiable_matches = re.findall(r'\b(?:\d+%\s*|\$\d+|\d+\+?\s*(?:users|clients|teams|projects|ms|latency))\b', raw_text, re.IGNORECASE)
    if len(quantifiable_matches) >= 2:
        exp_score += 5.0
    else:
        exp_score += 2.0
        suggestions.append("💡 Use quantifiable impact metrics in work experience (e.g., 'boosted performance by 30%', 'managed 5+ microservices').")

    exp_score = min(exp_score, 25.0)

    # 3. Education Scoring (Max 15 points)
    edu_score = 0.0
    if len(education) >= 1:
        edu_score = 15.0
    elif re.search(r'\b(bachelor|master|b\.?tech|m\.?tech|bca|mca|degree|university|college)\b', raw_text, re.IGNORECASE):
        edu_score = 10.0
    else:
        edu_score = 0.0
        suggestions.append("⚠️ Clearly mention your Education background, degree name, and institution.")

    # 4. Projects Scoring (Max 15 points)
    proj_score = 0.0
    if len(projects) >= 2:
        proj_score = 15.0
    elif len(projects) == 1 or re.search(r'\b(project|projects|github\.com)\b', raw_text, re.IGNORECASE):
        proj_score = 10.0
    else:
        proj_score = 3.0
        suggestions.append("💡 Add a 'Key Projects' section detailing real-world problems solved and technologies used.")

    # 5. Contact & Certifications Scoring (Max 10 points)
    contact_score = 0.0
    if email:
        contact_score += 3.0
    else:
        suggestions.append("⚠️ Include a valid email address at the top of your resume.")
        
    if phone:
        contact_score += 3.0
    else:
        suggestions.append("⚠️ Include a contact phone number.")

    if len(certifications) >= 1 or re.search(r'\b(certified|certification|aws certified|scrum|coursera)\b', raw_text, re.IGNORECASE):
        contact_score += 4.0
    else:
        contact_score += 1.0
        suggestions.append("💡 Include recognized industry certifications to demonstrate continuous professional development.")

    contact_score = min(contact_score, 10.0)

    # Calculate Total ATS Score
    total_ats_score = round(skills_score + exp_score + edu_score + proj_score + contact_score, 1)
    total_ats_score = max(0.0, min(100.0, total_ats_score))

    # Overall feedback category
    if total_ats_score >= 80:
        grade = "Excellent (ATS Ready)"
        summary_feedback = "Your resume exhibits strong structure, comprehensive technical keywords, and clear section demarcation for ATS scanners."
    elif total_ats_score >= 60:
        grade = "Good (Minor Optimization Needed)"
        summary_feedback = "Your resume has a solid foundation but could benefit from targeted improvements in keyword density and quantifiable achievements."
    else:
        grade = "Needs Improvement"
        summary_feedback = "Your resume is missing key ATS formatting elements or technical depth. Follow the recommendations below to improve ATS parsing."

    return {
        "ats_score": total_ats_score,
        "grade": grade,
        "summary_feedback": summary_feedback,
        "breakdown": {
            "skills": {"score": skills_score, "max": 35.0},
            "experience": {"score": exp_score, "max": 25.0},
            "education": {"score": edu_score, "max": 15.0},
            "projects": {"score": proj_score, "max": 15.0},
            "contact_and_certs": {"score": contact_score, "max": 10.0}
        },
        "suggestions": suggestions
    }
