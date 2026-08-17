"""
Dataset Generator for Kaggle-style Resume Classification Dataset.
Generates comprehensive synthetic & template-based resumes across 12 tech and corporate categories.
"""

import os
import csv
import random

CATEGORIES = [
    "Data Scientist",
    "Machine Learning Engineer",
    "AI Engineer",
    "Java Developer",
    "Python Developer",
    "Web Developer",
    "Full Stack Developer",
    "DevOps Engineer",
    "Cyber Security Analyst",
    "Cloud Engineer",
    "HR",
    "Testing / QA"
]

SKILL_SETS = {
    "Data Scientist": [
        "Python, R, Pandas, NumPy, Scikit-Learn, Statsmodels, Matplotlib, Seaborn, SQL, Tableau, Power BI, Exploratory Data Analysis, Feature Engineering, Regression, Classification, Clustering, Time Series Analysis",
        "Data Science, Python, Machine Learning, Statistical Modeling, Predictive Analytics, Big Data, PySpark, Jupyter, SQL, Hypotheses Testing, Data Cleansing, Data Visualization, Excel, Business Intelligence",
        "Advanced Analytics, Python, NLP, Data Mining, Scikit-Learn, Pandas, PostgreSQL, Machine Learning, Deep Learning, Logistic Regression, Random Forest, Gradient Boosting, A/B Testing, Model Validation"
    ],
    "Machine Learning Engineer": [
        "Python, TensorFlow, Keras, PyTorch, Scikit-Learn, Scipy, OpenCV, CNN, RNN, LSTM, Hyperparameter Tuning, MLflow, Docker, FastAPI, Model Deployment, ONNX, Git",
        "Machine Learning, Deep Learning, Computer Vision, Object Detection, YOLO, TensorFlow, PyTorch, Feature Extraction, Scikit-Learn, CUDA, Linux, Flask, Docker, Kubernetes, Weights & Biases",
        "MLOps, Python, XGBoost, LightGBM, PyTorch, TensorFlow, Scikit-Learn, Model Monitoring, Data Pipelines, Airflow, Docker, AWS SageMaker, REST API, Git, CI/CD"
    ],
    "AI Engineer": [
        "Generative AI, LLMs, LangChain, LlamaIndex, OpenAI API, HuggingFace Transformers, PyTorch, FAISS, Vector Databases, RAG, Prompt Engineering, Python, Fine-tuning, Vector Search",
        "Artificial Intelligence, Python, PyTorch, Deep Learning, NLP, BERT, GPT, Tokenization, Embeddings, Semantic Search, FAISS, Pinecone, FastAPI, Docker, Ollama, LangChain",
        "GenAI, Python, Large Language Models, Multi-Agent Systems, LangChain, Streamlit, Vector Embeddings, HuggingFace, PyTorch, TensorFlow, Model Quantization, Cloud Deployment"
    ],
    "Java Developer": [
        "Java, Core Java, J2EE, Spring Boot, Spring MVC, Spring Data JPA, Hibernate, Microservices, RESTful Web Services, MySQL, PostgreSQL, Maven, Gradle, JUnit, Mockito, Git, Docker",
        "Java 17, Spring Cloud, Apache Kafka, Redis, Hibernate, REST APIs, JSON, SQL, Oracle DB, Design Patterns, Multithreading, CI/CD Jenkins, Agile Scrum, Microservices Architecture",
        "Full Life Cycle Java Development, Spring Boot, Microservices, MongoDB, MySQL, RabbitMQ, OpenAPI Swagger, JUnit, Maven, Linux, AWS, Docker, Kubernetes, Git"
    ],
    "Python Developer": [
        "Python, Django, FastAPI, Flask, REST API, PostgreSQL, SQLite, SQLAlchemy, Redis, Celery, RabbitMQ, Docker, Pytest, Git, Linux, Web Scraping, BeautifulSoup, Pandas",
        "Backend Python Development, AsyncIO, FastAPI, Django REST Framework, MySQL, MongoDB, Docker, Git, Unit Testing, Microservices, AWS EC2, S3, Nginx, Gunicorn",
        "Python, Object Oriented Programming, Flask, SQLAlchemy, Celery, Redis, RESTful APIs, Swagger, Docker, Pytest, PostgreSQL, Kafka, Linux, Scripting, CI/CD"
    ],
    "Web Developer": [
        "HTML5, CSS3, JavaScript, TypeScript, React, Next.js, Tailwind CSS, Bootstrap, Responsive Design, Redux, Webpack, REST APIs, JSON, UI/UX, Git, Figma to Code",
        "Frontend Web Development, Vue.js, Nuxt.js, JavaScript, ES6, HTML5, SASS, CSS Grid, Flexbox, Axios, Pinia, Single Page Applications, Web Performance Optimization, Git",
        "Web Developer, React, JavaScript, TypeScript, Tailwind CSS, HTML5, CSS3, Material-UI, State Management, Vite, RESTful API Integration, Jest, Responsive Web Design"
    ],
    "Full Stack Developer": [
        "Full Stack Development, React, Node.js, Express.js, TypeScript, MongoDB, PostgreSQL, REST APIs, GraphQL, Docker, Tailwind CSS, Redux, JWT Authentication, AWS, Git",
        "MERN Stack, React.js, Node.js, Express, MongoDB, JavaScript, HTML/CSS, Next.js, Redux Toolkit, Prisma, PostgreSQL, Docker, Jest, CI/CD, Agile Development",
        "Full Stack Engineer, Angular, TypeScript, Java Spring Boot, MySQL, REST API, HTML5, SCSS, Docker, Kubernetes, AWS, Git, Microservices, Webpack, Postman"
    ],
    "DevOps Engineer": [
        "DevOps, CI/CD, Jenkins, GitHub Actions, GitLab CI, Docker, Kubernetes, Helm, Terraform, Ansible, AWS, Linux, Bash Scripting, Prometheus, Grafana, Nginx, Infrastructure as Code",
        "Cloud Infrastructure, Terraform, AWS, Docker, Kubernetes (EKS), ArgoCD, Ansible, Python Scripting, Monitoring, ELK Stack, Linux Administration, Git, Security Compliance",
        "Site Reliability Engineering (SRE), DevOps, Kubernetes, Helm, Terraform, GCP, Docker, Jenkins, Shell Scripting, CI/CD Pipelines, Datadog, Prometheus, System Architecture"
    ],
    "Cyber Security Analyst": [
        "Cyber Security, Information Security, Network Security, SIEM, Splunk, Wireshark, Vulnerability Assessment, Penetration Testing, Nessus, Metasploit, Burp Suite, OWASP, Firewall, SOC, Incident Response",
        "Security Operations Center (SOC), Threat Intelligence, Malware Analysis, Firewall Configuration, Endpoint Security, Cryptography, Linux, ISO 27001, Ethical Hacking, Risk Assessment",
        "Cyber Security Engineer, Vulnerability Management, Kali Linux, Nmap, Wireshark, Penetration Testing, Cloud Security, AWS IAM, SIEM Log Analysis, Incident Remediation, Compliance"
    ],
    "Cloud Engineer": [
        "AWS Certified Solutions Architect, Amazon Web Services, EC2, S3, RDS, Lambda, VPC, CloudFormation, IAM, Azure, GCP, Terraform, Docker, Cloud Security, Networking, Linux",
        "Cloud Architect, Microsoft Azure, Azure DevOps, ARM Templates, Virtual Networks, Blob Storage, Kubernetes (AKS), Terraform, Linux, PowerShell, Hybrid Cloud, Cost Optimization",
        "Google Cloud Platform (GCP), Compute Engine, Cloud Storage, BigQuery, GKE, Terraform, IAM, Cloud Monitoring, Cloud Functions, Python, Linux Administration, VPC Networking"
    ],
    "HR": [
        "Human Resources Management, Talent Acquisition, Technical Recruiting, Employee Relations, Onboarding, Performance Management, HRIS, Payroll, Screening Resumes, Compliance, HR Policies",
        "HR Generalist, Full-Cycle Recruitment, Candidate Sourcing, Interview Scheduling, LinkedIn Recruiter, Compensation & Benefits, Labor Laws, Employee Engagement, Retention Strategies",
        "Talent Acquisition Specialist, Tech Hiring, Sourcing Candidates, Offer Negotiation, Background Verification, Applicant Tracking Systems (ATS), Workday, BambooHR, Exit Interviews"
    ],
    "Testing / QA": [
        "Quality Assurance, QA Automation, Selenium WebDriver, Java, Python, PyTest, TestNG, JUnit, Postman, API Testing, Cucumber BDD, SQL, JIRA, Bug Tracking, Manual Testing, CI/CD",
        "Software Development Engineer in Test (SDET), Cypress, JavaScript, TypeScript, Playwright, Selenium, REST Assured, Performance Testing, JMeter, JIRA, Agile QA, Test Automation",
        "QA Engineer, Manual & Automated Testing, Smoke Testing, Regression Testing, Selenium with Java, Postman API Testing, Test Case Design, Defect Lifecycle, Git, Jenkins, TestRail"
    ]
}

COMPANIES = ["Tech Mahindra", "Infosys", "TCS", "Wipro", "Cognizant", "Accenture", "Amazon", "Microsoft", "Capgemini", "Oracle", "Cisco", "IBM", "Startup Inc", "CloudSolutions Ltd"]
COLLEGES = ["IIT Bombay", "NIT Trichy", "BITS Pilani", "Delhi Technological University", "Anna University", "VTU", "Pune University", "University of Texas", "University of California"]
DEGREES = ["B.Tech in Computer Science", "B.E. in Information Technology", "M.Tech in Artificial Intelligence", "BCA / MCA", "B.S. in Software Engineering", "Master of Science in Computer Science"]

def generate_resume_entry(category: str, index: int) -> dict:
    skills_text = random.choice(SKILL_SETS[category])
    company1 = random.choice(COMPANIES)
    company2 = random.choice(COMPANIES)
    college = random.choice(COLLEGES)
    degree = random.choice(DEGREES)
    exp_years = random.randint(2, 8)
    
    first_names = ["Rahul", "Amit", "Priya", "Sneha", "Vikram", "Ananya", "Rohan", "Neha", "Arjun", "Divya", "Suresh", "Pooja", "Alex", "David", "Sarah", "Michael", "Emily", "James"]
    last_names = ["Sharma", "Verma", "Patel", "Singh", "Kumar", "Iyer", "Nair", "Reddy", "Gupta", "Deshmukh", "Smith", "Johnson", "Williams", "Brown", "Miller", "Davis"]
    
    name = f"{random.choice(first_names)} {random.choice(last_names)}"
    email = f"{name.lower().replace(' ', '.')}{random.randint(10,999)}@gmail.com"
    phone = f"+91-{random.randint(7000000000, 9999999999)}"
    
    resume_text = f"""{name}
{email} | {phone} | linkedin.com/in/{name.lower().replace(' ', '')} | github.com/{name.lower().replace(' ', '')}

PROFESSIONAL SUMMARY
Highly dedicated and results-driven {category} with {exp_years}+ years of experience in designing, building, testing, and deploying robust applications and solutions. Proven track record of leveraging industry best practices, modern tools, and cross-functional team collaboration to deliver high-impact results.

CORE TECHNICAL SKILLS
{skills_text}

PROFESSIONAL WORK EXPERIENCE
Senior {category} | {company1} | 2021 - Present
- Designed, developed, and maintained core modules resulting in 35% efficiency enhancement.
- Collaborated with product managers, QA teams, and DevOps engineers to implement streamlined automated workflows.
- Led technical code reviews, architectural discussions, and mentored junior engineers.
- Utilized {skills_text.split(',')[0]} and {skills_text.split(',')[1]} to optimize system performance and reliability.

Associate {category} | {company2} | 2018 - 2021
- Actively contributed to end-to-end software development lifecycle using Agile/Scrum methodology.
- Implemented robust unit and integration testing strategies ensuring 95%+ code coverage.
- Resolved high-priority production defects and optimized database query execution times.

KEY PROJECTS
- Project Alpha: Built an enterprise-grade application incorporating {skills_text.split(',')[0]} and modern architectural patterns.
- Project Beta: Automated mission-critical processing pipelines, reducing latency by 40%.

EDUCATION
- {degree} - {college} (Graduated with Honors)

CERTIFICATIONS
- Certified Professional in {category}
- Advanced Technical Specialist Certification
"""
    return {
        "category": category,
        "resume_text": resume_text.strip()
    }

def build_dataset(output_path: str, samples_per_category: int = 25):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    rows = []
    
    for category in CATEGORIES:
        for i in range(samples_per_category):
            entry = generate_resume_entry(category, i)
            rows.append(entry)
            
    random.shuffle(rows)
    
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["category", "resume_text"])
        writer.writeheader()
        writer.writerows(rows)
        
    print(f"Generated {len(rows)} resume records across {len(CATEGORIES)} categories at {output_path}")

if __name__ == "__main__":
    out_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resumes.csv")
    build_dataset(out_csv, samples_per_category=30)
