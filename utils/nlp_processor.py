"""
NLP Processing Engine for Resume Screening System.
Includes text cleaning, tokenization, stopword removal, lemmatization, and TF-IDF feature extraction.
"""

import re
import string
from typing import List, Tuple, Union
# Built-in fast stop words (preserves important tech terms like 'c', 'r', 'go', 'ai')
PROTECTED_TECH_TERMS = {'c', 'r', 'go', 'ai', 'ml', 'db', 'ui', 'ux', 'ci', 'cd', 'qa', 'js', 'ts', 'os'}
STANDARD_STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've",
    'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's",
    'the', 'a', 'an', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of',
    'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during',
    'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off',
    'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where',
    'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some',
    'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't',
    'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now', 'd', 'll', 'm', 'o',
    're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't",
    'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn',
    "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan',
    "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't",
    'wouldn', "wouldn't", 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have',
    'has', 'had', 'having', 'do', 'does', 'did', 'doing'
} - PROTECTED_TECH_TERMS

try:
    from nltk.corpus import stopwords
    NLTK_STOPWORDS = set(stopwords.words('english')) - PROTECTED_TECH_TERMS
except Exception:
    NLTK_STOPWORDS = STANDARD_STOPWORDS

try:
    from nltk.stem import WordNetLemmatizer
    lemmatizer = WordNetLemmatizer()
except Exception:
    lemmatizer = None


def clean_text_for_nlp(text: str) -> str:
    """
    Cleans raw text by:
    - Removing URLs, emails, special symbols
    - Normalizing whitespace
    - Lowercasing
    - Retaining technical keywords (like C++, C#, .NET, Node.js)
    """
    if not text or not isinstance(text, str):
        return ""
    
    # Standardize specific symbols before stripping
    text = re.sub(r'c\+\+', 'cpp_lang', text, flags=re.IGNORECASE)
    text = re.sub(r'c#', 'csharp_lang', text, flags=re.IGNORECASE)
    text = re.sub(r'\.net', 'dotnet_framework', text, flags=re.IGNORECASE)
    text = re.sub(r'node\.js', 'nodejs', text, flags=re.IGNORECASE)
    text = re.sub(r'vue\.js', 'vuejs', text, flags=re.IGNORECASE)
    text = re.sub(r'react\.js', 'reactjs', text, flags=re.IGNORECASE)
    
    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    # Remove email addresses
    text = re.sub(r'\S+@\S+', ' ', text)
    # Remove bullet points and special unicode chars
    text = re.sub(r'[^\w\s]', ' ', text)
    # Remove extra numbers standalone
    text = re.sub(r'\s+', ' ', text)
    
    # Lowercase
    text = text.lower().strip()
    
    # Restore specialized identifiers
    text = re.sub(r'cpp_lang', 'c++', text)
    text = re.sub(r'csharp_lang', 'c#', text)
    text = re.sub(r'dotnet_framework', '.net', text)
    
    return text


def tokenize_text(text: str) -> List[str]:
    """
    Tokenizes text into a list of word tokens.
    Handles technical tokens (like c++, c#, .net) and normal words.
    """
    if not text:
        return []
    # Match words including symbols like +, #, . for tech keywords
    tokens = re.findall(r'[a-zA-Z0-9+#.-]+', text)
    return [t.strip('.-') for t in tokens if len(t.strip('.-')) > 0]


def remove_stopwords(tokens: List[str]) -> List[str]:
    """Removes stopwords from a token list while preserving tech terms."""
    return [t for t in tokens if (t.lower() not in NLTK_STOPWORDS and len(t) > 1) or t.lower() in PROTECTED_TECH_TERMS]


def lemmatize_tokens(tokens: List[str]) -> List[str]:
    """
    Lemmatizes tokens to root form (e.g. developed -> develop, models -> model).
    """
    if not tokens:
        return []
    
    lemmatized = []
    for token in tokens:
        t_low = token.lower()
        if t_low in PROTECTED_TECH_TERMS or len(t_low) <= 3:
            lemmatized.append(t_low)
            continue
            
        lemma = t_low
        if lemmatizer:
            try:
                root_v = lemmatizer.lemmatize(t_low, pos='v')
                root = lemmatizer.lemmatize(root_v, pos='n')
                lemma = root
            except Exception:
                pass
                
        # Suffix root normalization for tech and modern words
        if lemma == t_low:
            if t_low.endswith('ing') and len(t_low) > 5:
                lemma = t_low[:-3]
            elif t_low.endswith('ed') and len(t_low) > 4:
                lemma = t_low[:-2]
            elif t_low.endswith('ies') and len(t_low) > 4:
                lemma = t_low[:-3] + 'y'
            elif t_low.endswith('es') and len(t_low) > 4:
                lemma = t_low[:-1] if t_low.endswith(('ces', 'ses', 'zes', 'ges')) else t_low[:-2]
            elif t_low.endswith('s') and not t_low.endswith('ss') and len(t_low) > 3:
                lemma = t_low[:-1]
                
        lemmatized.append(lemma)
            
    return lemmatized


def preprocess_pipeline(text: str) -> Tuple[str, List[str]]:
    """
    Full End-to-End NLP Pipeline:
    Text -> Clean -> Tokenize -> Remove Stopwords -> Lemmatize
    Returns:
        (processed_clean_string, token_list)
    """
    cleaned = clean_text_for_nlp(text)
    tokens = tokenize_text(cleaned)
    filtered = remove_stopwords(tokens)
    lemmas = lemmatize_tokens(filtered)
    processed_text = " ".join(lemmas)
    return processed_text, lemmas
