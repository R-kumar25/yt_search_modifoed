# streamlit_app.py
import re, unicodedata, json, io
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any

import numpy as np
import pandas as pd
from urllib.parse import urlsplit, parse_qs, urlunsplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud
import plotly.express as px
import streamlit as st
from openai import OpenAI

# Initialize OpenAI client
from openai import OpenAI

client = OpenAI(api_key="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")


# ---------------- CONFIG ----------------
TOP_K_TERMS = 10
SCORE_THRESHOLD = 0.0

# -------------- Helpers -----------------
def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    allowed_punct = set("?.!,':;/\"-_()")
    cleaned = "".join(ch if (ch == "?" or ch.isalnum() or ch.isspace() or ch in allowed_punct) and ch.isprintable()
                      else " " for ch in text)
    return re.sub(r"\s+", " ", cleaned).strip()

def split_yt_url(u: str):
    parts = urlsplit(u)
    qs = parse_qs(parts.query)
    vid = qs.get("v", [None])[0]
    lc  = qs.get("lc", [None])[0]
    base_query = f"v={vid}" if vid else ""
    base_url = urlunsplit((parts.scheme, parts.netloc, parts.path, base_query, ""))
    return pd.Series([base_url, vid, lc])

@dataclass
class CommentSearchSpec:
    name: str
    natural_question: str
    must_include: List[str] = field(default_factory=list)
    should_include: List[str] = field(default_factory=list)
    must_exclude: List[str] = field(default_factory=list)
    regex_filters: List[str] = field(default_factory=list)
    score_weights: Dict[str, float] = field(default_factory=lambda: {
        "tfidf": 0.6, "regex": 0.2, "question_mark": 0.1, "length": 0.1
    })
    def to_dict(self) -> Dict[str, Any]: return asdict(self)

def get_static_specs():
    return [
        CommentSearchSpec(
            "universally_positive_feedback",
            "Find comments that express clear positive feedback or testimonials.",
            should_include=["love","amazing","awesome","great","thank you","helped","best","fantastic","appreciate"]
        ),
        CommentSearchSpec(
            "constructive_criticism",
            "Find polite/constructive criticism or suggestions for improvement.",
            should_include=["could be better","suggest","improve","wish","not sure","maybe add","would like"]
        )
    ]

BUG_WORDS = ["bug","error","issue","problem","crash","doesn't work","cant","can't","broken"]
REQUEST_WORDS = ["feature","add","please include","could you","can you","support","improve","wish"]
PRAISE_WORDS = ["love","great","awesome","thanks","thank you","amazing","helpful","best"]
QUESTION_HINT = ["how","what","why","where","when","can","could","does","is"]

def top_terms_tfidf(texts: pd.Series, top_k=10):
    if texts.empty: return []
    vec = TfidfVectorizer(stop_words="english", min_df=2)
    X = vec.fit_transform(texts)
    sums = X.sum(axis=0).A1
    terms = vec.get_feature_names_out()
    return [terms[i] for i in sums.argsort()[::-1][:top_k]]

def build_dynamic_specs_for_video(video_url: str, df: pd.DataFrame):
    comments = df[(df.post_type=="comment") & (df.video_url==video_url)]["content_clean"]
    vt = top_terms_tfidf(comments, TOP_K_TERMS)
    return [
        CommentSearchSpec("bugs_issues",
                          "Which comments report bugs, errors, or things not working?",
                          should_include=list(set(BUG_WORDS+vt))),
        CommentSearchSpec("feature_requests",
                          "Which comments ask for new features or improvements?",
                          should_include=list(set(REQUEST_WORDS+vt))),
        CommentSearchSpec("praise_appreciation",
                          "Which comments express praise or appreciation?",
                          should_include=list(set(PRAISE_WORDS+vt))),
        CommentSearchSpec("viewer_questions",
                          "Which comments are direct questions from viewers?",
                          should_include=list(set(QUESTION_HINT+vt)),
                          regex_filters=[r"\?"])
    ]

def llm_suggest_terms(sample_texts: List[str], max_terms: int = 10) -> List[str]:
    prompt = (
        f"Suggest up to {max_terms} single-word or short-phrase keywords that best capture topics in these user comments:\n\n"
        + "\n".join(sample_texts)
    )
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    content = response.choices[0].message.content.strip()
    terms = content.split(",")
    return [t.strip() for t in terms if t.strip()][:max_terms]

def llm_classify_comment(text: str, labels: List[str]) -> str:
    prompt = (
        f"Classify the following comment into one of: {labels}\n\nComment:\n{text}"
    )
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0
    )
    return response.choices[0].message.content.strip()

def llm_summarize_video(analytics: dict) -> str:
    prompt = (
        "Here are some analytics for a YouTube video:\n"
        f"- Sentiment (0-1): {analytics['sentiment_0_1']}\n"
        f"- Top topics: {', '.join(analytics['top_topics'])}\n"
        f"- Popular questions: {json.dumps(analytics['top_questions'], indent=2)}\n\n"
        "Write a concise 2-sentence summary of viewer feedback."
    )
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    return response.choices[0].message.content.strip()
