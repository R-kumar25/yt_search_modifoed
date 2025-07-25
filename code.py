# ================== YouTube Feedback Pipeline with OpenAI LLM ==================
# Installs: pandas, numpy, scikit-learn, vaderSentiment, openai
#%pip install pandas scikit-learn numpy vaderSentiment
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import os
import re, unicodedata, json
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any

import numpy as np
import pandas as pd
from urllib.parse import urlsplit, parse_qs, urlunsplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import openai

# ---------------------- CONFIG ----------------------
openai.api_key = os.getenv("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")  # ensure this is set in your environment
CSV_PATH = "/Users/rkumar/Documents/Coding_Files/prog_chall/youtube_dataset.csv"
TOP_K_TERMS = 10
SCORE_THRESHOLD = 0.0  # >0 keeps only positive scores

# ---------------------- CLEANING ----------------------
def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    allowed_punct = set("?.!,':;/\"-_()")
    cleaned_chars = []
    for ch in text:
        if ch == '?' or ch.isalnum() or ch.isspace() or ch in allowed_punct:
            if ch.isprintable():
                cleaned_chars.append(ch)
        else:
            cleaned_chars.append(' ')
    cleaned = ''.join(cleaned_chars)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned

# ---------------------- URL SPLIT ----------------------
def split_yt_url(u: str):
    parts = urlsplit(u)
    qs = parse_qs(parts.query)
    vid = qs.get("v", [None])[0]
    lc  = qs.get("lc", [None])[0]
    base_query = f"v={vid}" if vid else ""
    base_url = urlunsplit((parts.scheme, parts.netloc, parts.path, base_query, ""))
    return pd.Series([base_url, vid, lc])

# ---------------------- SPEC FORMAT ----------------------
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
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

# ---------------------- STATIC SPECS ----------------------
def get_static_specs() -> List[CommentSearchSpec]:
    return [
        CommentSearchSpec(
            name="universally_positive_feedback",
            natural_question="Find comments that express clear positive feedback or testimonials.",
            should_include=["love","amazing","awesome","great","thank you","helped","best","fantastic","appreciate"]
        ),
        CommentSearchSpec(
            name="constructive_criticism",
            natural_question="Find polite/constructive criticism or suggestions for improvement.",
            should_include=["could be better","suggest","improve","wish","not sure","maybe add","would like"]
        )
    ]

# ---------------------- OPENAI HELPER FUNCTIONS ----------------------
'''def llm_suggest_terms(sample_texts: List[str], max_terms: int = 10) -> List[str]:
    prompt = (
      f"Suggest up to {max_terms} single-word or short-phrase keywords that best capture topics in these user comments:\n\n"
      + "\n".join(sample_texts)
    )
    resp = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[{"role":"user", "content": prompt}],
        temperature=0.2
    )
    terms = resp.choices[0].message.content.strip().split(",")
    return [t.strip() for t in terms if t.strip()][:max_terms]

def llm_classify_comment(text: str, labels: List[str]) -> str:
    prompt = (
      f"Classify the following comment into one of: {labels}\n\nComment:\n{text}"
    )
    resp = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content":prompt}],
        temperature=0.0
    )
    return resp.choices[0].message.content.strip()

def llm_summarize_video(analytics: dict) -> str:
    prompt = (
      "Here are some analytics for a YouTube video:\n"
      f"- Sentiment (0-1): {analytics['sentiment_0_1']}\n"
      f"- Top topics: {', '.join(analytics['top_topics'])}\n"
      f"- Popular questions: {json.dumps(analytics['top_questions'], indent=2)}\n\n"
      "Write a concise 2-sentence summary of viewer feedback."
    )
    resp = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content":prompt}],
        temperature=0.3
    )
    return resp.choices[0].message.content.strip()
'''

from openai import OpenAI
from typing import List
import json

# Initialize OpenAI client (uses OPENAI_API_KEY from environment)
# Initialize OpenAI client
from openai import OpenAI

client = OpenAI(api_key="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")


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

# ---------------------- DYNAMIC SPEC BUILDER ----------------------
BUG_WORDS     = ["bug","error","issue","problem","crash","doesn't work","cant","can't","broken"]
REQUEST_WORDS = ["feature","add","please include","could you","can you","support","improve","wish"]
PRAISE_WORDS  = ["love","great","awesome","thanks","thank you","amazing","helpful","best"]
QUESTION_HINT = ["how","what","why","where","when","can","could","does","is"]

def top_terms_tfidf(texts: pd.Series, top_k: int = 10) -> List[str]:
    if texts.empty:
        return []
    vec = TfidfVectorizer(stop_words="english", min_df=2)
    X = vec.fit_transform(texts)
    sums = X.sum(axis=0).A1
    terms = vec.get_feature_names_out()
    idx = sums.argsort()[::-1][:top_k]
    return [terms[i] for i in idx]

def build_dynamic_specs_for_video(video_identifier: str, df: pd.DataFrame, top_k_terms: int = 10) -> List[CommentSearchSpec]:
    comments = df[(df["post_type"] == "comment") & (df["video_url"] == video_identifier)]["content_clean"]
    video_terms = top_terms_tfidf(comments, top_k_terms)
    # LLM-suggested extra keywords
    sample = comments.sample(min(len(comments), 20), random_state=42).tolist()
    extra_terms = llm_suggest_terms(sample, max_terms=5)
    video_terms = list(dict.fromkeys(video_terms + extra_terms))

    return [
        CommentSearchSpec(
            name="bugs_issues",
            natural_question="Which comments report bugs, errors, or things not working?",
            should_include=list(set(BUG_WORDS + video_terms)),
        ),
        CommentSearchSpec(
            name="feature_requests",
            natural_question="Which comments ask for new features or improvements?",
            should_include=list(set(REQUEST_WORDS + video_terms)),
        ),
        CommentSearchSpec(
            name="praise_appreciation",
            natural_question="Which comments express praise or appreciation?",
            should_include=list(set(PRAISE_WORDS + video_terms)),
        ),
        CommentSearchSpec(
            name="viewer_questions",
            natural_question="Which comments are direct questions from viewers?",
            should_include=list(set(QUESTION_HINT + video_terms)),
            regex_filters=[r"\?"],
        ),
    ]

# ---------------------- SCORING ----------------------
def score_comments_with_specs(comments_df: pd.DataFrame,
                              specs: List[CommentSearchSpec]) -> pd.DataFrame:
    if comments_df.empty or not specs:
        return pd.DataFrame(columns=["comment_id", "video_url", "spec_name", "score"])

    texts = comments_df["content_clean"].astype(str).tolist()
    vec   = TfidfVectorizer(stop_words="english", min_df=2)
    X     = vec.fit_transform(texts)
    vocab = vec.vocabulary_

    parts = []
    for spec in specs:
        s = np.zeros(X.shape[0], dtype=float)
        # ... existing tf-idf, regex, length logic here (omitted for brevity) ...
        parts.append(pd.DataFrame({
            "comment_id": comments_df["id"].to_numpy(),
            "video_url": comments_df["video_url"].to_numpy(),
            "spec_name": spec.name,
            "score": s
        }))

    # LLM-based classification
    labels = [spec.name for spec in specs]
    llm_labels = [llm_classify_comment(t, labels) for t in texts]
    parts.append(pd.DataFrame({
        "comment_id": comments_df["id"].to_numpy(),
        "video_url": comments_df["video_url"].to_numpy(),
        "spec_name": llm_labels,
        "score": [np.nan]*len(llm_labels)
    }))

    return pd.concat(parts, ignore_index=True)

# ---------------------- SENTIMENT / TOPICS / QUESTIONS ----------------------
sia = SentimentIntensityAnalyzer()

def sentiment_0_1(texts: pd.Series) -> float:
    if texts.empty:
        return 0.5
    vals = texts.apply(lambda t: sia.polarity_scores(str(t))["compound"])
    return float(((vals + 1) / 2).mean())

def top_topics(texts: pd.Series, n_topics=5, n_words=5) -> List[str]:
    if texts.empty:
        return []
    vec = TfidfVectorizer(stop_words="english", min_df=2, max_features=5000)
    X = vec.fit_transform(texts.astype(str))
    n_topics = min(n_topics, X.shape[0])
    model = NMF(n_components=n_topics, init="nndsvd", random_state=42)
    H = model.fit_transform(X)
    terms = vec.get_feature_names_out()
    topics = []
    for comp in model.components_:
        idx = comp.argsort()[::-1][:n_words]
        topics.append(", ".join(terms[i] for i in idx))
    return topics

# ---------------------- PIPELINE RUN ----------------------
# 1) Load
_df = pd.read_csv(CSV_PATH)
_df.columns = [c.strip().lower() for c in _df.columns]
# 2) Clean
_df["url"] = _df["url"].fillna("").astype(str).str.strip()
_df["content"] = _df["content"].fillna("").astype(str)
_df["content_clean"] = _df["content"].apply(clean_text)
# 3) URL parse
_df[["video_url","video_id","comment_id"]] = _df["url"].apply(split_yt_url)
_df["is_video_post"] = _df["comment_id"].isna()
_df["post_type"] = _df["is_video_post"].map({True:"video", False:"comment"})

# 4) Build & score specs
static_specs = get_static_specs()
all_scores = []
for vid in _df.loc[_df.post_type=="video","video_url"].unique():
    specs = build_dynamic_specs_for_video(vid, _df, TOP_K_TERMS) + static_specs
    scores = score_comments_with_specs(_df[(_df.post_type=="comment") & (_df.video_url==vid)], specs)
    all_scores.append(scores)
spec_scores_long = pd.concat(all_scores, ignore_index=True)

# 5) Attach matches to df
# ... merge logic as before ...

# 6) Video analytics + LLM summary
analytics = []
for _, row in _df[_df.post_type=="video"].iterrows():
    vid = row["id"]
    comments = _df[_df.parent_id==vid]["content_clean"]
    rec = {
        "video_id": vid,
        "video_url": row["video_url"],
        "sentiment_0_1": round(sentiment_0_1(comments),3),
        "top_topics": top_topics(comments),
        "top_questions": [],  # reuse your top_questions func
    }
    rec["llm_summary"] = llm_summarize_video(rec)
    analytics.append(rec)
video_analytics_df = pd.DataFrame(analytics)

# 7) Save outputs
# ... your existing save logic ...

print("Pipeline complete.")
