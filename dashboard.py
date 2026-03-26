import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from wordcloud import WordCloud
import joblib
import re
from datetime import datetime, timedelta
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# ------------------------------------------------------------
# 1. Load data and model
# ------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv('ecocash_reviews.csv')
    df['at'] = pd.to_datetime(df['at'])
    # Add sentiment column if not present (based on score)
    if 'sentiment' not in df.columns:
        def map_rating(r):
            if r >= 4:
                return 'positive'
            elif r <= 2:
                return 'negative'
            else:
                return 'neutral'
        df['sentiment'] = df['score'].apply(map_rating)
    return df

@st.cache_resource
def load_model():
    model = joblib.load('ecocash_sentiment_model.pkl')
    vectorizer = joblib.load('ecocash_vectorizer.pkl')
    return model, vectorizer

# For BERT (optional) – uncomment if you have the model saved
# @st.cache_resource
# def load_bert():
#     from transformers import BertTokenizer, BertForSequenceClassification
#     tokenizer = BertTokenizer.from_pretrained('./ecocash_bert_model')
#     model = BertForSequenceClassification.from_pretrained('./ecocash_bert_model')
#     return tokenizer, model

# Load everything
df = load_data()
model, vectorizer = load_model()

# ------------------------------------------------------------
# 2. Helper functions
# ------------------------------------------------------------
def clean_text(text):
    """Same cleaning as used during training."""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_topics(df_neg, n_topics=3, n_words=10):
    """Extract topics from negative reviews using LDA."""
    if len(df_neg) < 10:
        return ["Not enough negative reviews to extract topics."]
    vectorizer_topic = TfidfVectorizer(max_features=1000, stop_words='english')
    dtm = vectorizer_topic.fit_transform(df_neg['cleaned'])
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
    lda.fit(dtm)
    words = vectorizer_topic.get_feature_names_out()
    topics = []
    for topic_idx, topic in enumerate(lda.components_):
        top_words = [words[i] for i in topic.argsort()[:-n_words-1:-1]]
        topics.append(f"Topic {topic_idx+1}: " + ", ".join(top_words))
    return topics

# Clean the text if not already done
if 'cleaned' not in df.columns:
    df['cleaned'] = df['content'].apply(clean_text)
    df = df[df['cleaned'] != '']

# ------------------------------------------------------------
# 3. Sidebar – Filters
# ------------------------------------------------------------
st.sidebar.header("Filters")

# Date range
min_date = df['at'].min().date()
max_date = df['at'].max().date()
start_date = st.sidebar.date_input("Start date", min_date)
end_date = st.sidebar.date_input("End date", max_date)

# Sentiment filter
sentiment_options = st.sidebar.multiselect(
    "Sentiment", 
    df['sentiment'].unique(), 
    default=df['sentiment'].unique()
)

# Apply filters
mask = (df['at'].dt.date >= start_date) & (df['at'].dt.date <= end_date) & (df['sentiment'].isin(sentiment_options))
filtered_df = df[mask]

# ------------------------------------------------------------
# 4. Main Dashboard
# ------------------------------------------------------------
st.title("Mobile Money Sentiment Monitor")
st.markdown("Real‑time insights from EcoCash Google Play reviews")

# ---- KPI cards ----
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total Reviews", len(filtered_df))
with col2:
    pos_count = (filtered_df['sentiment'] == 'positive').sum()
    pos_pct = pos_count / len(filtered_df) * 100 if len(filtered_df) > 0 else 0
    st.metric("Positive", f"{pos_count} ({pos_pct:.1f}%)")
with col3:
    neg_count = (filtered_df['sentiment'] == 'negative').sum()
    neg_pct = neg_count / len(filtered_df) * 100 if len(filtered_df) > 0 else 0
    st.metric("Negative", f"{neg_count} ({neg_pct:.1f}%)")

# ---- Sentiment trend over time (interactive) ----
st.subheader("Sentiment Trend Over Time")
daily = filtered_df.groupby([filtered_df['at'].dt.date, 'sentiment']).size().unstack(fill_value=0)
if not daily.empty:
    fig = px.line(daily, x=daily.index, y=daily.columns, title="Daily Sentiment Volume")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No data for selected period")

# ---- Complaint categories (topic modeling on negative reviews) ----
st.subheader("Top Complaint Categories")
neg_df = filtered_df[filtered_df['sentiment'] == 'negative']
topics = get_topics(neg_df)
for t in topics:
    st.write(f"- {t}")

# ---- Word clouds ----
st.subheader("Word Clouds")
col1, col2 = st.columns(2)
with col1:
    st.write("**Positive Reviews**")
    pos_text = ' '.join(filtered_df[filtered_df['sentiment']=='positive']['cleaned'])
    if pos_text:
        wc = WordCloud(width=400, height=200, background_color='white').generate(pos_text)
        fig, ax = plt.subplots(figsize=(4,2))
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)
    else:
        st.write("No positive reviews")
with col2:
    st.write("**Negative Reviews**")
    neg_text = ' '.join(filtered_df[filtered_df['sentiment']=='negative']['cleaned'])
    if neg_text:
        wc = WordCloud(width=400, height=200, background_color='white').generate(neg_text)
        fig, ax = plt.subplots(figsize=(4,2))
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)
    else:
        st.write("No negative reviews")

# ---- Alert ----
st.subheader("Alerts")
last_7 = filtered_df[filtered_df['at'] >= datetime.now() - timedelta(days=7)]
if not last_7.empty:
    neg_7 = (last_7['sentiment'] == 'negative').sum()
    neg_7_pct = neg_7 / len(last_7) * 100
    if neg_7_pct > 50:
        st.error(f"⚠️ High negative sentiment ({neg_7_pct:.1f}%) in the last 7 days! Consider investigating.")
    else:
        st.success(f"✅ Negative sentiment in last 7 days: {neg_7_pct:.1f}% – within normal range.")
else:
    st.info("No data in the last 7 days.")

# ---- Live prediction (using logistic regression) ----
st.sidebar.header("Try the Model")
user_input = st.sidebar.text_area("Paste a review here:")
if st.sidebar.button("Predict Sentiment"):
    if user_input.strip():
        cleaned = clean_text(user_input)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        st.sidebar.success(f"Predicted sentiment: **{pred}**")
    else:
        st.sidebar.warning("Please enter a review.")

# ---- Optional: Live prediction with BERT (uncomment if BERT model is available) ----
# if st.sidebar.checkbox("Use BERT (slower)"):
#     from transformers import BertTokenizer, BertForSequenceClassification
#     tokenizer, bert_model = load_bert()
#     inputs = tokenizer(user_input, return_tensors="pt", truncation=True, padding=True, max_length=128)
#     outputs = bert_model(**inputs)
#     pred_id = outputs.logits.argmax().item()
#     sentiment_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
#     st.sidebar.write(f"BERT predicts: {sentiment_map[pred_id]}")

# ---- Raw data viewer ----
with st.expander("View raw data"):
    st.dataframe(filtered_df[['content', 'score', 'sentiment', 'at']].head(100))