# CORD-19 Analysis and Streamlit App (Notebook-style .py)
# File: cord19_analysis.py
# Usage:
# 1) Place metadata.csv in the same folder as this script (or provide an absolute path).
# 2) Open this file in Jupyter / VSCode and run cells, or run as a script (some plotting sections open windows).
# 3) To run the Streamlit app: save the `streamlit_app()` cell as app.py (instructions below) and run `streamlit run app.py`.

# %%
"""
PART 0 - Setup
- Installs (if needed): wordcloud, streamlit
- Imports
"""
# If you need to install packages, uncomment and run these lines in your environment (NOT inside this file when using Streamlit):
# !pip install wordcloud streamlit

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import seaborn as sns
import json
from pathlib import Path



# Make plots inline when running in notebook
# (If running as plain script, matplotlib will open windows)

# %%
"""
CONFIGURATION
Set path to your metadata.csv file. By default it assumes metadata.csv is in the same folder.
"""
DATA_PATH = Path("metadata.csv")


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# %%
"""
PART 1: Data Loading and Basic Exploration
"""

def load_metadata(path=DATA_PATH):
    """Load metadata.csv into a pandas DataFrame with low_memory=False to avoid dtype issues."""
    if not path.exists():
        raise FileNotFoundError(f"metadata.csv not found at {path}. Please put the file in the working directory or change DATA_PATH.")
    df = pd.read_csv(path, low_memory=False)
    return df

# Load
print("Loading data from:", DATA_PATH)
df = load_metadata()

# Basic inspection
print('\n-- Basic shape and columns --')
print(df.shape)
print('\n-- Column dtypes (first 20 rows) --')
print(df.dtypes)
print('\n-- First 5 rows --')
print(df.head().T)

# Missing values summary
print('\n-- Missing values (top 30) --')
missing = df.isnull().sum().sort_values(ascending=False)
print(missing.head(30))

# Basic statistics
print('\n-- Basic numerical statistics --')
print(df.describe(include=[np.number]).T)

# Save a small sample so you can inspect quickly
sample_path = OUTPUT_DIR / "sample_head.csv"
df.head(100).to_csv(sample_path, index=False)
print(f"Saved sample head to {sample_path}")

# %%
"""
PART 2: Data Cleaning and Preparation
Goals:
- Identify columns with many missing values
- Convert publish_time to datetime
- Extract year
- Create an abstract word count
- Create cleaned dataset saved to outputs/cleaned_metadata.csv
"""

# Identify columns with high missingness
missing_frac = df.isnull().mean().sort_values(ascending=False)
print('\n-- Missing fraction (top 30) --')
print(missing_frac.head(30))

# Decide cutoff for dropping columns (e.g., > 0.8 missing)
COL_MISSING_THRESHOLD = 0.8
cols_to_drop = missing_frac[missing_frac > COL_MISSING_THRESHOLD].index.tolist()
print(f"\nColumns with > {COL_MISSING_THRESHOLD*100:.0f}% missing (dropping): {cols_to_drop}")

# Make a copy
df_clean = df.copy()
# Drop high-missing columns
if cols_to_drop:
    df_clean.drop(columns=cols_to_drop, inplace=True)

# Convert publish_time to datetime
if 'publish_time' in df_clean.columns:
    df_clean['publish_time'] = pd.to_datetime(df_clean['publish_time'], errors='coerce')
    # If any years are missing after conversion, they will be NaT
    df_clean['year'] = df_clean['publish_time'].dt.year
else:
    print("Warning: 'publish_time' not found in columns. Year extraction skipped.")

# Create abstract word count
if 'abstract' in df_clean.columns:
    df_clean['abstract_filled'] = df_clean['abstract'].fillna("")
    df_clean['abstract_word_count'] = df_clean['abstract_filled'].apply(lambda x: len(str(x).split()))
else:
    print("Warning: 'abstract' column not found. Skipping abstract_word_count.")

# Basic title cleanup
if 'title' in df_clean.columns:
    df_clean['title_filled'] = df_clean['title'].fillna("")
else:
    df_clean['title_filled'] = ""

# Drop rows missing both title and abstract (optionally)
initial_rows = len(df_clean)
df_clean = df_clean.dropna(subset=['title', 'publish_time'], how='any')
rows_after = len(df_clean)
print(f"Dropped rows without title or publish_time: {initial_rows - rows_after}")

# Save cleaned dataset (compressed to save space)
clean_path = OUTPUT_DIR / "cleaned_metadata.csv.gz"
df_clean.to_csv(clean_path, index=False, compression='gzip')
print(f"Saved cleaned dataset to {clean_path}")

# %%
"""
PART 3: Data Analysis and Visualization
- Count papers by year
- Top journals
- Frequent words in titles
- Visualizations saved to outputs/
"""

# Helper: safe value counts

def safe_value_counts(series, topn=20):
    if series is None:
        return pd.Series()
    return series.fillna('Unknown').value_counts().head(topn)

# 1) Count papers by year
if 'year' in df_clean.columns:
    year_counts = df_clean['year'].value_counts().sort_index()
    print('\nPublications per year:')
    print(year_counts)
    fig, ax = plt.subplots(figsize=(8,4))
    ax.bar(year_counts.index.astype('Int64'), year_counts.values)
    ax.set_xlabel('Year')
    ax.set_ylabel('Number of papers')
    ax.set_title('Publications by Year')
    plt.tight_layout()
    year_plot_path = OUTPUT_DIR / 'publications_by_year.png'
    fig.savefig(year_plot_path)
    print(f"Saved plot to {year_plot_path}")
else:
    print("Year column missing; skipping publications by year plot.")

# 2) Top journals
journal_counts = safe_value_counts(df_clean.get('journal'), topn=20)
print('\nTop journals:')
print(journal_counts)
if not journal_counts.empty:
    fig, ax = plt.subplots(figsize=(10,5))
    journal_counts.plot(kind='bar', ax=ax)
    ax.set_ylabel('Count')
    ax.set_title('Top Journals Publishing COVID-19 Research')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    journal_plot_path = OUTPUT_DIR / 'top_journals.png'
    fig.savefig(journal_plot_path)
    print(f"Saved plot to {journal_plot_path}")

# 3) Most frequent words in titles (simple tokenization)
import re

all_titles = " ".join(df_clean['title_filled'].dropna().astype(str).values)
# Basic cleaning
tokens = re.findall(r"\b[a-zA-Z]{3,}\b", all_titles.lower())  # words with length>=3
from collections import Counter
word_counts = Counter(tokens)
most_common_words = word_counts.most_common(50)
print('\nMost common words in titles (top 30):')
print(most_common_words[:30])

# Save top words as CSV
words_df = pd.DataFrame(most_common_words, columns=['word', 'count'])
words_df.to_csv(OUTPUT_DIR / 'title_word_counts.csv', index=False)

# 4) Word cloud of titles
if all_titles.strip():
    wc = WordCloud(width=1600, height=800, background_color='white', max_words=200)
    wc.generate(all_titles)
    fig, ax = plt.subplots(figsize=(12,6))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    plt.tight_layout()
    wc_path = OUTPUT_DIR / 'title_wordcloud.png'
    fig.savefig(wc_path)
    print(f"Saved wordcloud to {wc_path}")
else:
    print("No titles available for wordcloud.")

# 5) Distribution by source
if 'source_x' in df_clean.columns:
    source_counts = df_clean['source_x'].fillna('Unknown').value_counts().head(20)
    print('\nTop sources:')
    print(source_counts)
    fig, ax = plt.subplots(figsize=(10,4))
    source_counts.plot(kind='bar', ax=ax)
    ax.set_title('Paper Counts by Source')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    source_plot_path = OUTPUT_DIR / 'source_counts.png'
    fig.savefig(source_plot_path)
    print(f"Saved plot to {source_plot_path}")
else:
    print("source_x column missing; skipping source distribution plot.")

# %%
"""
PART 4: Streamlit Application

Below is a minimal Streamlit app. Save the block as `app.py` and run `streamlit run app.py`.
It expects `cleaned_metadata.csv.gz` to be in the same folder.
"""

streamlit_app_code = r"""
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

st.set_page_config(layout='wide')
st.title('CORD-19 Data Explorer')
st.write('Simple exploration of COVID-19 research papers (metadata.csv)')

@st.cache_data
def load_data(path='cleaned_metadata.csv.gz'):
    df = pd.read_csv(path, compression='gzip', low_memory=False)
    # Ensure publish_time is datetime
    if 'publish_time' in df.columns:
        df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
        df['year'] = df['publish_time'].dt.year
    else:
        df['year'] = pd.NA
    df['title'] = df.get('title', '').fillna('')
    return df

try:
    data = load_data()
except Exception as e:
    st.error(f"Failed to load cleaned dataset: {e}")
    st.stop()

# Sidebar filters
min_year = int(pd.to_numeric(data['year'], errors='coerce').min(skipna=True))
max_year = int(pd.to_numeric(data['year'], errors='coerce').max(skipna=True))

year_range = st.sidebar.slider('Select year range', min_year, max_year, (max(min_year, 2019), max_year))
source_filter = st.sidebar.multiselect('Source (top 10)', options=data['source_x'].fillna('Unknown').value_counts().head(10).index.tolist(), default=None)

filtered = data.copy()
filtered = filtered[(filtered['year'] >= year_range[0]) & (filtered['year'] <= year_range[1])]
if source_filter:
    filtered = filtered[filtered['source_x'].fillna('Unknown').isin(source_filter)]

st.sidebar.write('Records after filter:', len(filtered))

# Main content
st.header('Summary')
col1, col2 = st.columns(2)
with col1:
    st.metric('Total records (filtered)', len(filtered))
    st.metric('Unique journals', filtered['journal'].nunique() if 'journal' in filtered.columns else 'N/A')
with col2:
    st.metric('Year range', f"{filtered['year'].min()} - {filtered['year'].max()}")

st.header('Publications by Year')
by_year = filtered['year'].value_counts().sort_index()
fig, ax = plt.subplots()
ax.bar(by_year.index.astype('Int64'), by_year.values)
ax.set_xlabel('Year')
ax.set_ylabel('Count')
st.pyplot(fig)

st.header('Top Journals')
top_j = filtered['journal'].fillna('Unknown').value_counts().head(10)
fig, ax = plt.subplots()
top_j.plot(kind='bar', ax=ax)
ax.set_ylabel('Count')
plt.xticks(rotation=45, ha='right')
st.pyplot(fig)

st.header('Word Cloud of Titles')
all_titles = ' '.join(filtered['title'].astype(str).values)
if all_titles.strip():
    wc = WordCloud(width=800, height=400, background_color='white').generate(all_titles)
    fig, ax = plt.subplots(figsize=(10,4))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    st.pyplot(fig)
else:
    st.write('No titles to generate word cloud.')

st.header('Sample Data')
st.dataframe(filtered.head(200))

"""

app_path = OUTPUT_DIR / 'app.py'
with open(app_path, 'w', encoding='utf-8') as f:
    f.write(streamlit_app_code)
print(f"Saved Streamlit app template to {app_path}")

# %%
"""
PART 5: Documentation & Reflection
- This script saved key outputs to the outputs/ folder.
- Create a short report file summarizing findings.
"""

report_lines = []
report_lines.append('# CORD-19 Metadata Analysis Report')
report_lines.append('\n## Quick summary')
report_lines.append(f"- Original rows: {len(df)}")
report_lines.append(f"- Cleaned rows: {len(df_clean)}")
report_lines.append(f"- Columns dropped due to high missingness (> {COL_MISSING_THRESHOLD}): {cols_to_drop}")
report_lines.append('\n## Key findings (automatic)')
if 'year' in df_clean.columns:
    ycounts = df_clean['year'].value_counts().sort_index()
    report_lines.append(f"- Publications by year (min..max): {ycounts.index.min()} .. {ycounts.index.max()}")
    report_lines.append(f"- Top year by count: {int(ycounts.idxmax())} ({int(ycounts.max())} papers)")

report_md = '\n'.join(report_lines)
report_path = OUTPUT_DIR / 'report_summary.md'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(report_md)
print(f"Saved report summary to {report_path}")

# Final message print to console
print('\nALL DONE. Outputs saved to the outputs/ folder:')
for p in OUTPUT_DIR.iterdir():
    print('-', p)

print('\nNext steps:')
print('1) Open outputs/ for plots and cleaned data.')
print('2) To run the Streamlit app: `streamlit run outputs/app.py` (move app.py to working dir if needed).')
print('3) Open this file in a Jupyter environment to run cell-by-cell and iterate.')
