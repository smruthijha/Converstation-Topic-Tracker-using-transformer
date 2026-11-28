# 💠 Nexus AI — Conversation Topic Tracker

### AI-Powered Conversation Topic Detection, Segmentation & Summarization

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Transformers-Hugging%20Face-yellow?style=for-the-badge&logo=huggingface&logoColor=black" />
  <img src="https://img.shields.io/badge/NLP-AI-purple?style=for-the-badge" />
</p>

### 🚀 [Live Demo](https://cpu-scheduler-visulaizer.streamlit.app/) &nbsp;|&nbsp; 📂 [Repository](https://github.com/smruthijha/cpu-scheduling-visualizer)

---

## 🚀 Overview

**Nexus AI** is an intelligent conversation analysis system that automatically identifies topic changes, segments conversations into meaningful sections, generates AI-powered summaries, and extracts important keywords.

Built using Transformer-based NLP models, the application understands the semantic relationship between sentences rather than relying only on keyword matching.

It provides an interactive Streamlit dashboard where users can upload `.txt` files or paste conversations and explore the resulting topic insights through visual analytics.

## ✨ Key Features

| Feature | Description |
|---|---|
| 🧠 Semantic Analysis | Generates sentence embeddings using Sentence Transformers |
| 🔍 Topic Detection | Identifies semantic changes and segments conversations |
| ✨ AI Summarization | Generates concise topic summaries using FLAN-T5 |
| 🏷️ Topic Titles | Automatically generates descriptive topic titles |
| 🔑 Keyword Extraction | Extracts important keywords using TF-IDF |
| 📊 Interactive Dashboard | Displays topic distribution and conversation analytics |
| 📂 Multiple Input Options | Supports pasted text and TXT file uploads |
| 📈 Topic Explorer | Explores individual topics, summaries and sentences |
| 📥 Report Export | Downloads analysis results in CSV format |

## 🛠️ Technology Stack

### Programming Language
- Python

### Machine Learning & NLP
- Sentence Transformers
- Hugging Face Transformers
- FLAN-T5 Small
- MiniLM (`all-MiniLM-L6-v2`)
- Scikit-learn
- TF-IDF

### Dashboard & Visualization
- Streamlit
- Plotly
- Pandas

### Development Tools
- VS Code
- Git
- GitHub

## 🏗️ Project Architecture

```text
AI-Conversation-Topic-Tracker/
│
├── app.py
│
├── models/
│   ├── embeddings.py
│   ├── topic_detector.py
│   └── summarizer.py
│
├── utils/
│   ├── preprocessing.py
│   ├── keyword_extractor.py
│   └── report_generator.py
│
├── dataset/
│   └── sample_conversation.txt
│
├── requirements.txt
├── .gitignore
└── README.md
```

### Module Description

| Module | Responsibility |
|---|---|
| `app.py` | Main Streamlit dashboard and application workflow |
| `embeddings.py` | Generates semantic sentence embeddings |
| `topic_detector.py` | Detects topic boundaries using embedding similarity |
| `summarizer.py` | Generates topic titles and summaries |
| `preprocessing.py` | Cleans and splits conversation text |
| `keyword_extractor.py` | Extracts important keywords using TF-IDF |
| `report_generator.py` | Generates downloadable CSV reports |

## ⚙️ How It Works

The system follows a sequential NLP processing pipeline.

```text
        INPUT CONVERSATION
                |
                ▼
       TEXT PREPROCESSING
                |
                ▼
       SENTENCE EXTRACTION
                |
                ▼
     SENTENCE EMBEDDINGS
       (MiniLM Transformer)
                |
                ▼
       TOPIC SEGMENTATION
                |
                ▼
      TOPIC-WISE ANALYSIS
          /     |      \
         ▼      ▼       ▼
      TITLES  SUMMARY  KEYWORDS
         \      |      /
          \     |     /
                ▼
       INTERACTIVE DASHBOARD
                |
                ▼
          CSV REPORT
```

### Processing Steps

**1. Text Preprocessing**

The input conversation is cleaned and divided into individual sentences.

**2. Sentence Embedding Generation**

The MiniLM Transformer model converts sentences into numerical semantic representations.

**3. Topic Segmentation**

The system compares embeddings from surrounding context windows using cosine similarity to identify potential topic boundaries.

**4. Topic Summarization**

FLAN-T5 Small generates concise summaries and descriptive titles for detected topics.

**5. Keyword Extraction**

TF-IDF identifies important words and phrases within each topic.

**6. Visualization and Reporting**

The results are presented through an interactive Streamlit dashboard and can be exported as a CSV report.

## 🤖 Models Used

| Model | Purpose |
|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | Semantic sentence embeddings |
| `google/flan-t5-small` | Topic summarization and title generation |

## 💻 Installation & Setup

### Prerequisites

- Python 3.11 or later
- Git
- Internet connection for downloading pretrained models

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate into the project:

```bash
cd AI-Conversation-Topic-Tracker
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
python -m streamlit run app.py
```

The dashboard will open in your default browser.

> **Note:** Pretrained Transformer models are downloaded when first initialized. An internet connection is required for the initial model download.

## 📊 Dashboard Modules

### 1. Overview
Displays the platform introduction, analysis metrics and recent topic insights.

### 2. Analyze Conversation
Allows users to paste conversation text or upload a TXT file for processing.

### 3. Topic Explorer
Displays individual topic titles, summaries, extracted keywords and original sentences.

### 4. Analytics
Provides interactive charts, topic composition and conversation timeline information.

### 5. Reports
Displays report previews and allows users to export the results as CSV.

## 🎯 Project Objectives

- Automate topic identification in unstructured conversations.
- Apply Transformer-based semantic representations to NLP tasks.
- Segment long conversations into meaningful topic groups.
- Generate concise summaries of individual discussion segments.
- Extract relevant keywords for better information discovery.
- Present NLP results through an accessible analytical dashboard.

## 🔮 Future Enhancements

- Real-time conversation analysis.
- Speaker identification and speaker-wise topic tracking.
- Semantic similarity heatmaps.
- Advanced topic boundary detection.
- PDF and DOCX input support.
- Multilingual conversation processing.
- AI-powered question answering over detected topics.
- Conversation search and historical analysis.

## 👩‍💻 Developer

**Developed by **Smruthi Jha****

Focused on applying Natural Language Processing, Transformer architectures, semantic analysis and interactive data visualization to real-world conversation understanding.

---

<p align="center">
  <b>💠 Nexus AI — Turning Conversations into Meaningful Insights.</b>
</p>
