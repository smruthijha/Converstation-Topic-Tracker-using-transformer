
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time

from utils.preprocessing import preprocess_conversation
from models.embeddings import EmbeddingModel
from models.topic_detector import TopicDetector
from models.summarizer import TopicSummarizer
from utils.keyword_extractor import extract_keywords
from utils.report_generator import generate_report


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Nexus AI | Conversation Intelligence",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

/* Main background */

.stApp {
    background: linear-gradient(
        135deg,
        #080d1a 0%,
        #10172b 50%,
        #0b1020 100%
    );
    color: #e5e7eb;
}

/* Hide default Streamlit branding */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    background: transparent !important;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #111a30,
        #0b1120
    );
    border-right: 1px solid #273451;
}

/* ================================
   PROFESSIONAL SIDEBAR NAVIGATION
================================ */

/* Sidebar width */

section[data-testid="stSidebar"] {
    min-width: 285px;
    max-width: 285px;
    background: linear-gradient(
        180deg,
        #111a30 0%,
        #0b1222 100%
    );
    border-right: 1px solid #354466;
}

/* Navigation heading */

.nav-heading {
    color: #a5b4fc;
    font-size: 14px;
    font-weight: 800;
    letter-spacing: 2px;
    margin: 15px 0 18px 5px;
}

.nav-heading span {
    color: #a78bfa;
    font-size: 21px;
    margin-right: 9px;
}

/* Radio group */

section[data-testid="stSidebar"]
div[role="radiogroup"] {
    gap: 9px;
    display: flex;
    flex-direction: column;
}

/* Individual navigation options */

section[data-testid="stSidebar"]
div[role="radiogroup"] > label {
    background: #18243d;
    border: 1px solid #344365;
    border-radius: 12px;
    padding: 13px 15px;
    min-height: 52px;
    cursor: pointer;
    transition: all 0.25s ease;
    margin: 0;
}

/* Navigation text */

section[data-testid="stSidebar"]
div[role="radiogroup"] > label p {
    color: #dbe4f5 !important;
    font-size: 15px !important;
    font-weight: 600 !important;
}

/* Hover effect */

section[data-testid="stSidebar"]
div[role="radiogroup"] > label:hover {
    background: #27365b;
    border-color: #8b5cf6;
    transform: translateX(5px);
    box-shadow: 0 4px 15px rgba(124,58,237,0.18);
}

/* Radio accent */

section[data-testid="stSidebar"]
div[role="radiogroup"] input {
    accent-color: #a78bfa;
    width: 17px;
    height: 17px;
    cursor: pointer;
}

/* Selected navigation card */

section[data-testid="stSidebar"]
div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(
        105deg,
        #5834a5,
        #3730a3
    );
    border: 1px solid #a78bfa;
    box-shadow: 0 4px 20px rgba(124,58,237,0.3);
}

/* Selected navigation text */

section[data-testid="stSidebar"]
div[role="radiogroup"] > label:has(input:checked) p {
    color: #ffffff !important;
    font-weight: 750 !important;
}

/* Remove excess label spacing */

section[data-testid="stSidebar"]
div[role="radiogroup"] > label > div {
    align-items: center;
}

/* Sidebar divider */

section[data-testid="stSidebar"] hr {
    border-color: #354466;
    margin-top: 22px;
    margin-bottom: 22px;
}

section[data-testid="stSidebar"] p {
    color: #cbd5e1;
}

/* Main content */

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Hero section */

.hero {
    background: linear-gradient(
        110deg,
        #171d3b,
        #31266c,
        #173c68
    );
    padding: 35px;
    border-radius: 20px;
    border: 1px solid #4b4b91;
    margin-bottom: 30px;
    box-shadow: 0 10px 40px rgba(0,0,0,0.25);
    animation: fadeIn 0.8s ease;
}

.hero h1 {
    color: white;
    font-size: 36px;
    font-weight: 750;
    margin-bottom: 8px;
}

.hero p {
    color: #c7d2fe;
    font-size: 15px;
}

/* Metric cards */

div[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #18223c,
        #111a30
    );
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #303e61;
    box-shadow: 0 5px 20px rgba(0,0,0,0.15);
    transition: all 0.3s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-5px);
    border-color: #8b5cf6;
    box-shadow: 0 10px 25px rgba(124,58,237,0.2);
}

div[data-testid="stMetricLabel"] {
    color: #a5b4fc !important;
}

div[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-weight: 700;
}

/* Section headings */

h1, h2, h3 {
    color: #f1f5f9 !important;
}

h2 {
    font-size: 25px !important;
}

h3 {
    font-size: 19px !important;
}

/* Buttons */

.stButton > button {
    background: linear-gradient(
        100deg,
        #7c3aed,
        #4f46e5
    );
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: 650;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    background: linear-gradient(
        100deg,
        #9333ea,
        #6366f1
    );
    transform: translateY(-2px);
    box-shadow: 0 5px 20px rgba(124,58,237,0.35);
}

/* Download button */

.stDownloadButton > button {
    background: linear-gradient(
        100deg,
        #0891b2,
        #2563eb
    );
    color: white;
    border: none;
    border-radius: 10px;
    transition: all 0.3s ease;
}

.stDownloadButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 5px 20px rgba(37,99,235,0.3);
}

/* Input fields */

.stTextArea textarea,
.stTextInput input {
    background-color: #111a30 !important;
    color: white !important;
    border: 1px solid #37466b !important;
    border-radius: 10px !important;
}

.stTextArea textarea:focus {
    border-color: #8b5cf6 !important;
}

/* Select boxes */

div[data-baseweb="select"] > div {
    background-color: #111a30;
    border-color: #37466b;
}

/* Expanders */

div[data-testid="stExpander"] {
    background-color: #131d33;
    border: 1px solid #303e61;
    border-radius: 12px;
    transition: border 0.3s ease;
}

div[data-testid="stExpander"]:hover {
    border-color: #7c3aed;
}

/* Progress bar */

.stProgress > div > div > div {
    background: linear-gradient(
        90deg,
        #7c3aed,
        #06b6d4
    );
}

/* Custom topic card */

.topic-card {
    background: linear-gradient(
        145deg,
        #192441,
        #111a30
    );
    border: 1px solid #344365;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 15px;
    transition: all 0.3s ease;
}

.topic-card:hover {
    transform: translateY(-3px);
    border-color: #8b5cf6;
}



/* Status tags */

.tag {
    display: inline-block;
    background: #312e81;
    color: #c4b5fd;
    padding: 5px 12px;
    border-radius: 20px;
    font-size: 12px;
    margin: 3px;
}

/* Footer */

.footer {
    text-align: center;
    color: #64748b;
    padding: 25px;
    border-top: 1px solid #26334d;
    margin-top: 40px;
}

/* Animations */

@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(15px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes glow {
    0% {
        box-shadow: 0 0 5px rgba(139,92,246,0.1);
    }
    50% {
        box-shadow: 0 0 20px rgba(139,92,246,0.25);
    }
    100% {
        box-shadow: 0 0 5px rgba(139,92,246,0.1);
    }
}

.hero {
    animation: fadeIn 0.8s ease, glow 4s infinite;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# MODEL LOADING
# =====================================================

@st.cache_resource
def load_embedding_model():
    return EmbeddingModel()


@st.cache_resource
def load_summarizer():
    return TopicSummarizer()


# =====================================================
# SESSION STATE
# =====================================================

if "analysis" not in st.session_state:
    st.session_state.analysis = None

if "analysis_time" not in st.session_state:
    st.session_state.analysis_time = 0


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <div style="padding: 15px 5px 25px 5px;">
        <h2 style="color:#a78bfa;">💠 NEXUS AI</h2>
        <p style="color:#94a3b8; font-size:12px;">
            CONVERSATION INTELLIGENCE
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("""
    <div class="nav-heading">
        <span>⌘</span> NAVIGATION
    </div>
    """, unsafe_allow_html=True)

    nav_options = [
        "Overview",
        "Analyze Conversation",
        "Topic Explorer",
        "Analytics",
        "Reports"
    ]

    nav_icons = {
        "Overview": "⌂",
        "Analyze Conversation": "✦",
        "Topic Explorer": "◈",
        "Analytics": "▥",
        "Reports": "▤"
    }

    page = st.radio(
        "Dashboard Navigation",
        nav_options,
        format_func=lambda x: f"{nav_icons[x]}    {x}",
        label_visibility="collapsed",
        key="dashboard_navigation"
    )

    st.divider()

    st.markdown("### ⚙️ Model Settings")

    threshold = st.slider(
        "Topic Detection Sensitivity",
        0.20,
        0.85,
        0.45,
        0.05,
        help="Lower values generally detect more topic boundaries."
    )

    window_size = st.slider(
        "Context Window Size",
        1,
        4,
        2,
        help="Number of surrounding sentences used for comparison."
    )

    st.divider()

    st.markdown("""
    <div style="
        background:#17233d;
        padding:15px;
        border-radius:12px;
        border:1px solid #344365;
    ">
        <p style="color:#a78bfa; font-weight:bold;">
            MODEL STATUS
        </p>
        <p style="color:#cbd5e1; font-size:13px;">
            ● Sentence Transformers<br>
            ● FLAN-T5 Summarizer<br>
            ● TF-IDF Keywords
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        "<p style='color:#64748b; font-size:11px; margin-top:25px;'>"
        "NEXUS AI • NLP PROJECT"
        "</p>",
        unsafe_allow_html=True
    )


# =====================================================
# REUSABLE UI FUNCTIONS
# =====================================================

def show_hero(title, subtitle):

    st.markdown(f"""
    <div class="hero">
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def get_results():
    return st.session_state.analysis


def show_metrics(results):

    total_sentences = results["total_sentences"]
    topics = results["topics"]
    processing_time = results["processing_time"]

    average = (
        total_sentences / len(topics)
        if topics else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Sentences",
            total_sentences,
            help="Total sentences extracted from the conversation."
        )

    with col2:
        st.metric(
            "Topics Detected",
            len(topics),
            help="Number of distinct conversation segments."
        )

    with col3:
        st.metric(
            "Avg. Sentences / Topic",
            round(average, 2)
        )

    with col4:
        st.metric(
            "Processing Time",
            f"{processing_time:.2f}s"
        )


def show_topic_cards(topics):

    for item in topics:

        with st.expander(
            f"💠 Topic {item['topic_number']}  |  {item['title']}",
            expanded=False
        ):

            st.markdown("#### AI Summary")

            st.write(item["summary"])

            st.markdown("#### Important Keywords")

            if item["keywords"]:

                keyword_html = "".join(
                    f'<span class="tag">{keyword}</span>'
                    for keyword in item["keywords"]
                )

                st.markdown(
                    keyword_html,
                    unsafe_allow_html=True
                )

            else:
                st.caption("No keywords identified.")

            st.markdown("#### Conversation Segment")

            for sentence in item["sentences"]:
                st.markdown(f"- {sentence}")

            st.caption(
                f"{len(item['sentences'])} sentences in this topic"
            )


def create_topic_chart(topics):

    chart_data = pd.DataFrame([
        {
            "Topic": f"Topic {item['topic_number']}",
            "Sentences": len(item["sentences"]),
            "Title": item["title"]
        }
        for item in topics
    ])

    fig = px.bar(
        chart_data,
        x="Topic",
        y="Sentences",
        color="Topic",
        text="Sentences",
        hover_data=["Title"],
        template="plotly_dark",
        title="Sentence Distribution Across Topics"
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            color="#cbd5e1",
            family="Arial"
        ),
        showlegend=False,
        margin=dict(l=20, r=20, t=60, b=20),
        title_font=dict(size=18)
    )

    fig.update_traces(
        marker_line_width=0,
        textposition="outside",
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Sentences: %{y}<br>"
            "Title: %{customdata[0]}"
            "<extra></extra>"
        )
    )

    return fig


# =====================================================
# OVERVIEW PAGE
# =====================================================

if page == "Overview":

    show_hero(
        "Conversation Intelligence",
        "An AI-powered workspace for understanding conversations, "
        "discovering topics and extracting meaningful insights."
    )

    st.markdown("## Dashboard Overview")

    results = get_results()

    if results:

        show_metrics(results)

        st.markdown("### Recent Analysis")

        col1, col2 = st.columns([1.5, 1])

        with col1:

            st.plotly_chart(
                create_topic_chart(results["topics"]),
                use_container_width=True
            )

        with col2:

            st.markdown("#### Detected Topics")

            for item in results["topics"]:

                st.markdown(
                    f"""
                    <div class="topic-card">
                        <span style="color:#a78bfa;">
                            TOPIC {item['topic_number']}
                        </span>
                        <h4 style="color:white;">
                            {item['title']}
                        </h4>
                        <p style="color:#94a3b8;">
                            {len(item['sentences'])} sentences
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    else:

        st.markdown("""
        <div class="topic-card">
            <h3 style="color:#a78bfa;">
                Welcome to Nexus AI
            </h3>
            <p style="color:#cbd5e1;">
                Your conversation intelligence dashboard is ready.
                Start by analyzing a conversation to generate
                topic insights and visual analytics.
            </p>
        </div>
        """, unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("AI Models", "2")

        with col2:
            st.metric("Analysis Engine", "Active")

        with col3:
            st.metric("Input Formats", "2")

        st.info(
            "Open 'Analyze Conversation' from the sidebar "
            "to start your first analysis."
        )

    st.markdown("## Platform Capabilities")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="topic-card">
            <h3>🧠 Semantic Analysis</h3>
            <p style="color:#94a3b8;">
                Transformer embeddings identify semantic
                relationships between sentences.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="topic-card">
            <h3>✨ Topic Summarization</h3>
            <p style="color:#94a3b8;">
                FLAN-T5 generates concise summaries
                and descriptive topic titles.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="topic-card">
            <h3>📊 Smart Analytics</h3>
            <p style="color:#94a3b8;">
                Explore topic distributions,
                keywords and conversation segments.
            </p>
        </div>
        """, unsafe_allow_html=True)


# =====================================================
# ANALYZE CONVERSATION PAGE
# =====================================================

elif page == "Analyze Conversation":
    
    SAMPLE_CONVERSATION = """
        User: I am preparing for my Natural Language Processing examination.
        Assistant: Which topics are you currently studying?
        User: I am learning about transformers, word embeddings, tokenization and text classification.
        Assistant: You should also practice TF-IDF, Bag of Words and sentiment analysis.
        User: I need to improve my understanding of semantic similarity.

        User: I am also searching for internship opportunities in AI and machine learning.
        Assistant: Have you explored any internship platforms?
        User: I have been looking at LinkedIn, Internshala and Wellfound.
        Assistant: You should also build practical projects to strengthen your portfolio.
        User: I am planning to develop an AI-powered chatbot as my next project.

        User: Our university is organizing a technology festival next month.
        Assistant: That sounds interesting. What activities are planned?
        User: There will be coding competitions, project exhibitions and technical workshops.
        Assistant: Are you planning to participate?
        User: Yes, I want to showcase my AI project and participate in the coding competition.
    """

    show_hero(
        "Analyze Conversation",
        "Upload a text file or paste your conversation "
        "to discover hidden topics using Transformer models."
    )

    st.markdown("## Input Workspace")
    
    sample_col1, sample_col2 = st.columns([1, 2])
    
    with sample_col1:
        if st.button(
            "✨ Try Sample Conversation",
            use_container_width=True
        ):
            st.session_state["conversation_input"] = SAMPLE_CONVERSATION
            st.session_state["input_method"] = "Paste Conversation"
            st.rerun()
        
        with sample_col2:
            st.caption(
                "New to Nexus AI? Load a sample conversation "
                "to test topic detection and summarization."
            )

    input_method = st.radio(
        "Choose your input method",
        ["Paste Conversation", "Upload TXT File"],
        horizontal=True,
        key="input_method"
    )

    conversation = ""

    if input_method == "Paste Conversation":

        conversation = st.text_area(
            "Conversation Text",
            height=280,
            placeholder=(
                "Paste your conversation here...\n\n"
                "Example:\n"
                "I am preparing for my NLP examination.\n"
                "I need help understanding transformers.\n"
                "I am also searching for internship opportunities."
            ),
            key="conversation_input"
        )

    else:

        uploaded_file = st.file_uploader(
            "Upload your conversation",
            type=["txt"],
            help="Only TXT files are supported."
        )

        if uploaded_file is not None:

            conversation = uploaded_file.getvalue().decode(
                "utf-8-sig",
                errors="replace"
            )

            st.success(
                f"File loaded: {uploaded_file.name}"
            )

            st.text_area(
                "File Preview",
                conversation,
                height=200,
                disabled=True
            )

    if conversation:

        word_count = len(conversation.split())
        character_count = len(conversation)

        col1, col2 = st.columns(2)

        col1.metric("Words", word_count)
        col2.metric("Characters", character_count)

    st.divider()

    if st.button(
        "🚀  Analyze Conversation",
        type="primary",
        use_container_width=True
    ):

        if not conversation.strip():

            st.error(
                "Please enter a conversation or upload a TXT file."
            )

        else:

            try:

                start_time = time.perf_counter()

                status = st.status(
                    "Initializing AI analysis...",
                    expanded=True
                )

                progress = st.progress(0)

                status.write("Preprocessing conversation...")

                sentences = preprocess_conversation(
                    conversation
                )

                if not sentences:
                    raise ValueError(
                        "No valid sentences were found."
                    )

                progress.progress(10)

                status.write(
                    f"Successfully extracted {len(sentences)} sentences."
                )

                status.write("Loading Transformer models...")

                embedding_model = load_embedding_model()
                summarizer = load_summarizer()

                progress.progress(25)

                status.write("Generating sentence embeddings...")

                embeddings = embedding_model.generate_embeddings(
                    sentences
                )

                progress.progress(45)

                status.write("Detecting semantic topic changes...")

                detector = TopicDetector(
                    threshold=threshold,
                    window_size=window_size
                )

                topics = detector.detect_topics(
                    sentences,
                    embeddings
                )

                if not topics:
                    raise ValueError(
                        "No topics could be detected."
                    )

                progress.progress(55)

                status.write(
                    f"Detected {len(topics)} conversation topics."
                )

                topic_results = []

                for index, topic_sentences in enumerate(topics):

                    status.write(
                        f"Generating insights for Topic {index + 1}..."
                    )

                    title = summarizer.generate_title(
                        topic_sentences
                    )

                    summary = summarizer.generate_summary(
                        topic_sentences
                    )

                    keywords = extract_keywords(
                        topic_sentences
                    )

                    topic_results.append({
                        "topic_number": index + 1,
                        "title": title,
                        "summary": summary,
                        "keywords": keywords,
                        "sentences": topic_sentences
                    })

                    progress.progress(
                        55 + int(
                            40 * (index + 1) / len(topics)
                        )
                    )

                processing_time = (
                    time.perf_counter() - start_time
                )

                st.session_state.analysis = {
                    "topics": topic_results,
                    "total_sentences": len(sentences),
                    "processing_time": processing_time,
                    "conversation": conversation
                }

                st.session_state.analysis_time = processing_time

                progress.progress(100)

                status.update(
                    label="Analysis completed successfully!",
                    state="complete",
                    expanded=False
                )

                st.success(
                    "Your conversation has been analyzed successfully."
                )

                st.rerun()

            except Exception as error:

                st.error(
                    f"Analysis failed: {str(error)}"
                )

                st.info(
                    "Check your input, dependencies and internet "
                    "connection for model downloads."
                )

    results = get_results()

    if results:

        st.divider()

        st.markdown("## Latest Analysis Results")

        show_metrics(results)

        st.markdown("### Detected Topics")

        show_topic_cards(results["topics"])


# =====================================================
# TOPIC EXPLORER PAGE
# =====================================================

elif page == "Topic Explorer":

    show_hero(
        "Topic Explorer",
        "Explore AI-generated topic titles, summaries, keywords "
        "and the original conversation segments."
    )

    results = get_results()

    if not results:

        st.info(
            "No analysis available. Analyze a conversation first."
        )

    else:

        topics = results["topics"]

        st.markdown(
            f"## Explore {len(topics)} Detected Topics"
        )

        selected_topic = st.selectbox(
            "Select a topic",
            options=list(range(len(topics))),
            format_func=lambda i: (
                f"Topic {topics[i]['topic_number']} — "
                f"{topics[i]['title']}"
            )
        )

        item = topics[selected_topic]

        st.markdown(
            f"""
            <div class="topic-card">
                <span class="tag">
                    TOPIC {item['topic_number']}
                </span>
                <h2 style="color:white;">
                    {item['title']}
                </h2>
                <p style="color:#cbd5e1;">
                    {item['summary']}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Sentences",
                len(item["sentences"])
            )

        with col2:
            st.metric(
                "Keywords",
                len(item["keywords"])
            )

        st.markdown("### Important Keywords")

        if item["keywords"]:

            for keyword in item["keywords"]:

                st.markdown(
                    f'<span class="tag">{keyword}</span>',
                    unsafe_allow_html=True
                )

        else:
            st.caption("No keywords available.")

        st.markdown("### Original Conversation")

        for index, sentence in enumerate(
            item["sentences"],
            start=1
        ):

            st.markdown(
                f"""
                <div class="topic-card">
                    <span style="color:#a78bfa;">
                        SENTENCE {index}
                    </span>
                    <p style="color:#e2e8f0;">
                        {sentence}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )


# =====================================================
# ANALYTICS PAGE
# =====================================================

elif page == "Analytics":

    show_hero(
        "Conversation Analytics",
        "Visualize topic distribution and understand "
        "how your conversation is structured."
    )

    results = get_results()

    if not results:

        st.info(
            "Analyze a conversation to unlock analytics."
        )

    else:

        topics = results["topics"]

        show_metrics(results)

        st.divider()

        st.markdown("## Topic Distribution")

        chart_data = pd.DataFrame([
            {
                "Topic": f"Topic {item['topic_number']}",
                "Sentences": len(item["sentences"]),
                "Title": item["title"]
            }
            for item in topics
        ])

        st.plotly_chart(
            create_topic_chart(topics),
            use_container_width=True
        )

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### Topic Composition")

            pie = px.pie(
                chart_data,
                values="Sentences",
                names="Topic",
                hole=0.55,
                template="plotly_dark",
                title="Conversation Topic Composition"
            )

            pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#cbd5e1",
                legend_title_text="Topics"
            )

            pie.update_traces(
                textposition="inside",
                textinfo="percent+label"
            )

            st.plotly_chart(
                pie,
                use_container_width=True
            )

        with col2:

            st.markdown("### Topic Statistics")

            st.dataframe(
                chart_data,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.markdown("## Conversation Timeline")

        for item in topics:

            percentage = (
                len(item["sentences"])
                / results["total_sentences"]
            ) * 100

            st.markdown(
                f"**Topic {item['topic_number']} — "
                f"{item['title']}**"
            )

            st.progress(
                int(percentage)
            )

            st.caption(
                f"{len(item['sentences'])} sentences "
                f"({percentage:.1f}% of conversation)"
            )


# =====================================================
# REPORTS PAGE
# =====================================================

elif page == "Reports":

    show_hero(
        "Reports & Export",
        "Download your conversation analysis and keep "
        "a structured record of detected topics."
    )

    results = get_results()

    if not results:

        st.info(
            "No reports available. Analyze a conversation first."
        )

    else:

        st.markdown("## Analysis Report")

        show_metrics(results)

        st.divider()

        st.markdown("### Report Preview")

        report_data = pd.DataFrame([
            {
                "Topic Number": item["topic_number"],
                "Topic Title": item["title"],
                "Summary": item["summary"],
                "Keywords": ", ".join(item["keywords"]),
                "Sentence Count": len(item["sentences"])
            }
            for item in results["topics"]
        ])

        st.dataframe(
            report_data,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Export Options")

        csv_report = generate_report(
            results["topics"]
        )

        st.download_button(
            label="📥 Download CSV Report",
            data=csv_report,
            file_name="conversation_topic_report.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.caption(
            "The CSV contains topic titles, summaries, keywords "
            "and conversation segments."
        )

        st.divider()

        st.markdown("### Analysis Information")

        st.write(
            f"Total sentences: {results['total_sentences']}"
        )

        st.write(
            f"Topics identified: {len(results['topics'])}"
        )

        st.write(
            f"Processing time: "
            f"{results['processing_time']:.2f} seconds"
        )


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    <p style="color:#a78bfa; font-weight:bold;">
        💠 NEXUS AI — CONVERSATION INTELLIGENCE
    </p>
    <p>
        Transformer-Based Topic Detection and Segmentation
    </p>
    <p style="font-size:11px;">
        Built by Smruthi Jha using Python • Streamlit • Sentence Transformers • FLAN-T5
    </p>
</div>
""", unsafe_allow_html=True)
