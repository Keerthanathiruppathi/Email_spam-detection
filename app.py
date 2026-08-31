import streamlit as st
import joblib
import re
import time
import plotly.graph_objects as go

from datetime import datetime
from src.preprocess import clean_text


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="MailGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    model = joblib.load("model/spam_model.pkl")
    vectorizer = joblib.load("model/vectorizer.pkl")

    return model, vectorizer


model, vectorizer = load_model()


# ============================================================
# SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []


if "email_text" not in st.session_state:
    st.session_state.email_text = ""


# ============================================================
# CUSTOM CSS
# ============================================================

st.html("""
<style>

.stApp {

    background:
        radial-gradient(
            circle at 10% 10%,
            rgba(124, 58, 237, 0.30),
            transparent 25%
        ),

        radial-gradient(
            circle at 90% 10%,
            rgba(6, 182, 212, 0.25),
            transparent 25%
        ),

        radial-gradient(
            circle at 50% 100%,
            rgba(236, 72, 153, 0.15),
            transparent 30%
        ),

        linear-gradient(
            135deg,
            #050816,
            #0f172a,
            #111827
        );

    min-height: 100vh;
}


header {
    visibility: hidden;
}


footer {
    visibility: hidden;
}


.block-container {

    max-width: 1250px;

    padding-top: 35px !important;

    padding-bottom: 60px !important;
}


/* ============================================================
   HERO
   ============================================================ */

.hero {

    text-align: center;

    padding: 20px 10px 45px;
}


.badge {

    display: inline-block;

    padding: 9px 20px;

    border-radius: 50px;

    color: #ddd6fe;

    background:
        rgba(124, 58, 237, 0.15);

    border:
        1px solid
        rgba(167, 139, 250, 0.40);

    font-size: 13px;

    font-weight: 700;

    letter-spacing: 1px;
}


.hero-title {

    margin-top: 20px;

    font-size: 64px;

    font-weight: 900;

    line-height: 1.1;

    background:
        linear-gradient(
            90deg,
            #ffffff,
            #c4b5fd,
            #67e8f9
        );

    -webkit-background-clip: text;

    -webkit-text-fill-color: transparent;
}


.hero-subtitle {

    max-width: 760px;

    margin: 20px auto;

    color: #a8b3c7;

    font-size: 17px;

    line-height: 1.8;
}


/* ============================================================
   CARDS
   ============================================================ */

.card {

    background:
        rgba(255,255,255,0.055);

    border:
        1px solid
        rgba(255,255,255,0.11);

    border-radius: 24px;

    padding: 28px;

    backdrop-filter: blur(20px);

    box-shadow:
        0 20px 60px
        rgba(0,0,0,0.25);
}


.card-title {

    color: #ffffff;

    font-size: 23px;

    font-weight: 800;

    margin-bottom: 8px;
}


.card-description {

    color: #929db2;

    font-size: 14px;

    line-height: 1.7;

    margin-bottom: 15px;
}


/* ============================================================
   FEATURE CARDS
   ============================================================ */

.feature {

    background:
        rgba(255,255,255,0.045);

    border:
        1px solid
        rgba(255,255,255,0.09);

    border-radius: 18px;

    padding: 22px;

    text-align: center;

    min-height: 145px;

    transition: all 0.3s ease;
}


.feature:hover {

    transform: translateY(-5px);

    border-color:
        rgba(139,92,246,0.5);

    background:
        rgba(139,92,246,0.09);
}


.feature-icon {

    font-size: 35px;

    margin-bottom: 8px;
}


.feature-title {

    color: white;

    font-size: 16px;

    font-weight: 800;

    margin-bottom: 8px;
}


.feature-text {

    color: #8e9ab0;

    font-size: 13px;

    line-height: 1.6;
}


/* ============================================================
   TEXT AREA
   ============================================================ */

textarea {

    background:
        rgba(3,7,18,0.90) !important;

    color:
        #ffffff !important;

    border:
        1px solid
        rgba(139,92,246,0.35) !important;

    border-radius:
        16px !important;

    font-size:
        16px !important;
}


textarea:focus {

    border-color:
        #8b5cf6 !important;

    box-shadow:
        0 0 0 2px
        rgba(139,92,246,0.15) !important;
}


/* ============================================================
   BUTTON
   ============================================================ */

.stButton > button {

    width: 100%;

    min-height: 52px;

    border: none;

    border-radius: 15px;

    color: white;

    font-size: 15px;

    font-weight: 800;

    background:
        linear-gradient(
            90deg,
            #7c3aed,
            #2563eb
        );

    box-shadow:
        0 10px 30px
        rgba(124,58,237,0.30);

    transition: all 0.25s ease;
}


.stButton > button:hover {

    transform:
        translateY(-3px);

    box-shadow:
        0 15px 40px
        rgba(124,58,237,0.45);
}


/* ============================================================
   RESULT
   ============================================================ */

.result-card {

    margin-top: 25px;

    padding: 35px;

    text-align: center;

    border-radius: 24px;

    animation:
        slideUp 0.6s ease;
}


.spam {

    background:
        linear-gradient(
            135deg,
            rgba(239,68,68,0.22),
            rgba(190,24,93,0.10)
        );

    border:
        1px solid
        rgba(239,68,68,0.45);
}


.safe {

    background:
        linear-gradient(
            135deg,
            rgba(16,185,129,0.22),
            rgba(6,182,212,0.10)
        );

    border:
        1px solid
        rgba(16,185,129,0.45);
}


.result-icon {

    font-size: 60px;

    animation:
        pop 0.5s ease;
}


.result-title {

    color: white;

    font-size: 30px;

    font-weight: 900;

    margin-top: 10px;
}


.result-text {

    color: #b8c1d5;

    font-size: 15px;

    line-height: 1.7;

    margin-top: 10px;
}


@keyframes slideUp {

    from {

        opacity: 0;

        transform:
            translateY(25px);
    }

    to {

        opacity: 1;

        transform:
            translateY(0);
    }
}


@keyframes pop {

    0% {

        transform: scale(0.5);

        opacity: 0;
    }

    80% {

        transform: scale(1.15);
    }

    100% {

        transform: scale(1);

        opacity: 1;
    }
}


/* ============================================================
   STAT
   ============================================================ */

.stat {

    background:
        rgba(255,255,255,0.05);

    border:
        1px solid
        rgba(255,255,255,0.09);

    border-radius: 18px;

    padding: 20px;

    text-align: center;
}


.stat-number {

    color: #a78bfa;

    font-size: 30px;

    font-weight: 900;
}


.stat-label {

    color: #8d99b0;

    font-size: 12px;

    margin-top: 5px;

    letter-spacing: 1px;
}


/* ============================================================
   HISTORY
   ============================================================ */

.history-item {

    background:
        rgba(255,255,255,0.04);

    border:
        1px solid
        rgba(255,255,255,0.08);

    border-radius: 15px;

    padding: 16px;

    margin-bottom: 10px;

    color: #d5dbea;
}


.history-spam {

    border-left:
        4px solid #ef4444;
}


.history-safe {

    border-left:
        4px solid #10b981;
}


/* ============================================================
   FOOTER
   ============================================================ */

.footer {

    text-align: center;

    margin-top: 55px;

    padding: 25px;

    color: #69758c;

    font-size: 13px;
}


/* ============================================================
   MOBILE
   ============================================================ */

@media (max-width: 768px) {

    .hero-title {

        font-size: 42px;
    }

    .hero-subtitle {

        font-size: 15px;
    }

}

</style>
""")


# ============================================================
# HERO
# ============================================================

st.html("""
<div class="hero">

    <div class="badge">
        🛡️ AI-POWERED EMAIL SECURITY
    </div>

    <div class="hero-title">
        MailGuard AI
    </div>

    <div class="hero-subtitle">
        Detect unwanted and suspicious emails using
        Natural Language Processing and Machine Learning.
        Analyze your email instantly with intelligent
        spam detection.
    </div>

</div>
""")


# ============================================================
# SAMPLE EMAILS
# ============================================================

st.html("""
<div class="card-title">
    🧪 Try Sample Emails
</div>

<div class="card-description">
    Test the model instantly using one of these examples.
</div>
""")


sample1, sample2, sample3 = st.columns(3)


with sample1:

    if st.button("🚨 Sample Spam", use_container_width=True):

        st.session_state.email_text = """
Congratulations! You have won a $1,000 cash prize!
You are selected as our lucky winner.
Click this link immediately to claim your reward:
http://claim-your-prize.example.com
"""

        st.rerun()


with sample2:

    if st.button("🎁 Promotional Spam", use_container_width=True):

        st.session_state.email_text = """
FREE OFFER! Get 90% discount on your purchase.
Limited time offer. Click here now to receive
your exclusive reward.
"""

        st.rerun()


with sample3:

    if st.button("✅ Safe Email", use_container_width=True):

        st.session_state.email_text = """
Hi John,

Just a reminder that our project meeting is
scheduled for tomorrow at 10 AM.

Please bring the latest project report.

Regards,
Keerthana
"""

        st.rerun()


st.write("")


# ============================================================
# MAIN AREA
# ============================================================

left, right = st.columns(
    [1.5, 1],
    gap="large"
)


# ============================================================
# EMAIL INPUT
# ============================================================

with left:

    st.html("""
    <div class="card">

        <div class="card-title">
            ✉️ Analyze an Email
        </div>

        <div class="card-description">
            Paste the content of an email below.
            Our machine learning model will analyze
            the message and classify it.
        </div>

    </div>
    """)


    email_text = st.text_area(
        "Email message",
        value=st.session_state.email_text,
        height=270,
        placeholder="Paste your email message here...",
        label_visibility="collapsed"
    )


    analyze = st.button(
        "🔍 ANALYZE EMAIL",
        use_container_width=True
    )


# ============================================================
# DETECTION ENGINE
# ============================================================

with right:

    st.html("""
    <div class="card">

        <div class="card-title">
            🧠 Detection Engine
        </div>

        <div class="card-description">
            Your email passes through a machine learning
            pipeline.
        </div>

    </div>
    """)


    st.html("""
    <div class="feature">

        <div class="feature-icon">🧹</div>

        <div class="feature-title">
            Text Preprocessing
        </div>

        <div class="feature-text">
            Cleans and normalizes the email text.
        </div>

    </div>
    """)


    st.write("")


    st.html("""
    <div class="feature">

        <div class="feature-icon">🔢</div>

        <div class="feature-title">
            TF-IDF
        </div>

        <div class="feature-text">
            Converts text into numerical features.
        </div>

    </div>
    """)


    st.write("")


    st.html("""
    <div class="feature">

        <div class="feature-icon">🤖</div>

        <div class="feature-title">
            Multinomial Naive Bayes
        </div>

        <div class="feature-text">
            Predicts Spam or Not Spam.
        </div>

    </div>
    """)


# ============================================================
# PREDICTION
# ============================================================

if analyze:

    if not email_text.strip():

        st.warning(
            "⚠️ Please enter an email message first."
        )

    else:

        with st.spinner(
            "🧠 Analyzing your email..."
        ):

            time.sleep(0.7)

            cleaned_text = clean_text(
                email_text
            )

            vectorized_text = vectorizer.transform(
                [cleaned_text]
            )

            prediction = model.predict(
                vectorized_text
            )


        result = int(prediction[0])


        # ====================================================
        # PROBABILITY
        # ====================================================

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(
                vectorized_text
            )[0]

            classes = list(model.classes_)

            probability_map = {
                int(cls): float(prob)
                for cls, prob in zip(
                    classes,
                    probabilities
                )
            }

            spam_probability = (
                probability_map.get(1, 0)
                * 100
            )

            safe_probability = (
                probability_map.get(0, 0)
                * 100
            )

        else:

            if result == 1:

                spam_probability = 100
                safe_probability = 0

            else:

                spam_probability = 0
                safe_probability = 100


        confidence = max(
            spam_probability,
            safe_probability
        )


        # ====================================================
        # SAVE HISTORY
        # ====================================================

        history_item = {

            "time":
                datetime.now().strftime(
                    "%d %b %Y, %I:%M %p"
                ),

            "prediction":
                "SPAM"
                if result == 1
                else "NOT SPAM",

            "confidence":
                confidence,

            "preview":
                email_text[:80]
                .replace("\n", " ")
        }


        st.session_state.history.insert(
            0,
            history_item
        )


        # Keep only latest 10
        st.session_state.history = (
            st.session_state.history[:10]
        )


        # ====================================================
        # RESULT
        # ====================================================

        if result == 1:

            st.html(
                f"""
                <div class="result-card spam">

                    <div class="result-icon">
                        🚨
                    </div>

                    <div class="result-title">
                        SPAM DETECTED
                    </div>

                    <div class="result-text">

                        This email has been classified
                        as <strong>SPAM</strong>.

                        <br><br>

                        Model Confidence:
                        <strong>
                            {confidence:.2f}%
                        </strong>

                    </div>

                </div>
                """
            )

        else:

            st.html(
                f"""
                <div class="result-card safe">

                    <div class="result-icon">
                        ✅
                    </div>

                    <div class="result-title">
                        NOT SPAM
                    </div>

                    <div class="result-text">

                        This email appears to be
                        <strong>LEGITIMATE</strong>.

                        <br><br>

                        Model Confidence:
                        <strong>
                            {confidence:.2f}%
                        </strong>

                    </div>

                </div>
                """
            )


        # ====================================================
        # PROBABILITY VISUALIZATION
        # ====================================================

        st.write("")
        st.write("")


        st.html("""
        <div class="card-title">
            📊 Prediction Probability
        </div>

        <div class="card-description">
            Probability scores generated by the
            trained classification model.
        </div>
        """)


        fig = go.Figure()


        fig.add_trace(
            go.Bar(
                x=[
                    "Not Spam",
                    "Spam"
                ],

                y=[
                    safe_probability,
                    spam_probability
                ],

                text=[
                    f"{safe_probability:.1f}%",
                    f"{spam_probability:.1f}%"
                ],

                textposition="auto"
            )
        )


        fig.update_layout(

            height=350,

            yaxis=dict(
                range=[0, 100],
                title="Probability (%)"
            ),

            xaxis=dict(
                title=""
            ),

            showlegend=False,

            margin=dict(
                l=20,
                r=20,
                t=30,
                b=20
            ),

            paper_bgcolor="rgba(0,0,0,0)",

            plot_bgcolor="rgba(0,0,0,0)",

            font=dict(
                color="white"
            )
        )


        st.plotly_chart(
            fig,
            use_container_width=True
        )


        # ====================================================
        # EMAIL STATISTICS
        # ====================================================

        word_count = len(
            email_text.split()
        )

        character_count = len(
            email_text
        )

        link_count = len(
            re.findall(
                r"https?://\S+|www\.\S+",
                email_text
            )
        )


        st.html("""
        <div class="card-title">
            📈 Email Statistics
        </div>
        """)


        col1, col2, col3 = st.columns(3)


        with col1:

            st.html(
                f"""
                <div class="stat">

                    <div class="stat-number">
                        {word_count}
                    </div>

                    <div class="stat-label">
                        WORDS
                    </div>

                </div>
                """
            )


        with col2:

            st.html(
                f"""
                <div class="stat">

                    <div class="stat-number">
                        {character_count}
                    </div>

                    <div class="stat-label">
                        CHARACTERS
                    </div>

                </div>
                """
            )


        with col3:

            st.html(
                f"""
                <div class="stat">

                    <div class="stat-number">
                        {link_count}
                    </div>

                    <div class="stat-label">
                        LINKS
                    </div>

                </div>
                """
            )


# ============================================================
# HISTORY
# ============================================================

st.write("")
st.write("")


st.html("""
<div class="card-title">
    🕘 Prediction History
</div>

<div class="card-description">
    Your latest email analysis results are shown below.
</div>
""")


if st.session_state.history:

    for item in st.session_state.history:

        if item["prediction"] == "SPAM":

            css_class = "history-spam"
            icon = "🚨"

        else:

            css_class = "history-safe"
            icon = "✅"


        st.html(
            f"""
            <div class="history-item {css_class}">

                <strong>
                    {icon} {item["prediction"]}
                </strong>

                &nbsp;&nbsp;

                <span>
                    Confidence:
                    {item["confidence"]:.1f}%
                </span>

                <br>

                <small>
                    {item["time"]}
                </small>

                <br><br>

                <span>
                    {item["preview"]}...
                </span>

            </div>
            """
        )


    if st.button(
        "🗑️ Clear Prediction History",
        use_container_width=True
    ):

        st.session_state.history = []

        st.rerun()

else:

    st.info(
        "No predictions yet. Analyze an email to create history."
    )


# ============================================================
# HOW IT WORKS
# ============================================================

st.write("")
st.write("")


st.html("""
<div class="card-title">
    ⚙️ How MailGuard AI Works
</div>

<div class="card-description">
    Four steps transform your email into an
    intelligent spam prediction.
</div>
""")


step1, step2, step3, step4 = st.columns(4)


with step1:

    st.html("""
    <div class="feature">

        <div class="feature-icon">
            📩
        </div>

        <div class="feature-title">
            01. Input
        </div>

        <div class="feature-text">
            Enter an email message.
        </div>

    </div>
    """)


with step2:

    st.html("""
    <div class="feature">

        <div class="feature-icon">
            🧹
        </div>

        <div class="feature-title">
            02. Clean
        </div>

        <div class="feature-text">
            NLP preprocessing cleans the text.
        </div>

    </div>
    """)


with step3:

    st.html("""
    <div class="feature">

        <div class="feature-icon">
            🔢
        </div>

        <div class="feature-title">
            03. Vectorize
        </div>

        <div class="feature-text">
            TF-IDF converts text into features.
        </div>

    </div>
    """)


with step4:

    st.html("""
    <div class="feature">

        <div class="feature-icon">
            🎯
        </div>

        <div class="feature-title">
            04. Predict
        </div>

        <div class="feature-text">
            Naive Bayes predicts the category.
        </div>

    </div>
    """)


# ============================================================
# TECHNOLOGY STACK
# ============================================================

st.write("")
st.write("")


st.html("""
<div class="card">

    <div class="card-title">
        🚀 Technology Stack
    </div>

    <div class="card-description">

        Python • Pandas • NumPy • NLTK •
        Scikit-learn • TF-IDF •
        Multinomial Naive Bayes •
        Plotly • Streamlit

    </div>

</div>
""")


# ============================================================
# FOOTER
# ============================================================

st.html("""
<div class="footer">

    🛡️ <strong>MailGuard AI</strong>

    <br><br>

    Intelligent Email Spam Detection

    <br><br>

    <strong> All rights reserved and developed by Keerthana✨ </strong>

</div>
""")