import io

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Customer Feedback Sentiment Analyzer", page_icon="💬", layout="centered"
)

st.markdown(
    """
<style>
.sentiment-positive {color:#198754; font-size:26px; font-weight:700;}
.sentiment-negative {color:#dc3545; font-size:26px; font-weight:700;}
.sentiment-neutral {color:#0d6efd; font-size:26px; font-weight:700;}
</style>
""",
    unsafe_allow_html=True,
)

st.title("💬 Customer Feedback Sentiment Analyzer")
st.write("Enter a review to predict whether it is Positive, Negative or Neutral.")

tfidf = joblib.load("artifacts/tfidf_vectorizer.pkl")
model = joblib.load("artifacts/balanced_logistic_regression_model.pkl")

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


def complaint_topic(review):

    review = review.lower()
    topics = []

    if any(
        word in review
        for word in ["late", "delivery", "delivered", "shipping", "arrived", "package"]
    ):
        topics.append("Delivery")

    if any(
        word in review
        for word in ["price", "cost", "expensive", "cheap", "money", "refund"]
    ):
        topics.append("Price")

    if any(
        word in review
        for word in ["damaged", "broken", "quality", "defective", "stale", "bad"]
    ):
        topics.append("Quality")

    if any(
        word in review
        for word in ["support", "service", "customer care", "response", "help"]
    ):
        topics.append("Support")

    if not topics:
        topics.append("Other")

    return ", ".join(topics)


def excel_download(data):

    excel_file = io.BytesIO()
    data.to_excel(excel_file, index=False)
    return excel_file.getvalue()


with st.sidebar:
    st.header("About this app")
    st.write("**Model used:** Balanced Logistic Regression")
    st.write(
        "It was selected because it gives fairer performance across Positive, Negative and Neutral reviews."
    )
    st.write("Predictions below 60% confidence should be reviewed manually.")
    st.divider()
    st.caption("Complaint topics use simple keyword matching for basic reporting.")

examples = {
    "Write my own review": "",
    "Positive example": "Excellent product and very fast delivery.",
    "Negative example": "The worst product I have ever bought. It was broken, useless, and I want a refund.",
    "Neutral example": "The product is okay, but nothing special.",
}


def load_example():

    st.session_state.review_input = examples[st.session_state.example_choice]


def clear_review():

    st.session_state.example_choice = "Write my own review"
    st.session_state.review_input = ""


def clear_history():

    st.session_state.prediction_history = []


example_choice = st.selectbox(
    "Try an example",
    list(examples.keys()),
    key="example_choice",
    on_change=load_example,
)

review = st.text_area(
    "Customer Review",
    value=examples[example_choice],
    key="review_input",
    height=140,
    placeholder="Type or paste customer feedback here...",
)

predict_column, clear_column = st.columns(2)

with predict_column:
    predict_clicked = st.button("Predict Sentiment", type="primary")

with clear_column:
    st.button("Clear Review", on_click=clear_review)

if predict_clicked:

    if review.strip() == "":
        st.warning("Please enter a review.")

    else:
        review_tfidf = tfidf.transform([review])
        prediction = model.predict(review_tfidf)[0]
        probabilities = model.predict_proba(review_tfidf)[0]
        confidence = probabilities.max() * 100

        colors = {"Positive": "positive", "Negative": "negative", "Neutral": "neutral"}

        st.markdown(
            "Predicted Sentiment: "
            + '<span class="sentiment-'
            + colors[prediction]
            + '">'
            + prediction
            + "</span>",
            unsafe_allow_html=True,
        )
        st.write("Confidence:", round(confidence, 2), "%")

        topic = "Not needed"

        if prediction == "Negative":
            topic = complaint_topic(review)
            st.write("Complaint Topic:", topic)

        if confidence < 60:
            st.warning(
                "Low confidence prediction. Please review this feedback manually."
            )
        else:
            st.success("Confident prediction")

        probability_table = pd.DataFrame(
            {
                "Sentiment": model.classes_,
                "Probability (%)": (probabilities * 100).round(2),
            }
        ).set_index("Sentiment")

        st.subheader("All Sentiment Probabilities")
        st.bar_chart(probability_table)
        st.dataframe(probability_table, use_container_width=True)

        result = pd.DataFrame(
            {
                "Review": [review],
                "Predicted Sentiment": [prediction],
                "Confidence (%)": [round(confidence, 2)],
                "Complaint Topic": [topic],
            }
        )

        st.session_state.prediction_history.append(result.iloc[0].to_dict())

        st.download_button(
            "Download This Result as Excel",
            data=excel_download(result),
            file_name="sentiment_prediction.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

if st.session_state.prediction_history:

    st.divider()
    st.subheader("Prediction History")

    history = pd.DataFrame(st.session_state.prediction_history)
    st.dataframe(history, use_container_width=True)

    st.download_button(
        "Download All Predictions as Excel",
        data=excel_download(history),
        file_name="sentiment_prediction_history.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.button("Clear History", on_click=clear_history)
