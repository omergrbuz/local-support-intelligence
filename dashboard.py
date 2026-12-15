
import httpx
import pandas as pd
import streamlit as st


# -----------------------------------
# 1. CONFIGURATION
# -----------------------------------

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Local Support Intelligence",
    page_icon="📊",
    layout="wide"
)


# -----------------------------------
# 2. API FUNCTIONS
# -----------------------------------

def api_get(endpoint):

    response = httpx.get(
        f"{API_URL}{endpoint}",
        timeout=60
    )

    response.raise_for_status()

    return response.json()


def api_post(endpoint, payload):

    response = httpx.post(
        f"{API_URL}{endpoint}",
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    return response.json()


# -----------------------------------
# 3. PAGE HEADER
# -----------------------------------

st.title("Local Support Intelligence")

st.caption(
    "Local LLM Powered Customer Feedback Analysis Platform"
)


# -----------------------------------
# 4. API CONNECTION
# -----------------------------------

try:

    health = api_get("/health")

    stats = api_get("/stats")

    reviews = api_get("/reviews?limit=500&offset=0")

except httpx.HTTPError as error:

    st.error(
        "API connection failed. "
        "Please make sure FastAPI is running."
    )

    st.code(str(error))

    st.stop()


# -----------------------------------
# 5. SIDEBAR
# -----------------------------------

st.sidebar.title("Navigation")

st.sidebar.success("API Connected")

if st.sidebar.button("Refresh Dashboard"):
    st.rerun()


# -----------------------------------
# 6. KPI METRICS
# -----------------------------------

st.header("Overview")

sentiments = stats["sentiment_distribution"]

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Total Reviews",
    stats["total_reviews"]
)

col2.metric(
    "Positive",
    sentiments.get("positive", 0)
)

col3.metric(
    "Negative",
    sentiments.get("negative", 0)
)

col4.metric(
    "Mixed",
    sentiments.get("mixed", 0)
)

col5.metric(
    "Human Review",
    stats["human_review_required"]
)


# -----------------------------------
# 7. ANALYTICS CHARTS
# -----------------------------------

st.divider()

st.header("Analytics")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:

    st.subheader("Category Distribution")

    category_data = pd.DataFrame(
        list(stats["category_distribution"].items()),
        columns=["Category", "Count"]
    )

    st.bar_chart(
        category_data.set_index("Category")
    )


with chart_col2:

    st.subheader("Sentiment Distribution")

    sentiment_data = pd.DataFrame(
        list(sentiments.items()),
        columns=["Sentiment", "Count"]
    )

    st.bar_chart(
        sentiment_data.set_index("Sentiment")
    )


# -----------------------------------
# 8. REVIEW FILTERS
# -----------------------------------

st.divider()

st.header("Customer Reviews")

if reviews:

    df = pd.DataFrame(reviews)

    filter_col1, filter_col2, filter_col3 = st.columns(3)

    categories = [
        "All"
    ] + sorted(df["category"].dropna().unique().tolist())

    sentiments_list = [
        "All"
    ] + sorted(df["sentiment"].dropna().unique().tolist())

    with filter_col1:

        selected_category = st.selectbox(
            "Filter by Category",
            categories
        )

    with filter_col2:

        selected_sentiment = st.selectbox(
            "Filter by Sentiment",
            sentiments_list
        )

    with filter_col3:

        human_only = st.checkbox(
            "Human Review Required Only"
        )

    if selected_category != "All":

        df = df[
            df["category"] == selected_category
        ]

    if selected_sentiment != "All":

        df = df[
            df["sentiment"] == selected_sentiment
        ]

    if human_only:

        df = df[
            df["requires_human_review"] == True
        ]

    display_columns = [
        "review_id",
        "review_text",
        "category",
        "sentiment",
        "priority",
        "requires_human_review"
    ]

    df = df[display_columns].rename(
        columns={
            "review_id": "Review ID",
            "review_text": "Customer Feedback",
            "category": "Category",
            "sentiment": "Sentiment",
            "priority": "Priority",
            "requires_human_review": "Human Review"
        }
    )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Displaying {len(df)} reviews."
    )

else:

    st.info("No customer reviews found.")


# -----------------------------------
# 9. NEW REVIEW ANALYSIS
# -----------------------------------

st.divider()

st.header("Analyze New Customer Review")

with st.form("review_analysis_form"):

    review_id = st.text_input(
        "Review ID (Optional)",
        placeholder="Example: review-101"
    )

    review_text = st.text_area(
        "Customer Feedback",
        placeholder="Enter a customer review...",
        height=120
    )

    submitted = st.form_submit_button(
        "Analyze Review",
        use_container_width=True
    )


if submitted:

    if not review_text.strip():

        st.warning("Please enter a customer review.")

    else:

        payload = {
            "review_text": review_text.strip()
        }

        if review_id.strip():

            payload["review_id"] = review_id.strip()

        with st.spinner("Local LLM is analyzing the review..."):

            try:

                result = api_post(
                    "/reviews/analyze",
                    payload
                )

                st.session_state["last_submission"] = result

                st.rerun()

            except httpx.HTTPError as error:

                st.error("Review analysis failed.")

                st.code(str(error))


# -----------------------------------
# 10. DISPLAY LAST ANALYSIS
# -----------------------------------

if st.session_state.get("last_submission"):

    st.success("Review successfully analyzed and saved!")

    st.subheader("Latest Analysis Result")

    st.json(
        st.session_state["last_submission"]
    )
