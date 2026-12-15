
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, text

from test_llm import analyze_ticket
from database import SessionLocal, ReviewAnalysis

import logging

logger = logging.getLogger(__name__)


# -----------------------------------
# 1. FASTAPI APPLICATION
# -----------------------------------

app = FastAPI(
    title="Local Support Intelligence API",
    description="Local LLM based customer feedback analysis system.",
    version="1.0.0"
)


# -----------------------------------
# 2. REQUEST SCHEMA
# -----------------------------------

class ReviewRequest(BaseModel):

    review_id: str | None = Field(
        default=None,
        description="Optional unique review ID"
    )

    review_text: str = Field(
        min_length=1,
        description="Customer feedback text"
    )


# -----------------------------------
# 3. RESPONSE SCHEMA
# -----------------------------------

class ReviewResponse(BaseModel):

    review_id: str
    review_text: str
    category: str
    sentiment: str
    priority: str
    summary: str
    requires_human_review: bool
    status: str


# -----------------------------------
# 4. ROOT ENDPOINT
# -----------------------------------

@app.get("/")
def home():

    return {
        "message": "Local Support Intelligence API is running!",
        "version": "1.0.0"
    }


# -----------------------------------
# 5. HEALTH CHECK
# -----------------------------------

@app.get("/health")
def health_check():

    try:
        with SessionLocal() as session:
            session.execute(text("SELECT 1"))

        return {
            "status": "healthy",
            "database": "connected",
            "llm": "Ollama configured"
        }

    except Exception:
        logger.exception("Database health check failed.")

        raise HTTPException(
            status_code=503,
            detail="Database connection failed."
        )


# -----------------------------------
# 6. ANALYZE CUSTOMER REVIEW
# -----------------------------------

@app.post(
    "/reviews/analyze",
    response_model=ReviewResponse
)
def analyze_review(request: ReviewRequest):

    review_text = request.review_text.strip()

    if not review_text:
        raise HTTPException(
            status_code=422,
            detail="Review text cannot be empty."
        )

    review_id = request.review_id or str(uuid4())

    # Run local LLM analysis
    try:
        result = analyze_ticket(review_text)

    except Exception:
        logger.exception("LLM analysis failed.")

        raise HTTPException(
            status_code=502,
            detail="Local LLM analysis failed."
        )

    # Save result to SQLite
    try:

        with SessionLocal() as session:

            record = ReviewAnalysis(
                review_id=review_id,
                review_text=review_text,
                category=result.category,
                sentiment=result.sentiment,
                priority=result.priority,
                summary=result.summary,
                requires_human_review=result.requires_human_review,
                status="success",
                error=None
            )

            session.merge(record)
            session.commit()

    except Exception:
        logger.exception("Database save failed.")
        
        raise HTTPException(
            status_code=500,
            detail="Database save failed."
        )

    return ReviewResponse(
        review_id=review_id,
        review_text=review_text,
        category=result.category,
        sentiment=result.sentiment,
        priority=result.priority,
        summary=result.summary,
        requires_human_review=result.requires_human_review,
        status="success"
    )


# -----------------------------------
# 7. GET ALL ANALYZED REVIEWS
# -----------------------------------

@app.get("/reviews")
def get_reviews(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0)
):

    with SessionLocal() as session:

        records = (
            session.query(ReviewAnalysis)
            .filter(ReviewAnalysis.status == "success")
            .order_by(ReviewAnalysis.updated_at.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )

        return [
            {
                "review_id": item.review_id,
                "review_text": item.review_text,
                "category": item.category,
                "sentiment": item.sentiment,
                "priority": item.priority,
                "summary": item.summary,
                "requires_human_review": item.requires_human_review,
                "status": item.status
            }
            for item in records
        ]


# -----------------------------------
# 8. ANALYTICS ENDPOINT
# -----------------------------------

@app.get("/stats")
def get_statistics():

    with SessionLocal() as session:

        query = session.query(ReviewAnalysis).filter(
            ReviewAnalysis.status == "success"
        )

        total = query.count()

        categories = (
            session.query(
                ReviewAnalysis.category,
                func.count(ReviewAnalysis.review_id)
            )
            .filter(ReviewAnalysis.status == "success")
            .group_by(ReviewAnalysis.category)
            .all()
        )

        sentiments = (
            session.query(
                ReviewAnalysis.sentiment,
                func.count(ReviewAnalysis.review_id)
            )
            .filter(ReviewAnalysis.status == "success")
            .group_by(ReviewAnalysis.sentiment)
            .all()
        )

        human_review_count = query.filter(
            ReviewAnalysis.requires_human_review.is_(True)
        ).count()

        return {
            "total_reviews": total,
            "category_distribution": {
                category: count
                for category, count in categories
            },
            "sentiment_distribution": {
                sentiment: count
                for sentiment, count in sentiments
            },
            "human_review_required": human_review_count
        }
