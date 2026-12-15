
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    create_engine,
    String,
    Text,
    Boolean,
    DateTime
)

from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    sessionmaker
)


# 1. Database file location
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

DATABASE_URL = f"sqlite:///{(DATA_DIR / 'analysis.db').as_posix()}"


# 2. Database connection
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)


# 3. SQLAlchemy base class
class Base(DeclarativeBase):
    pass


# 4. Database table
class ReviewAnalysis(Base):

    __tablename__ = "review_analyses"

    review_id: Mapped[str] = mapped_column(
        String(100),
        primary_key=True
    )

    review_text: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    category: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True
    )

    sentiment: Mapped[Optional[str]] = mapped_column(
        String(20),
        nullable=True
    )

    priority: Mapped[Optional[str]] = mapped_column(
        String(20),
        nullable=True
    )

    summary: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True
    )

    requires_human_review: Mapped[Optional[bool]] = mapped_column(
        Boolean,
        nullable=True
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False
    )

    error: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc)
    )


# 5. Create database tables
Base.metadata.create_all(engine)


# 6. Database session
SessionLocal = sessionmaker(
    bind=engine,
    expire_on_commit=False
)


# 7. Save analysis results
def save_results_to_db(results: list[dict]):

    with SessionLocal() as session:

        try:

            for item in results:

                record = ReviewAnalysis(
                    review_id=str(item["review_id"]),
                    review_text=str(item.get("review_text", "")),
                    category=item.get("category"),
                    sentiment=item.get("sentiment"),
                    priority=item.get("priority"),
                    summary=item.get("summary"),
                    requires_human_review=item.get(
                        "requires_human_review"
                    ),
                    status=item["status"],
                    error=item.get("error")
                )

                # Existing review IDs are updated.
                session.merge(record)

            session.commit()

            print(
                f"\n{len(results)} records saved to SQLite."
            )

        except Exception:
            session.rollback()
            raise
