from datetime import date, datetime

from sqlalchemy import (
    String,
    Text,
    Float,
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    JSON,
    UniqueConstraint,
    CheckConstraint,
    func,
)

from sqlalchemy.orm import (
    Mapped,
    mapped_column,
    relationship,
)

from app.database.connection import Base


# -----------------------------
# PRODUCTS TABLE
# -----------------------------

class Product(Base):

    __tablename__ = "products"

    __table_args__ = (
        UniqueConstraint(
            "brand_key",
            "product_key",
            name="uq_product_identity",
        ),
    )

    id: Mapped[int] = mapped_column(
        primary_key=True
    )

    brand: Mapped[str] = mapped_column(
        String(255)
    )

    product_name: Mapped[str] = mapped_column(
        String(500)
    )

    brand_key: Mapped[str] = mapped_column(
        String(255)
    )

    product_key: Mapped[str] = mapped_column(
        String(500)
    )

    image_url: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    image_source: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    image_status: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    reviews: Mapped[list["Review"]] = relationship(
        back_populates="product"
    )


# -----------------------------
# REVIEWS TABLE
# -----------------------------

class Review(Base):

    __tablename__ = "reviews"

    __table_args__ = (
        UniqueConstraint(
            "source",
            "external_review_id",
            name="uq_source_review",
        ),

        CheckConstraint(
            "rating IS NULL OR "
            "(rating >= 1 AND rating <= 5)",
            name="ck_review_rating",
        ),
    )

    id: Mapped[int] = mapped_column(
        primary_key=True
    )

    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.id"),
        index=True,
    )

    source: Mapped[str] = mapped_column(
        String(255)
    )

    external_review_id: Mapped[str] = mapped_column(
        String(255)
    )

    variant: Mapped[str | None] = mapped_column(
        String(255)
    )

    quantity: Mapped[str | None] = mapped_column(
        String(100)
    )

    rating: Mapped[float | None] = mapped_column(
        Float
    )

    review_title: Mapped[str | None] = mapped_column(
        Text
    )

    review_text: Mapped[str | None] = mapped_column(
        Text
    )

    review_date: Mapped[date | None] = mapped_column(
        Date
    )

    verified_purchase: Mapped[bool | None] = mapped_column(
        Boolean
    )

    source_url: Mapped[str | None] = mapped_column(
        Text
    )

    review_images: Mapped[list[str] | None] = mapped_column(
        JSON,
        nullable=True,
    )

    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    product: Mapped["Product"] = relationship(
        back_populates="reviews"
    )


class SocialPost(Base):
    __tablename__ = "social_posts"

    __table_args__ = (
        UniqueConstraint(
            "platform",
            "external_post_id",
            name="uq_social_platform_post",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id"), index=True)
    platform: Mapped[str] = mapped_column(String(50))
    external_post_id: Mapped[str] = mapped_column(String(255))
    post_url: Mapped[str] = mapped_column(Text)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    original_content: Mapped[str | None] = mapped_column(Text, nullable=True)
    thumbnail_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    creator_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    publication_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    engagement_metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    source_type: Mapped[str] = mapped_column(String(50), default="unclear")
    product_match_confidence: Mapped[float] = mapped_column(Float)
    sentiment: Mapped[str | None] = mapped_column(String(50), nullable=True)
    sentiment_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    collection_status: Mapped[str] = mapped_column(String(50), default="discovered_only")
    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )


class SocialComment(Base):
    __tablename__ = "social_comments"

    __table_args__ = (
        UniqueConstraint(
            "post_id",
            "external_comment_id",
            name="uq_social_post_comment",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    post_id: Mapped[int] = mapped_column(ForeignKey("social_posts.id"), index=True)
    external_comment_id: Mapped[str] = mapped_column(String(255))
    original_content: Mapped[str] = mapped_column(Text)
    creator_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    publication_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    sentiment: Mapped[str | None] = mapped_column(String(50), nullable=True)
    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
