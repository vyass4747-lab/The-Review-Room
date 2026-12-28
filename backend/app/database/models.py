from datetime import date, datetime

from sqlalchemy import (
    String,
    Text,
    Float,
    Boolean,
    Date,
    DateTime,
    ForeignKey,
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

    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    product: Mapped["Product"] = relationship(
        back_populates="reviews"
    )
