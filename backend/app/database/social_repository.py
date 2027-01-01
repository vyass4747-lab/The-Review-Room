from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from app.database.connection import SessionLocal
from app.database.models import Product, SocialPost


def save_social_posts(brand, product_name, posts):
    if not posts:
        return 0

    saved = 0
    brand_key = " ".join(str(brand).strip().casefold().split())
    product_key = " ".join(str(product_name).strip().casefold().split())

    with SessionLocal.begin() as session:
        product_statement = (
            insert(Product)
            .values(
                brand=brand,
                product_name=product_name,
                brand_key=brand_key,
                product_key=product_key,
            )
            .on_conflict_do_nothing(constraint="uq_product_identity")
            .returning(Product.id)
        )
        product_id = session.execute(product_statement).scalar_one_or_none()
        if product_id is None:
            product_id = session.execute(
                select(Product.id).where(
                    Product.brand_key == brand_key,
                    Product.product_key == product_key,
                )
            ).scalar_one()

        for post in posts:
            statement = (
                insert(SocialPost)
                .values(
                    product_id=product_id,
                    platform=post["platform"],
                    external_post_id=post["external_post_id"],
                    post_url=post["post_url"],
                    title=post.get("title"),
                    original_content=post.get("content"),
                    thumbnail_url=post.get("thumbnail_url"),
                    creator_name=post.get("creator_name"),
                    publication_date=post.get("publication_date"),
                    engagement_metrics=post.get("engagement_metrics") or {},
                    source_type=post.get("source_type") or "unclear",
                    product_match_confidence=post.get("product_match_confidence", 0.0),
                    sentiment=post.get("sentiment"),
                    sentiment_confidence=post.get("sentiment_confidence"),
                    collection_status=post.get("collection_status", "discovered_only"),
                )
                .on_conflict_do_nothing(
                    constraint="uq_social_platform_post",
                )
            )
            saved += int(bool(session.execute(statement).rowcount))

    return saved
