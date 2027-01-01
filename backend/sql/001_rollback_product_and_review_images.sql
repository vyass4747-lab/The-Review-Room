-- Reversible rollback for 001_add_product_and_review_images.sql.

ALTER TABLE reviews
    DROP COLUMN IF EXISTS review_images;

ALTER TABLE products
    DROP COLUMN IF EXISTS image_status,
    DROP COLUMN IF EXISTS image_source,
    DROP COLUMN IF EXISTS image_url;
