-- Safe, additive migration: add official product image fields and customer-uploaded review image storage.
-- PostgreSQL compatible. Does not modify or drop any existing review data.

ALTER TABLE products
    ADD COLUMN IF NOT EXISTS image_url TEXT NULL,
    ADD COLUMN IF NOT EXISTS image_source VARCHAR(255) NULL,
    ADD COLUMN IF NOT EXISTS image_status VARCHAR(50) NULL;

ALTER TABLE reviews
    ADD COLUMN IF NOT EXISTS review_images JSON NULL;
