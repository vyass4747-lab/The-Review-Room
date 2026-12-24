"""Pydantic schemas for products and listings."""

from pydantic import BaseModel

class ProductCreate(BaseModel):
    brand: str(min_length=1)
    product_name: str(min_length=1)