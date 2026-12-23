"""Pydantic schemas for products and listings."""

from pydantic import BaseModel

class ProductCreate(BaseModel):
    brand: str
    product_name: str