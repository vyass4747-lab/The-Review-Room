# """FastAPI entry point. TODO: create app, register routers, add health check."""
# from fastapi import FastAPI

# from schemas.product import ProductCreate


# app = FastAPI(
#     title="ProductPulse AI",
#     description="AI-powered Product Intelligence Platform",
#     version="1.0.0"
# )


# @app.get("/")
# def home():
#     return {
#         "message": "Welcome to ProductPulse AI",
#         "status": "Backend is running"
#     }


# @app.post('/product')
# def Add_product(product:ProductCreate):
#     return {
#         'message':'product recieved successfully',
#         'Brand':product.brand,
#         'product_name':product.product_name
#     }


from fastapi import FastAPI
from app.schemas.product import ProductCreate

app = FastAPI(
    title="ProductPulse AI",
    description="AI-powered Product Intelligence Platform",
    version="1.0.0"
)

@app.post("/products")
def add_product(product: ProductCreate):
    return {
        "message": "Product received successfully",
        "brand": product.brand,
        "product_name": product.product_name
    }

