# """FastAPI entry point. TODO: create app, register routers, add health check."""


from fastapi import FastAPI
from app.review_dashboard import (
    router as review_dashboard_router,
)

app = FastAPI()
app.include_router(review_dashboard_router)

@app.get("/health")
def health():
    return {"status": "ok"}

from fastapi.middleware.cors import CORSMiddleware


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

