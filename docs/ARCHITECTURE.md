# Architecture

User -> React -> FastAPI -> workflow/services -> discovery -> matching -> source connectors -> preprocessing -> ML/NLP -> insights -> PostgreSQL.

Keep deterministic services separate from LLM-powered agent decisions.
