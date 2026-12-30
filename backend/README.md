# Backend

Python + FastAPI. Configure `.env`, install `requirements.txt`, and run the application. Not every service needs to be an AI agent.

## Windows startup

Run from the repository root:

```powershell
cd backend
python run.py
```

Or use:

```powershell
.\backend\start_backend.bat
```

`run.py` configures Windows' Proactor event-loop policy before
Uvicorn starts. This is required for Playwright subprocess creation
on supported Windows Python versions.

Reload mode is intentionally disabled because Uvicorn's reloader
uses child-process and event-loop behavior that is incompatible with
this Playwright startup guarantee. For development, use `python run.py`
and restart the process after code changes. If reload is needed, test
it separately and do not use it as the supported Windows startup path.
