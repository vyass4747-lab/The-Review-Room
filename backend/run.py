import asyncio
import os
import sys

import uvicorn


def configure_windows_event_loop():
    if sys.platform != "win32":
        return

    if hasattr(asyncio, "WindowsProactorEventLoopPolicy"):
        asyncio.set_event_loop_policy(
            asyncio.WindowsProactorEventLoopPolicy()
        )


def main():
    configure_windows_event_loop()

    host = os.getenv("BACKEND_HOST", "127.0.0.1")
    port = int(os.getenv("BACKEND_PORT", "8000"))

    async def serve():
        config = uvicorn.Config(
            "app.main:app",
            host=host,
            port=port,
            reload=False,
            log_level=os.getenv("UVICORN_LOG_LEVEL", "info"),
        )

        await uvicorn.Server(config).serve()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
