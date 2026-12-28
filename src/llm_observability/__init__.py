import uvicorn

from llm_observability.config import Settings


def main() -> None:
    settings = Settings()
    uvicorn.run(
        "llm_observability.proxy:app",
        host=settings.host,
        port=settings.port,
    )
