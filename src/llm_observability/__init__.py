import logging

import uvicorn

from llm_observability.config import Settings


def main() -> None:
    settings = Settings()
    logging.basicConfig(
        level=getattr(logging, settings.server.log_level.upper(), logging.INFO),
        format="%(message)s",
    )
    uvicorn.run(
        "llm_observability.proxy.app:app",
        host=settings.server.host,
        port=settings.server.port,
        log_level=settings.server.log_level,
    )
