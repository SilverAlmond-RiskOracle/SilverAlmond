"""
logging_config.py — Structured JSON logging for Silver Almond.

Configures structlog for machine-parseable JSON output in production
and human-readable coloured output in development.

Usage:
    import logging_config  # auto-configures on import
    import structlog
    logger = structlog.get_logger(__name__)
    logger.info("scoring wallet", wallet="0xABC...", venue="aave_v3")

Set SILVER_ALMOND_LOG_FORMAT=json for production JSON output.
Default is "console" (coloured, human-readable).
"""

import logging
import os
import sys

import structlog

_LOG_FORMAT = os.getenv("SILVER_ALMOND_LOG_FORMAT", "console")  # "json" or "console"
_LOG_LEVEL = os.getenv("SILVER_ALMOND_LOG_LEVEL", "INFO").upper()


def setup_logging() -> None:
    """Configure structlog + stdlib logging for the entire application."""
    shared_processors: list = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    renderer: structlog.types.Processor
    if _LOG_FORMAT == "json":
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer()

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, _LOG_LEVEL, logging.INFO))

    # Quiet noisy third-party loggers
    for noisy in ("httpx", "httpcore", "uvicorn.access", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# Auto-configure on import
setup_logging()
