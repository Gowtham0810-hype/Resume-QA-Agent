import logging
import sys
from datetime import datetime
from collections import deque
from typing import List

# In-memory buffer to store recent log events for UI display
LOG_BUFFER = deque(maxlen=60)


class UILogHandler(logging.Handler):
    """Captures log records into an in-memory buffer for real-time UI inspection."""
    def emit(self, record):
        try:
            msg = self.format(record)
            LOG_BUFFER.append(msg)
        except Exception:
            pass


# Configure logger
logger = logging.getLogger("PDF_RAG")
logger.setLevel(logging.INFO)

# Formatter with clear timestamps
formatter = logging.Formatter(
    fmt="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)

# Console handler
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

# UI handler
ui_handler = UILogHandler()
ui_handler.setFormatter(formatter)
logger.addHandler(ui_handler)


def get_recent_logs() -> str:
    """Returns recent log lines as a formatted string."""
    if not LOG_BUFFER:
        return "No activity yet. Ready for queries."
    return "\n".join(LOG_BUFFER)


def log_event(message: str, level: str = "info") -> None:
    """Convenience helper to log an event."""
    if level == "warning":
        logger.warning(message)
    elif level == "error":
        logger.error(message)
    else:
        logger.info(message)
