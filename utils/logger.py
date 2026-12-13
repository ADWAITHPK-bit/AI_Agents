import logging
from pathlib import Path

# Define the log directory
LOG_DIR = Path("logs")
# Create the log directory if it does not exist
LOG_DIR.mkdir(parents=True, exist_ok=True)

def get_logger(name):
    # Create or retrieve a named logger
    logger = logging.getLogger(name)

    # Set the minimum logging level
    logger.setLevel(logging.INFO)

    # Prevent duplicate log handlers
    if logger.handlers:
        return logger

    # Define the log message format
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    # Create a handler for terminal output
    console_handler = logging.StreamHandler()

    # Apply formatting to terminal output
    console_handler.setFormatter(formatter)

    # Create a handler for storing logs in a file
    file_handler = logging.FileHandler(
        LOG_DIR / "agent.log",
        encoding="utf-8"
    )

    # Apply formatting to the log file
    file_handler.setFormatter(formatter)

    # Register both handlers
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    # Prevent duplicate messages from parent loggers
    logger.propagate = False

    return logger