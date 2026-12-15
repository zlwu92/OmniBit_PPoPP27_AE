import sys
import time
from typing import Optional

class Logger:
    LEVELS = {"DEBUG":0, "INFO":1, "WARN":2, "ERROR":3}
    def __init__(self, level: str = "INFO"):
        self.level = level

    def _emit(self, level: str, msg: str):
        if Logger.LEVELS[level] >= Logger.LEVELS.get(self.level, 1):
            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            out = sys.stderr if level in ("ERROR",) else sys.stdout
            print(f"[{ts}] [{level}] {msg}", file=out)

    def debug(self, msg: str):
        self._emit("DEBUG", msg)
    def info(self, msg: str):
        self._emit("INFO", msg)
    def warn(self, msg: str):
        self._emit("WARN", msg)
    def error(self, msg: str):
        self._emit("ERROR", msg)

# module-level default logger instance
default_logger = Logger("INFO")
default_logger = Logger("DEBUG")  # set default to DEBUG for development


COLOR_CODES = {
    "green": "\033[92m",
    "yellow": "\033[93m",
    "red": "\033[91m",
    "blue": "\033[94m",
    "reset": "\033[0m",
}


def colorize(msg: str, tone: str) -> str:
    """
    Wrap message with ANSI color codes for CLI output. Unknown tones return msg unchanged.
    """
    code = COLOR_CODES.get(tone)
    reset = COLOR_CODES.get("reset", "")
    if not code:
        return msg
    return f"{code}{msg}{reset}"
