"""
Structured console logger for the AI Customer Support Agent.
"""

import sys
import io

# Ensure UTF-8 output encoding on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from rich.console import Console
from rich.theme import Theme

custom_theme = Theme({
    "info": "cyan",
    "warning": "yellow",
    "error": "bold red",
    "success": "bold green",
    "highlight": "bold magenta"
})

console = Console(theme=custom_theme, force_terminal=True, legacy_windows=False)

def log_info(msg: str):
    console.print(f"[info][INFO][/info] {msg}")

def log_success(msg: str):
    console.print(f"[success][SUCCESS][/success] {msg}")

def log_warning(msg: str):
    console.print(f"[warning][WARNING][/warning] {msg}")

def log_error(msg: str):
    console.print(f"[error][ERROR][/error] {msg}")

def log_step(step_name: str, details: str = ""):
    console.print(f"\n[bold blue]=== {step_name} ===[/bold blue] {details}")

