"""
Logfire setup, shared by the Streamlit app and the scripts.

Traces are sent to Logfire only if LOGFIRE_TOKEN is set in .env,
so the project still runs for someone who has no Logfire account.
"""

import logfire
from dotenv import load_dotenv

SERVICE_NAME = "nba-rag-sql-assistant"
_configured = False # Streamlit would run MistralChat.py every time a new question is asked. 
# _configured is therefore used to prevent Logfire from being reconfigured with each question.


def setup_logfire() -> None:
    """Configure Logfire once (Streamlit re-runs the script at every interaction)."""
    global _configured
    if _configured:
        return
    load_dotenv()  # makes LOGFIRE_TOKEN available to logfire.configure()
    logfire.configure(
        service_name=SERVICE_NAME,
        send_to_logfire="if-token-present",
        console=False,  # keep the terminal readable, traces are viewed on the website
    )
    _configured = True
