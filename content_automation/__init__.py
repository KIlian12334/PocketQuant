"""Isolated PocketQuant social-content automation.

This package is deployed in its own Google Cloud project.  It imports the
deterministic backtest engine as a library, but never imports the Streamlit
frontend, authentication, billing, Stripe, or production persistence code.
"""

__all__ = []
