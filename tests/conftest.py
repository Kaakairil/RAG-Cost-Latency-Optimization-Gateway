"""Test-session bootstrap.

`gateway.config.settings` is built at import time and fails fast when
SUPABASE_DB_URL is missing. Unit tests never open a connection, so a fresh
clone (or CI) with no `.env` gets a placeholder URL here — set only when
neither the environment nor `.env` provides one, so local integration runs
keep using the real database.
"""

import os

from dotenv import dotenv_values

if not os.environ.get("SUPABASE_DB_URL") and not dotenv_values(".env").get("SUPABASE_DB_URL"):
    os.environ["SUPABASE_DB_URL"] = "postgresql+psycopg://test:test@localhost:5432/test"
