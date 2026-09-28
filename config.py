import os

import httpx
from dotenv import load_dotenv
from supabase import create_client, ClientOptions
from postgrest import SyncPostgrestClient

# CHANGE 2026-09-26 (fix 5): load .env here as well, so this module works even when it is imported
# before app.py has called load_dotenv() (recommendations.py imports config before its own load_dotenv()).
load_dotenv()

# CHANGE 2026-09-26 (fix 5): os.environ[...] instead of os.environ.get(...), so a missing .env fails at
# startup with a clear KeyError instead of a confusing error from create_client.
# was: url = os.environ.get("SUPABASE_URL") / key = os.environ.get("SUPABASE_KEY")
url = os.environ["SUPABASE_URL"]
key = os.environ["SUPABASE_KEY"]

# Shared anonymous client. Use it ONLY for token checks (supabase.auth.get_user) and public reads.
# CHANGE 2026-09-26 (fix 5): auto_refresh_token/persist_session are off so this client never keeps a
# user session. was: supabase = create_client(url, key)
supabase = create_client(
    url, key,
    options=ClientOptions(auto_refresh_token=False, persist_session=False),
)

# CHANGE 2026-09-26 (fix 5): a separate client used only by /login and /register (routes/auth.py).
# Signing in on the shared client fires a SIGNED_IN event that rewrites the shared client's
# Authorization header to the signed-in user's token, so every later request on the shared client
# would silently run as the last person who logged in. To revert: delete this and use `supabase`
# again in routes/auth.py.
auth_client = create_client(
    url, key,
    options=ClientOptions(auto_refresh_token=False, persist_session=False),
)

# CHANGE 2026-09-26 (fix 5): one pooled HTTP session shared by every per-request PostgREST client below.
# Creating an httpx.Client costs ~230 ms (TLS setup), so it is created once; httpx.Client is thread-safe.
_http = httpx.Client(timeout=20)


def db_as(token: str) -> SyncPostgrestClient:
    """A PostgREST client that acts as the given user for a single request.

    CHANGE 2026-09-26 (fix 5): replaces `supabase.postgrest.auth(token)`, which wrote the token into the
    header dict of the ONE shared client. With Flask's threaded server that raced between concurrent
    users, and the last token lingered for the routes that never call auth() (routes/products.py).
    Building this client costs ~0.01 ms because the HTTP session is shared.

    Usage in a route:  db = db_as(token); db.from_('profiles').update(...).eq('id', user_id).execute()
    """
    return SyncPostgrestClient(
        f"{url}/rest/v1",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "apikey": key,
            "Authorization": f"Bearer {token}",
        },
        schema="public",
        http_client=_http,
    )
