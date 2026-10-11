import os
import httpx
from dotenv import load_dotenv
from supabase import create_client, Client
from postgrest import SyncPostgrestClient

load_dotenv()

url = os.environ["SUPABASE_URL"]
key = os.environ["SUPABASE_KEY"]

supabase: Client = create_client(url, key)

# auth_client = create_client(url, key)
#
# _http = httpx.Client(timeout=20)

# def db_as(token):
#     return SyncPostgrestClient(
#         f"{url}/rest/v1",
#         headers={
#             "apikey": key,
#             "Authorization": f"Bearer {token}",
#             "Accept": "application/json",
#             "Content-Type": "application/json",
#         },
#         schema="public",
#         http_client=_http
#     )
