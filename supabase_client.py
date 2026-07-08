import os
from flask import Flask
from supabase import create_client, Client
from supabase.client import ClientOptions

app = Flask(__name__)

url: str = os.environ.get("SUPABASE_URL")
key: str = os.environ.get("SUPABASE_KEY")

supabase: Client = create_client(
    url,
    key,
    options=ClientOptions(
        postgrest_client_timeout=10,
        storage_client_timeout=10,
        schema="public",
    )
)

@app.route('/browse-products') # method is post?
def index():
    response = supabase.table('products').select("*").execute()
    products = response.data

    html = '<h1>Products</h1><ul>'
    for product in products:
        html += f'<li>{product["product_name"]}</li>'
    html += '</ul>'

    return html



if __name__ == '__main__':
    app.run(debug=True)