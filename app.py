from flask import Flask, request, jsonify
from dotenv import load_dotenv
import os
import hmac
from functools import wraps

load_dotenv()

from routes.auth import auth_bp
from routes.recommendations import rec_bp
from routes.products import products_bp

app = Flask(__name__)

# for security reasons
API_KEY = os.environ.get("APP_API_KEY", "")

def require_api_key(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        provided = request.headers.get("X-API-Key", "")
        if not API_KEY or not provided or not hmac.compare_digest(provided, API_KEY):
            return jsonify({"error": "Unauthorized"}), 401
        return fn(*args, **kwargs)
    return wrapper

# register blueprints
app.register_blueprint(auth_bp)
app.register_blueprint(rec_bp)
app.register_blueprint(products_bp)

@app.route('/')
@require_api_key
def home():
    return "Backend is running"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)