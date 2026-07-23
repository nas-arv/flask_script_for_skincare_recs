from flask import Flask
from dotenv import load_dotenv

load_dotenv()

from routes.auth import auth_bp
from routes.recommendations import rec_bp
from routes.products import products_bp

app = Flask(__name__)

# register blueprints
app.register_blueprint(auth_bp)
app.register_blueprint(rec_bp)
app.register_blueprint(products_bp)

@app.route('/')
def home():
    return "Backend is running"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)