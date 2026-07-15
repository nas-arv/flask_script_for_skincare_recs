import os
from flask import Blueprint, request, jsonify
from supabase import create_client, Client
import bcrypt

auth_bp = Blueprint('auth', __name__)

# make supabase client for product sourcing
supabase: Client = create_client(
    os.environ.get("SUPABASE_URL"),
    os.environ.get("SUPABASE_KEY")
)

@auth_bp.route('/products', methods=['GET'])
def get_products():
    try:
        # for dynamic pagination inputs from android calls
        page = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 20))

        # set index boundaries bc of supabase's inclusive index limits
        start_row = (page - 1) * per_page
        end_row = start_row + per_page - 1

        response = (
            supabase.table('products')
            .select("*")
            .range(start_row, end_row) # put the row limits
            .execute()
        )

        products_to_browse = response.data

        print(f"Fetched {len(products_to_browse)} products from supabase")

        return jsonify({
            "status": "success",
            "page": page,
            "products": products_to_browse
        })

    except Exception as e:
        print(f"SUPABASE FETCH ERROR: {str(e)}")
        return jsonify({"status": "error", "message": str(e)})

@auth_bp.route('/login', methods=['POST'])
def login():
    try:
        data = request.get_json()
        email = data.get('email')
        password = data.get('password')

        if not email or not password:
            return jsonify({
                "status": "error",
                "message": "Email and password are required"
            })

        response = (
            supabase.table('users')
            .select("*")
            .eq('email', email)
            .execute()
        )

        user_records = response.data

        if not user_records:
            return jsonify({
                "status": "error",
                "message": "Invalid email or password"
            })

        user = user_records[0]

        stored_hash = user.get('password')
        password_bytes = password.encode('utf-8')
        hash_bytes = stored_hash.encode('utf-8')

        if bcrypt.checkpw(password_bytes, hash_bytes):
            print(f">>>User logged in securely: {email}")
            return jsonify({
                "status": "success",
                "message": "Login successful",
                "user": {
                    "id": user.get('id'),
                    "email": user.get('email'),
                    "username": user.get('username')
                }
            }), 200

    except Exception as e:
        print(f"LOGIN ERROR: {str(e)}")
        return jsonify({"status": "error", "message": str(e)})

@auth_bp.route('/register', methods=['POST'])
def register():
    try:
        data = request.get_json()
        email = data.get('email')
        username = data.get('username')
        password = data.get('password')

        if not email or not password or not username:
            return jsonify({
                "status": "error",
                "message": "Required fields are missing"
            })

        salt = bcrypt.gensalt(rounds=12)
        hashed_password = bcrypt.hashpw(password.encode('utf-8'), salt)
        hashed_password_str = hashed_password.decode('utf-8')

        new_user = {
            "email": email,
            "username": username,
            "password": hashed_password_str
        }

        response = supabase.table('users').insert(new_user).execute()

        return jsonify({
            "status": "success",
            "message": "User registered successfully",
            "user": response.data[0]
        })

    except Exception as e:
        print(f"REGISTRATION ERROR: {str(e)}")
        return jsonify({"status": "error", "message": str(e)})