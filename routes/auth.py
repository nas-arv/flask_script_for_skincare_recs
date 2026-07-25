from flask import Blueprint, request, jsonify
from config import supabase
import bcrypt

auth_bp = Blueprint('auth', __name__)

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

        existing_user = supabase.table('users').select("*").eq('username', username).execute()
        if len(existing_user.data) > 0:
            return jsonify({"status": "error", "message": "Username already exists"})

        existing_email = supabase.table('users').select("*").eq('email', email).execute()
        if len(existing_email.data) > 0:
            return jsonify({"status": "error", "message": "Email already exists"})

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