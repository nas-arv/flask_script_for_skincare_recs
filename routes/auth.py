from flask import Blueprint, request, jsonify
from supabase import AuthApiError
from config import supabase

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
            }), 400

        response = supabase.auth.sign_in_with_password( #auth_client?
            {
                "email": email,
                "password": password,
            }
        )

        # print(response.session) # delete later, keep only for testing

        if response.user is None:
            return jsonify({
                "status": "error",
                "message": "Invalid email or password"
            }), 400

        print(f">>>User logged in securely: {email}")
        return jsonify({
            "status": "success",
            "message": "Login successful",
            "user": {
                "id": response.user.id,
                "email": response.user.email,
                "jwt": response.session.access_token,
            }
        })

    except Exception as e:
        print(f"LOGIN ERROR: {str(e)}")
        return jsonify({"status": "error", "message": str(e)}), 500

@auth_bp.route('/register', methods=['POST'])
def register():
    try:
        data = request.get_json(silent=True) or {}
        email = data.get('email')
        username = data.get('username')
        password = data.get('password')

        if not email or not password or not username:
            return jsonify({
                "status": "error",
                "message": "Required fields are missing"
            }), 400

        response = supabase.auth.sign_up({
            "email": email,
            "password": password,
            "options": {
                "data": {
                    "username": username
                }
            }
        })

        if response.user is None:
            return jsonify({
                "status": "error",
                "message": "Registration failed - please check the credentials"
            }), 400

        supabase.table("profiles").upsert({
            "id": response.user.id,
            "username": username
        }).execute()

        return jsonify({
            "status": "success",
            "message": "User registered successfully",
            "user": {
                "id": response.user.id,
                "email": response.user.email
            }
        })

    except Exception as e:
        print(f"REGISTRATION ERROR: {str(e)}")
        return jsonify({"status": "error", "message": str(e)}), 500

# for authenticating in the recs, perhaps for future use
def authenticate():
    header = request.headers.get('Authorization', "")
    token = header.split(" ")[1] if header.startswith("Bearer ") else ""
    if not token:
        return None, None, (jsonify({"status": "error", "message": "Missing token"}), 401)

    try:
        user = supabase.auth.get_user(jwt=token)
    except AuthApiError:
        user = None

    if user is None:
        return None,None, (jsonify({"status": "error", "message": "Invalid or expired token"}), 401)

    return user.id, token, None