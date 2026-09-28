import os
from http.cookiejar import request_port
import jwt
from flask import Blueprint, jsonify, request
import pandas as pd
from config import supabase

products_bp = Blueprint('products', __name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "data", "product_info_edited.csv")
products = pd.read_csv(CSV_PATH)

@products_bp.route('/products', methods=['GET'])
def get_products():
    try:
        # for dynamic pagination inputs from android calls
        page = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 20))
        search_query = request.args.get('search', '').strip()

        user_id = None
        auth_header = request.headers.get("Authorization")
        if auth_header and auth_header.startswith("Bearer "):
            token = auth_header.split(" ")[1]
            try:
                response = supabase.auth.get_user(jwt=token)
                user_id = response.user.id
            except Exception as e:
                print(f"Auth check skipped: {e}")

        # to limit pagination errors
        if page < 1:
            page = 1
        if per_page < 1:
            per_page = 20

        # set index boundaries bc of supabase's inclusive index limits
        start_row = (page - 1) * per_page
        end_row = start_row + per_page - 1

        query = supabase.table('products').select("*")

        if search_query:
            query = query.or_(f"product_name.ilike.%{search_query}%, brand_name.ilike.%{search_query}%")

        response = query.range(start_row, end_row).execute()
        products_to_browse = response.data

        if user_id and products_to_browse:
            product_ids = [p['product_id'] for p in products_to_browse]

            fav_response = (
                supabase.table('user_favorites')
                .select('product_id')
                .eq('user_id', user_id)
                .in_('product_id', product_ids)
                .execute()
            )
            favorites_ids = {fav['product_id'] for fav in fav_response.data}

            for product in products_to_browse:
                product['is_favorite'] = product['id'] in favorites_ids
        else:
            for product in products_to_browse:
                product['is_favorite'] = False

        print(f"Fetched {len(products_to_browse)} products from supabase (User: {user_id or 'Guest'})")

        return jsonify({
            "status": "success",
            "page": page,
            "products": products_to_browse
        })

    except Exception as e:
        print(f"SUPABASE FETCH ERROR: {str(e)}")
        return jsonify({"status": "error", "message": str(e)})

@products_bp.route("/products/<string:product_id>", methods=['GET'])
def get_single_product(product_id):
    try:
        response = (
            supabase.table('products')
            .select("product_name")
            .eq('product_id', product_id)
            .limit(1)
            .execute()
        )

        db_records = response.data
        if not db_records:
            return jsonify({"status": "error", "message": "Product ID was not found in database"})

        target_product_name = db_records[0].get('product_name') # get the product name string

        matched_rows = products[products['product_name'] == target_product_name] # search it in the df

        if matched_rows.empty:
            return jsonify({"status": "error", "message": "Product details were not found"})

        product_details = matched_rows.iloc[0].to_dict() # get the dict for that row content

        product_details['id'] = product_id # to keep the id reference

        return jsonify(product_details) # return complete record to retrofit caller

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@products_bp.route("/products/<product_id>/favorite", methods=['POST', 'DELETE'])
def toggle_favorite(product_id):
    try:
        auth_header = request.headers.get("Authorization")
        if not auth_header:
            print("Error: Missing token")
            return jsonify({"status": "error", "message": "Missing token"}), 401

        token = auth_header.split(" ")[1]

        response = supabase.auth.get_user(jwt=token)
        user_id = response.user.id

        print(user_id, product_id)

        if not user_id:
            return jsonify({
                "status": "error",
                "message": "User_id not found"
            }), 401

        if request.method == 'POST':
            supabase.table('user_favorites').upsert({
                "user_id": user_id,
                "product_id": product_id
            }).execute()

            return jsonify({"status": "success", "is_favorite": True})

        elif request.method == 'DELETE':
            supabase.table('user_favorites').delete().eq('user_id', user_id).eq('product_id', product_id).execute()

            return jsonify({"status": "success", "is_favorite": False})

    except Exception as e:
        print(f"FAVORITE TOGGLE ERROR {str(e)}")
        return jsonify({"status": "error", "message": str(e)}), 500

@products_bp.route('/favorites', methods=['GET'])
def get_favorites():
    try:
        # for dynamic pagination inputs from android calls
        page = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 20))
        search_query = request.args.get('search', '').strip()

        user_id = None
        auth_header = request.headers.get("Authorization")
        if auth_header and auth_header.startswith("Bearer "):
            token = auth_header.split(" ")[1]
            try:
                response = supabase.auth.get_user(jwt=token)
                user_id = response.user.id
            except Exception as e:
                print(f"Auth check skipped: {e}")

        fav_response = (
            supabase.table('user_favorites')
            .select('product_id')
            .eq('user_id', user_id)
            .execute()
        )
        favorite_ids = [fav['product_id'] for fav in fav_response.data] if fav_response.data else []

        if not favorite_ids:
            return jsonify({
                "status": "success",
                "page": page,
                "products": []
            })

        # to limit pagination errors
        if page < 1:
            page = 1
        if per_page < 1:
            per_page = 20

        # set index boundaries bc of supabase's inclusive index limits
        start_row = (page - 1) * per_page
        end_row = start_row + per_page - 1

        query = supabase.table('products').select("*").in_('id', favorite_ids)

        if search_query:
            query = query.or_(f"product_name.ilike.%{search_query}%, brand_name.ilike.%{search_query}%")

        response = query.range(start_row, end_row).execute()
        favorite_products = response.data or []

        for product in favorite_products:
            product['is_favorite'] = True

        print(f"Fetched {len(favorite_products)} favorites from supabase for user: {user_id}")

        return jsonify({
            "status": "success",
            "page": page,
            "products": favorite_products
        })

    except Exception as e:
        print(f"SUPABASE FETCH ERROR: {str(e)}")
        return jsonify({"status": "error", "message": str(e)})