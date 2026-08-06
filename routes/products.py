import os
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

        # response = (
        #     supabase.table('products')
        #     .select("*")
        #     .range(start_row, end_row) # put the row limits
        #     .execute()
        # )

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

@products_bp.route("/products/<string:product_id>", methods=['GET'])
def get_single_product(product_id):
    try:
        response = (
            supabase.table('products')
            .select("product_name")
            .eq('id', product_id)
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