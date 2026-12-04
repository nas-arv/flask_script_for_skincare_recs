import pandas as pd
import torch
from flask import request, jsonify, Blueprint
import joblib
import numpy as np
from models.model_classes_corrected_quantum import QuantumDCNAutoInt_v2, device
from dotenv import load_dotenv
from config import supabase
import os

load_dotenv()

# todo: make sure the recs work, also: transfer connection with db here - done for android, semi-pending for recommendations
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "data", "best_model.pth")
ENCODERS_PATH = os.path.join(BASE_DIR, "data", "label_encoders.joblib")
SCALER_PATH = os.path.join(BASE_DIR, "data", "scaler.joblib")

rec_bp = Blueprint('recommendations', __name__)

sparse_features = ['skin_tone', 'skin_type', 'product_name', 'brand_name', 'highlights', 'secondary_category', 'tertiary_category']
dense_features = ['total_feedback_count', 'total_neg_feedback_count', 'total_pos_feedback_count',
                  'price_usd', 'loves_count', 'reviews', 'size']

encoders = joblib.load(ENCODERS_PATH)
scaler = joblib.load(SCALER_PATH)

user_features = ['skin_tone', 'skin_type']
allowed = {feat: set(encoders[feat].classes_) - {'__unknown__'} for feat in user_features}

# taken manually from colab
sparse_feature_sizes = [15, 6, 1837, 130, 1337, 11, 25]

model = QuantumDCNAutoInt_v2(vocab_sizes=sparse_feature_sizes,
                             num_dense=7,
                             embedding_dim=32,
                             num_heads=2,
                             dropout=0.1,
                             moe_experts=4).to(device)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)
model.eval()

# function for translating
def transform_for_inference(df):
    for feat, le in encoders.items():
        if feat in df.columns:
            # encode sparse
            df[feat] = df[feat].apply(lambda x: le.transform([x])[0]
                                      if x in le.classes_
                                      else le.transform(['__unknown__'])[0])
    # scale dense
    count_columns = ['total_feedback_count', 'total_neg_feedback_count', 'total_pos_feedback_count', 'loves_count', 'reviews']
    df[count_columns] = np.log1p(df[count_columns].clip(lower=0))
    df[dense_features] = scaler.transform(df[dense_features])
    return df

def prepare_inputs(df):
    sparse_data = df[sparse_features].values.astype(np.int64)
    sparse_tensor = torch.tensor(sparse_data, dtype=torch.long).to(device)

    dense_data = df[dense_features].values.astype(np.float32)
    dense_tensor = torch.tensor(dense_data, dtype=torch.float32).to(device)

    return sparse_tensor, dense_tensor

@rec_bp.route('/recommend', methods=['POST'])
def recommend():
    try:
        print("Request received")

        # todo: replace the below with the above?
        auth_header = request.headers.get("Authorization")
        if not auth_header:
            print("Error: Missing token")
            return jsonify({"status": "error", "message": "Missing token"}), 401

        token = auth_header.split(" ")[1]
        print(token)

        response = supabase.auth.get_user(jwt=token)
        user_id = response.user.id
        supabase.postgrest.auth(token)

        user_data = request.get_json(silent=True)  # data will be given from android app | user_data json will be new column to public.profiles
        print(f"Data from Android: {user_data}")

        if not isinstance(user_data, dict):
            return jsonify({"status": "error", "message": "A JSON body is required"}), 400
        for feat in user_features:
            if user_data.get(feat) not in allowed[feat]:
                return jsonify({"status": "error", "message": f"{feat} must be one of {sorted(allowed[feat])}"}), 400

        supabase.table('profiles').update({"user_data": user_data}).eq('id', user_id).execute()

        # filter by product type user wants
        requested_type = user_data.get('secondary_category', '')

        # todo: or this, for extra filtering using selected highlights/price
        query = supabase.table("products").select("*")

        if user_data.get('secondary_category'):
            query = query.ilike("secondary_category", f"%{user_data['secondary_category']}%")

        # if user_data.get('highlights'): # del
        #     query = query.ilike("highlights", f"%{user_data['highlights']}%") # del

        if user_data.get('price_usd'):
            query = query.lte("price_usd", float(user_data['price_usd']))

        products_response = query.limit(2000).execute()

        # if no records are found from supabase
        if not products_response.data:
            print(f"No products found in database for category: {requested_type}")
            return jsonify({"status": "error", "message": "No products found for this category"}), 404

        filtered_products = pd.DataFrame(products_response.data)

        print(f"Products found in this category: {len(filtered_products)}") # for debugging

        if filtered_products.empty:
            print("No products found for category:", requested_type)
            return jsonify({"status": "error", "message": "No products found in this category"})

        # to solve the key errors that come from the two csv differences in columns
        temp_df = pd.DataFrame(index=filtered_products.index)
        # for sparse features differences
        for feat in sparse_features:
            if feat in user_features:
                temp_df[feat] = str(user_data[feat])
            else:
                temp_df[feat] = filtered_products[feat].astype(str)

        # for dense features differences
        for feat in dense_features:
            temp_df[feat] = pd.to_numeric(filtered_products[feat], errors='coerce').fillna(0.0)

        # transform data for model
        processed_df = transform_for_inference(temp_df)

        # convert to tensors
        sparse_tensor, dense_tensor = prepare_inputs(processed_df)

        # model prediction
        with torch.no_grad():
            outputs, _ = model(sparse_tensor, dense_tensor)
            probabilities = outputs.cpu().numpy().flatten()

        # rank, format results
        filtered_products['score'] = probabilities
        wanted = str(user_data.get('highlights') or '').lower()

        # instead of highlights filter, to fill in products with the best possible when the products from
        # given category aren't enough
        def concern_match(highlights):
            if not wanted:
                return 0.0
            return 1.0 if wanted in str(highlights).lower() else 0.0

        filtered_products['match'] = filtered_products['highlights'].apply(concern_match)
        filtered_products['final_score'] = 0.6 * filtered_products['score'] + 0.4 * filtered_products['match']
        # let's see how that goes
        top_5 = filtered_products.sort_values(by='final_score', ascending=False).head(5)

        # print scores to take a look
        print("\nTop 5 match scores")
        for _, row in top_5.iterrows():
            print(
                f"Product: {row['product_name']} | Brand: {row['brand_name']} | Price: {float(row['price_usd']):.2f} | Score: {float(row['final_score']):.4f} ({row['final_score'] * 100:.1f}%)")
        print("--------------------------\n")

        results = top_5[['product_name', 'brand_name', 'highlights', 'price_usd']].astype(str).to_dict(orient='records')
        print(results)

        return jsonify({"status": "success", "recommendations": results})

    except Exception as e:
        print("Something is wrong")
        import traceback
        traceback.print_exc() # more debugging :(
        return jsonify({"status": "error", "message": str(e)})

# to get user data from db from previous questionnaires, have it ready for use/update
@rec_bp.route('/recommend', methods=['GET'])
def get_user_preferences():
    try:
        # todo: replace the below with the above?
        auth_header = request.headers.get("Authorization")
        if not auth_header:
            print("Error: Missing token")
            return jsonify({"status": "error", "message": "Missing token"}), 401

        token = auth_header.split(" ")[1]
        print(token)

        response = supabase.auth.get_user(jwt=token)
        user_id = response.user.id
        supabase.postgrest.auth(token)

        if not user_id:
            return jsonify({
                "status": "error",
                "message": "User_id not found"
            })

        # response = db_as(token).table('profiles').select('user_data').eq('id', user_id).limit(1).execute()
        # todo: replace the below with the above?
        response = (
            supabase.table('profiles')
            .select('user_data')
            .eq('id', user_id)
            .limit(1)
            .execute()
        )

        if not response.data:
            return jsonify({
                "status": "error",
                "message": "No user preferences found for this user id"
            }), 404

        user_data = response.data[0].get('user_data')

        return jsonify({
            "status": "success",
            "id": user_id,
            "user_data": user_data
        })

    except Exception as e:
        print("Error with get recommend")
        import traceback
        traceback.print_exc() # more debugging :(
        return jsonify({"status": "error", "message": str(e)}), 500

@rec_bp.route('/recommendationToDB', methods=['POST'])
def recommendations_to_db():
    try:
        print("Request received")

        # todo: replace the below with the above?
        auth_header = request.headers.get("Authorization")
        if not auth_header:
            print("Error: Missing token")
            return jsonify({"status": "error", "message": "Missing token"}), 401

        token = auth_header.split(" ")[1]
        print(token)

        response = supabase.auth.get_user(jwt=token)
        user_id = response.user.id
        supabase.postgrest.auth(token)

        user_recommendations = request.get_json(silent=True)  # data will be given from android app | user_data json will be new column to public.profiles
        if not user_recommendations:
            print("No data received from Android")
            return jsonify({"status": "error", "message": "No recommendation data received"}), 400

        print(f"Data from Android for user {user_id}: {user_recommendations}") # for test, remove later

        # db_as(token).table('recommendation_history').insert({
        #     "user_id": user_id,
        #     "recommendations": user_recommendations
        # })

        # todo: replace the below with the above?
        supabase.table('recommendation_history').insert({
            "user_id": user_id,
            "recommendations": user_recommendations
        }).execute()

        return jsonify({
            "status": "success",
            "message": "Recommendations posted successfully"
        }), 200

    except Exception as e:
        print("Failed to post recommendations to database")
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)})
