import pandas as pd
import torch
from flask import Flask, request, jsonify
import joblib
import numpy as np
from models.model_classes_quantum_DCN import QuantumDCNAutoInt_v2, device
from dotenv import load_dotenv
from supabase import create_client, Client
import os
import bcrypt

load_dotenv()

# todo: make sure the recs work, also: transfer connection with db here

app = Flask(__name__)

# make supabase client for product sourcing
supabase: Client = create_client(
    os.environ.get("SUPABASE_URL"),
    os.environ.get("SUPABASE_KEY")
)

# taken manually from colab
# sparse_feature_sizes = [15, 5, 1845, 129, 1340, 10, 24] # the ones for sdcnv3
sparse_feature_sizes = [15, 6, 1837, 130, 1337, 11, 25] # it had crisis idk, for quantum dcn

model = QuantumDCNAutoInt_v2(vocab_sizes=sparse_feature_sizes,
                             num_dense=7,
                             embedding_dim=36,
                             num_heads=6,
                             dropout=0.1,
                             moe_experts=3).to(device)

model.load_state_dict(
    torch.load('data/best_model.pth', map_location=device)
)
model.eval()

encoders = joblib.load('data/label_encoders.joblib')
scaler = joblib.load('data/scaler.joblib')

sparse_features = ['skin_tone', 'skin_type', 'product_name', 'brand_name', 'highlights', 'secondary_category', 'tertiary_category']
dense_features = ['total_feedback_count', 'total_neg_feedback_count', 'total_pos_feedback_count', 'price_usd', 'loves_count', 'reviews', 'size']

products = pd.read_csv("data/product_info_edited.csv")

# function for translating
def transform_for_inference(df):
    for feat, le in encoders.items():
        if feat in df.columns:
            # encode sparse
            df[feat] = df[feat].apply(lambda x: le.transform([x])[0]
                                      if x in le.classes_
                                      else le.transform(['__unknown__'])[0])
            # df[feat] = df[feat].astype(int)
    # scale dense
    df[dense_features] = scaler.transform(df[dense_features])
    return df

def prepare_inputs(df):
    sparse_data = df[sparse_features].values.astype(np.int64)
    sparse_tensor = torch.tensor(sparse_data, dtype=torch.long).to(device)

    dense_data = df[dense_features].values.astype(np.float32)
    dense_tensor = torch.tensor(dense_data, dtype=torch.float32).to(device)

    return sparse_tensor, dense_tensor

@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        print("Request received")
        user_data = request.json  # data will be given from android app
        print(f"Data from Android: {user_data}")

        # filter by product type user wants
        requested_type = user_data.get('secondary_category', '')
        filtered_products = products[products['secondary_category'].str.contains(
            requested_type, case=False, na=False
        )].copy()

        print(f"Products found in this category: {len(filtered_products)}") # for debugging

        if filtered_products.empty:
            print("No products found for category:", requested_type)
            return jsonify({"status": "error", "message": "No products found in this category"})

        # add user answers to rows
        # put other columns that are user decided
        for feat in ['skin_tone', 'skin_type', 'secondary_category', 'highlights', 'price_usd']:
            filtered_products[feat] = user_data[feat]

        # to solve the key errors that come from the two csv differences in columns
        temp_df = pd.DataFrame(index=filtered_products.index)
        # for sparse features differences
        for feat in sparse_features:
            if feat in filtered_products.columns:
                temp_df[feat] = filtered_products[feat].astype(str)
            else:
                temp_df[feat] = 'missing'

        # for dense features differences
        for feat in dense_features:
            if feat in filtered_products.columns:
                temp_df[feat] = pd.to_numeric(filtered_products[feat], errors='coerce').fillna(0.0)
            else:
                temp_df[feat] = 0.0

        # transform data for model
        processed_df = transform_for_inference(temp_df)

        # convert to tensors
        sparse_tensor, dense_tensor = prepare_inputs(processed_df)

        # model prediction
        with torch.no_grad():
            logits, _ = model(sparse_tensor, dense_tensor)
            probabilities = torch.sigmoid(logits).cpu().numpy()

        # rank, format results
        filtered_products['score'] = probabilities

        top_5 = filtered_products.sort_values(by='score', ascending=False).head(5)
        results = top_5[['product_name', 'brand_name', 'highlights']].astype(str).to_dict(orient='records')
        print(results)

        return jsonify({"status": "success", "recommendations": results})

    except Exception as e:
        print("Something is wrong")
        import traceback
        traceback.print_exc() # more debugging :(

        return jsonify({"status": "error", "message": str(e)})

@app.route('/products', methods=['GET'])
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

@app.route('/login', methods=['POST'])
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

@app.route('/register', methods=['POST'])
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

# start server on local IP
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True) # listen to all devices in the network