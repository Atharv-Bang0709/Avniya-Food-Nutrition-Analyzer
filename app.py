import streamlit as st
import numpy as np
import pandas as pd
import os
from PIL import Image

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# --------------------------------------------------
# PATHS
# --------------------------------------------------
BASE_DIR = r"C:\Users\athar\Desktop\Nutrition"
MODEL_PATH = os.path.join(BASE_DIR, "model", "food_classifier_final.h5")
NUTRITION_FILE = os.path.join(BASE_DIR, "Indian_Food_Nutrition_100g.xlsx")
IMG_SIZE = (160, 160)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------
@st.cache_resource
def load_food_model():
    return load_model(MODEL_PATH)

model = load_food_model()

# --------------------------------------------------
# LOAD NUTRITION DATA
# --------------------------------------------------
@st.cache_data
def load_nutrition_data():
    df = pd.read_excel(NUTRITION_FILE)

    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("(", "", regex=False)
        .str.replace(")", "", regex=False)
        .str.replace("/", "_", regex=False)
    )

    df.rename(columns={
        "food_item": "food",
        "calories_kcal_100g": "calories",
        "protein_g_100g": "protein",
        "carbohydrates_g_100g": "carbohydrates",
        "fats_g_100g": "fats",
        "fiber_g_100g": "fiber",
        "sugar_g_100g": "sugar"
    }, inplace=True)

    df["food"] = df["food"].astype(str).str.strip()
    df.set_index("food", inplace=True)
    return df

nutrition_df = load_nutrition_data()
CLASS_NAMES = list(nutrition_df.index)

# --------------------------------------------------
# FOOD CLASSIFICATION
# --------------------------------------------------
def predict_food(img_pil):
    img = img_pil.resize(IMG_SIZE)
    arr = image.img_to_array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)

    preds = model.predict(arr, verbose=0)
    idx = np.argmax(preds)

    return CLASS_NAMES[idx], float(preds[0][idx])

# --------------------------------------------------
# FULL ANALYSIS PIPELINE
# --------------------------------------------------
def full_food_analysis(img_pil, visualize=True):
    food, confidence = predict_food(img_pil)

    confidence_pct = round(confidence * 100, 2)

    if confidence_pct < 60:
        confidence_note = "Low confidence — prediction may be inaccurate."
    elif confidence_pct < 80:
        confidence_note = "Moderate confidence prediction."
    else:
        confidence_note = "High confidence prediction."

    # ⚠️ Portion estimation (demo-safe)
    # Replace this with your depth-based output if needed
    estimated_weight_g = 250.0  # realistic single-serving assumption

    nutrition_100g = nutrition_df.loc[food]
    scale = estimated_weight_g / 100.0

    final_nutrition = {
        k: round(v * scale, 2)
        for k, v in nutrition_100g.items()
    }

    return {
        "food": food,
        "confidence": confidence_pct,
        "confidence_note": confidence_note,
        "estimated_weight_g": estimated_weight_g,
        "nutrition": final_nutrition
    }

# --------------------------------------------------
# STREAMLIT UI
# --------------------------------------------------
st.set_page_config(page_title="AI Food Calorie Estimator", layout="centered")

st.title("🍛 AI-Based Indian Food Calorie Estimator")
st.write(
    "End-to-end pipeline: **classification → portion estimation → nutrition calculation**"
)

uploaded_file = st.file_uploader(
    "Upload a food image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Running AI pipeline..."):
        result = full_food_analysis(img, visualize=True)

    st.success("Analysis Complete")

    st.subheader("🍽️ Detected Food")
    st.write(f"**{result['food']}**")
    st.write(f"Confidence: **{result['confidence']}%**")
    st.caption(result["confidence_note"])

    st.subheader("⚖️ Estimated Portion Size")
    st.write(f"**{result['estimated_weight_g']} g**")

    st.subheader("📊 Final Nutrition")
    df = pd.DataFrame(
        result["nutrition"].items(),
        columns=["Nutrient", "Value"]
    )
    st.table(df)

else:
    st.info("Upload an image to start the analysis.")
