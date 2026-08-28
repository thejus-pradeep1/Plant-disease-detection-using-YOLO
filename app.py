from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
import shutil
import base64
import cv2


# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "yolov8_best.pt"
CSV_PATH = BASE_DIR / "data" / "plant_disease_recommendations.csv"
UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(exist_ok=True)


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Plant Disease Detection API",
    description="YOLOv8 based plant disease detection and recommendation API",
    version="1.0.0"
)


# ==========================================
# CORS
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# LOAD YOLO MODEL
# ==========================================

print("Loading YOLO model...")

model = YOLO(str(MODEL_PATH))

print("YOLO model loaded successfully.")


# ==========================================
# LOAD RECOMMENDATION DATA
# ==========================================

df = pd.read_csv(CSV_PATH)

df.columns = df.columns.str.strip()


# ==========================================
# TRAIN RANDOM FOREST
# ==========================================

label_encoder = LabelEncoder()

df["Disease_encoded"] = label_encoder.fit_transform(
    df["Disease"]
)

X = df[["Disease_encoded"]]

y = df[
    [
        "Dosage",
        "Temperature",
        "Humidity",
        "Soil_pH"
    ]
]

rf = RandomForestRegressor(
    random_state=42
)

rf.fit(X, y)

print("Random Forest trained successfully.")


# ==========================================
# HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Plant Disease Detection API is running!"
    }


# ==========================================
# PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # --------------------------------------
    # SAVE UPLOADED IMAGE
    # --------------------------------------

    file_path = UPLOAD_DIR / file.filename

    with open(file_path, "wb") as buffer:

        shutil.copyfileobj(
            file.file,
            buffer
        )


    # --------------------------------------
    # YOLO DETECTION
    # --------------------------------------

    results = model(str(file_path))

    result = results[0]


    # --------------------------------------
    # CHECK IF NOTHING WAS DETECTED
    # --------------------------------------

    if len(result.boxes) == 0:

        return {
            "success": False,
            "message": "No disease detected."
        }


    # --------------------------------------
    # CREATE YOLO ANNOTATED IMAGE
    # --------------------------------------

    annotated_image = result.plot()

    success, buffer = cv2.imencode(
        ".jpg",
        annotated_image
    )

    if not success:

        return {
            "success": False,
            "message": "Could not process detection image."
        }


    annotated_image_base64 = base64.b64encode(
        buffer
    ).decode("utf-8")


    # --------------------------------------
    # GET HIGHEST-CONFIDENCE DETECTION
    # --------------------------------------

    confidences = result.boxes.conf

    best_index = confidences.argmax().item()

    box = result.boxes[best_index]

    class_id = int(
        box.cls.item()
    )

    confidence = float(
        box.conf.item()
    )

    disease_label = result.names[class_id]


    # --------------------------------------
    # CHECK RECOMMENDATION DATABASE
    # --------------------------------------

    if disease_label not in df["Disease"].values:

        return {

            "success": True,

            "disease": disease_label,

            "confidence": round(
                confidence,
                4
            ),

            "annotated_image": annotated_image_base64,

            "message": "Disease detected but no recommendation found."

        }


    # --------------------------------------
    # RANDOM FOREST PREDICTION
    # --------------------------------------

    disease_encoded = label_encoder.transform(
        [disease_label]
    )[0]

    prediction = rf.predict(
        [[disease_encoded]]
    )[0]


    # --------------------------------------
    # GET MEDICINE
    # --------------------------------------

    medicine = df[
        df["Disease"] == disease_label
    ]["Medicine"].values[0]


    # --------------------------------------
    # RETURN FINAL RESULT
    # --------------------------------------

    return {

        "success": True,

        "disease": disease_label,

        "confidence": round(
            confidence,
            4
        ),

        "medicine": medicine,

        "dosage": round(
            float(prediction[0]),
            2
        ),

        "temperature": round(
            float(prediction[1]),
            1
        ),

        "humidity": round(
            float(prediction[2]),
            1
        ),

        "soil_ph": round(
            float(prediction[3]),
            2
        ),

        "annotated_image": annotated_image_base64

    }