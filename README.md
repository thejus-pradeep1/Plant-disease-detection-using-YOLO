# Plant Disease Detection and Treatment Recommendation System

An AI-powered full-stack application that detects plant diseases from leaf images using YOLOv8 and provides treatment recommendations using a Random Forest model.

The application combines a React frontend with a FastAPI REST backend to provide an interactive image-based disease detection system.

## Features

- **Plant Disease Detection**  
  Uses a trained YOLOv8 object detection model to identify diseases from plant leaf images.

- **Confidence Score**  
  Displays the confidence score of the highest-confidence detected disease.

- **YOLO Detection Visualization**  
  Displays the uploaded image with YOLO-generated bounding boxes and detected disease labels.

- **Treatment Recommendations**  
  Uses a Random Forest Regressor to provide:
  - Recommended medicine
  - Dosage
  - Ideal temperature
  - Humidity
  - Soil pH

- **Interactive Web Interface**  
  Built with React for image upload, prediction, and result visualization.

- **REST API**  
  FastAPI handles image uploads and communicates with the machine learning pipeline.

## Tech Stack

### Machine Learning
- YOLOv8
- Scikit-learn
- Random Forest Regressor
- PyTorch

### Backend
- Python
- FastAPI
- REST API
- Uvicorn
- OpenCV
- Pandas

### Frontend
- React
- JavaScript
- JSX
- CSS
- Vite
- Node.js
- npm

### Development Tools
- Git
- GitHub

## System Architecture

```text
                     User
                       |
                       v
              React Frontend
                       |
                 POST /predict
                       |
                       v
              FastAPI Backend
                       |
              +--------+--------+
              |                 |
              v                 v
           YOLOv8          Recommendation
        Disease Detection      Pipeline
              |                 |
              |          Random Forest
              |                 |
              +--------+--------+
                       |
                       v
                 JSON Response
                       |
                       v
              React Result UI

