# Plant Disease Detection and Treatment Recommendation System

This project uses YOLOv8 for plant disease detection and machine learning to provide treatment recommendations.

## Features

- **Disease Detection**: Uses YOLOv8 to detect plant diseases from images
- **Severity Estimation**: Estimates disease severity based on detection confidence
- **Treatment Recommendations**: Provides medicine, dosage, temperature, humidity, and pH recommendations using a Random Forest model

## Requirements

- Python 3.8+
- torch
- ultralytics (YOLO)
- pandas
- scikit-learn
- opencv-python (cv2)
- matplotlib
- joblib

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd mini-project
```

2. Install dependencies:
```bash
pip install torch ultralytics pandas scikit-learn opencv-python matplotlib joblib
```

## Usage

Run the main script:
```bash
python code
```

### Configuration

Update these paths in the script:
- `model`: Path to your YOLOv8 model weights (.pt file)
- `image_path`: Path to the image you want to analyze
- `plant_disease_recommendations.csv`: Path to the recommendations database

## Output

The script provides:
- Visual detection with bounding boxes
- Detected disease name and confidence score
- Severity level (Mild, Moderate, Severe)
- Treatment recommendations:
  - Recommended medicine
  - Dosage (g/L)
  - Ideal temperature (°C)
  - Humidity level (%)
  - Soil pH

## Project Structure

```
mini-project/
├── code                                    # Main Python script
├── README.md                              # This file
└── .gitignore                            # Git ignore file
```

## Notes

- Requires trained YOLOv8 model and recommendations CSV database
- Ensure all file paths are correctly configured before running
- The model training and testing data are not included in the repository
