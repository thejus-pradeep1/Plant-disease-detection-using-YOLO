import { useState } from 'react'
import './App.css'

function App() {

  const [image, setImage] = useState(null)

  const [result, setResult] = useState(null)

  const [loading, setLoading] = useState(false)

  const [error, setError] = useState(null)


  // ==========================================
  // DETECT DISEASE
  // ==========================================

  const detectDisease = async () => {

    if (!image) {
      return
    }

    setLoading(true)

    setResult(null)

    setError(null)


    // Create form data

    const formData = new FormData()

    formData.append(
      'file',
      image
    )


    try {

      // Send image to FastAPI

      const response = await fetch(
        'http://127.0.0.1:8000/predict',
        {
          method: 'POST',
          body: formData,
        }
      )


      // Convert response to JSON

      const data = await response.json()


      // Check for HTTP errors

      if (!response.ok) {

        throw new Error(
          'Prediction failed'
        )
      }


      // Store result

      setResult(data)

    } catch (err) {

      console.error(err)

      setError(
        'Could not connect to the prediction server.'
      )

    } finally {

      setLoading(false)

    }
  }


  // ==========================================
  // HANDLE IMAGE SELECTION
  // ==========================================

  const handleImageChange = (event) => {

    const selectedImage =
      event.target.files[0]

    setImage(selectedImage)

    setResult(null)

    setError(null)
  }


  // ==========================================
  // FRONTEND
  // ==========================================

  return (

    <div className="app">


      {/* HEADER */}

      <div className="header">

        <h1>
          🌿 Plant Disease Detection
        </h1>

        <p>
          AI-powered plant disease analysis
          using computer vision
        </p>

      </div>



      {/* UPLOAD CARD */}

      <div className="upload-card">


        <div className="upload-icon">
          🌱
        </div>


        <h2>
          Upload a Plant Leaf
        </h2>


        <p>
          Select a clear image of the
          plant leaf you want to analyze.
        </p>


        {/* FILE INPUT */}

        <label className="upload-button">

          Choose Image

          <input
            className="file-input"
            type="file"
            accept="image/*"
            onChange={handleImageChange}
          />

        </label>



        {/* IMAGE PREVIEW */}

        {image && (

          <div className="preview-container">

            <h3>
              Image Preview
            </h3>


            <img
              className="preview-image"
              src={URL.createObjectURL(image)}
              alt="Selected plant leaf"
            />


            <br />


            {/* DETECT BUTTON */}

            <button
              className="detect-button"
              onClick={detectDisease}
              disabled={loading}
            >

              {loading
                ? '🔄 Analyzing...'
                : '🔍 Detect Disease'
              }

            </button>

          </div>

        )}



        {/* ERROR */}

        {error && (

          <p className="error-message">

            ⚠️ {error}

          </p>

        )}



        {/* ==================================
            YOLO DETECTION IMAGE
        ================================== */}

        {result &&
          result.success &&
          result.annotated_image && (

            <div className="detection-image">

              <h3>
                AI Detection
              </h3>


              <img
                src={`data:image/jpeg;base64,${result.annotated_image}`}
                alt="YOLO detection"
              />

            </div>

        )}



        {/* ==================================
            RESULTS
        ================================== */}

        {result && result.success && (

          <div className="result-card">


            <h2>
              🌿 Detection Result
            </h2>



            <div className="result-item">

              <span>
                Disease
              </span>

              <strong>
                {result.disease}
              </strong>

            </div>



            <div className="result-item">

              <span>
                Confidence
              </span>

              <strong>
                {(result.confidence * 100).toFixed(1)}%
              </strong>

            </div>



            <div className="result-item">

              <span>
                Medicine
              </span>

              <strong>
                {result.medicine}
              </strong>

            </div>



            <div className="result-item">

              <span>
                Dosage
              </span>

              <strong>
                {result.dosage} g/L
              </strong>

            </div>



            <div className="result-item">

              <span>
                Temperature
              </span>

              <strong>
                {result.temperature} °C
              </strong>

            </div>



            <div className="result-item">

              <span>
                Humidity
              </span>

              <strong>
                {result.humidity} %
              </strong>

            </div>



            <div className="result-item">

              <span>
                Soil pH
              </span>

              <strong>
                {result.soil_ph}
              </strong>

            </div>


          </div>

        )}



        {/* NO RECOMMENDATION */}

        {result &&
          result.success &&
          result.message && (

            <p className="info-message">

              ℹ️ {result.message}

            </p>

        )}

      </div>



      {/* FOOTER */}

      <p className="footer-text">

        Powered by YOLOv8 • Random Forest • FastAPI • React

      </p>


    </div>

  )
}


export default App