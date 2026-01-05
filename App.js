import { useState } from "react";
import "./App.css";

function App() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState("");
  const [confidence, setConfidence] = useState("");
  const [loading, setLoading] = useState(false);

  const handleImage = (e) => {
    const file = e.target.files[0];
    setImage(file);
    setPreview(URL.createObjectURL(file));
    setResult("");
    setConfidence("");
  };

  const predictEmotion = async () => {
    if (!image) {
      alert("Please upload an image");
      return;
    }

    setLoading(true);

    const formData = new FormData();
    formData.append("image", image);

    try {
      const res = await fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        body: formData,
      });

      const data = await res.json();
      setResult(data.label);
      setConfidence((data.confidence * 100).toFixed(2));
    } catch (err) {
      alert("Prediction failed — check backend");
    }

    setLoading(false);
  };

  return (
    <div className="container">
      <div className="card">
        <h1>Emotion Detection</h1>
        <p className="subtitle">
          Deep Learning based Facial Emotion Recognition
        </p>

        <input type="file" accept="image/*" onChange={handleImage} />

        {preview && (
          <img src={preview} alt="Preview" className="preview" />
        )}

        <button onClick={predictEmotion} disabled={loading}>
          {loading ? "Analyzing..." : "Predict Emotion"}
        </button>

        {result && (
          <div className="output">
            <h3>{result.toUpperCase()}</h3>
            <p>{confidence}% confidence</p>
          </div>
        )}
      </div>

      <footer>
        © 2026 Emotion Detector | Megavathi - AI & DS 
      </footer>
    </div>
  );
}

export default App;
