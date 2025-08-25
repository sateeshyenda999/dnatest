import React, { useState } from "react";
import { motion } from "framer-motion";

export default function DNAApp() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  const handleFileChange = (e) => setFile(e.target.files[0]);

  const handleSubmit = async () => {
    if (!file) return;
    setLoading(true);
    const formData = new FormData();
    formData.append("csv", file);
    try {
      const res = await fetch("http://localhost:5000/predict", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      console.log(data)
      setResult(data);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex items-center justify-center bg-gradient-to-br from-purple-200 via-pink-100 to-blue-200 p-6">
      <div className="w-full max-w-lg bg-white rounded-2xl shadow-xl p-6">
        <motion.h1
          className="text-2xl font-bold mb-4 text-center"
          initial={{ opacity: 0, y: -20 }}
          animate={{ opacity: 1, y: 0 }}
        >
          DNA Disease Predictor
        </motion.h1>
        <input type="file" accept=".csv" onChange={handleFileChange} className="mb-4"/>
        <button onClick={handleSubmit} disabled={loading} className="w-full bg-blue-500 text-white p-2 rounded-md">
          {loading ? "Predicting..." : "Upload & Predict"}
        </button>
        {result && (
          <motion.div
            className="mt-6 p-4 bg-gray-100 rounded-xl"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
          >
            <pre>{JSON.stringify(result, null, 2)}</pre>
          </motion.div>
        )}
      </div>
    </div>
  );
}
