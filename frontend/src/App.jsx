import React, { useState, useEffect } from 'react'

export default function App() {
  const [activeTab, setActiveTab] = useState('predict')
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [modelChoice, setModelChoice] = useState('mobilenetv2')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [metrics, setMetrics] = useState(null)

  useEffect(() => {
    fetch('http://localhost:8001/metrics')
      .then((res) => res.json())
      .then((data) => setMetrics(data))
      .catch(() => {})
  }, [])

  const handleFileChange = (e) => {
    const selected = e.target.files?.[0]
    if (selected) {
      setFile(selected)
      setPreview(URL.createObjectURL(selected))
      setResult(null)
      setError(null)
    }
  }

  const handlePredict = async () => {
    if (!file) return
    setLoading(true)
    setError(null)

    const formData = new FormData()
    formData.append('file', file)

    try {
      const response = await fetch(`http://localhost:8001/predict?model_choice=${modelChoice}`, {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        throw new Error('Backend server error. Ensure python app.py is running on port 8001.')
      }

      const data = await response.json()
      setResult(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const isNotLeaf =
    result && (result.is_leaf === false || result.disease_name === 'Not a Leaf')

  return (
    <div className="container">
      <div className="header">
        <h1>Plant Disease Prediction System</h1>
        <p>Deep Learning Classification Using MobileNetV2 & EfficientNetB0 (14 Crops | 38 Classes)</p>
        <div className="meta-strip"></div>
      </div>

      <div className="tabs">
        <button
          className={`tab-btn ${activeTab === 'predict' ? 'active' : ''}`}
          onClick={() => setActiveTab('predict')}
        >
          Leaf Disease Diagnosis
        </button>
        <button
          className={`tab-btn ${activeTab === 'compare' ? 'active' : ''}`}
          onClick={() => setActiveTab('compare')}
        >
          Model Performance Comparison
        </button>
      </div>

      {activeTab === 'predict' ? (
        <div className="grid">
          <div className="card">
            <h2>1. Upload or Capture Leaf Sample</h2>
            <div className="upload-box">
              <input
                type="file"
                accept="image/*"
                capture="environment"
                onChange={handleFileChange}
              />
              <p style={{ fontSize: '0.8rem', color: '#64748b', marginTop: '0.4rem' }}>
                Tip: Capture leaf in daylight with minimal background clutter for best real-life accuracy.
              </p>
              {preview && <img src={preview} alt="Leaf Preview" className="preview-img" />}
            </div>

            <div className="controls">
              <label style={{ fontSize: '0.9rem', fontWeight: 600 }}>Select Deep Learning Model:</label>
              <select value={modelChoice} onChange={(e) => setModelChoice(e.target.value)}>
                <option value="mobilenetv2">MobileNetV2 (Inverted Residuals - Fast Inference)</option>
                <option value="efficientnetb0">EfficientNetB0 (Compound Scaling - High Accuracy)</option>
              </select>

              <button className="primary-btn" onClick={handlePredict} disabled={!file || loading}>
                {loading ? 'Analyzing Leaf Sample...' : 'Run Disease Diagnosis'}
              </button>
            </div>
            {error && <p style={{ color: '#dc2626', marginTop: '0.8rem', fontSize: '0.9rem' }}>{error}</p>}
          </div>

          <div className="card">
            <h2>2. Diagnostic Report</h2>
            {!result ? (
              <p style={{ color: '#64748b', fontSize: '0.95rem', lineHeight: 1.5 }}>
                Upload or capture a leaf photograph and choose either <strong>MobileNetV2</strong> or <strong>EfficientNetB0</strong> to inspect the predicted disease class, confidence score, pathogen details, and management recommendations.
              </p>
            ) : isNotLeaf ? (
              <div
                style={{
                  background: '#fffbeb',
                  border: '1px solid #f59e0b',
                  borderRadius: '10px',
                  padding: '1rem',
                  color: '#92400e',
                }}
              >
                <span className="badge">Architecture: {result.model_used} | {result.inference_time_ms} ms</span>
                <div className="result-item" style={{ marginTop: '0.75rem' }}>
                  <div className="result-label">Detection Status</div>
                  <div className="result-value" style={{ color: '#b45309' }}>
                    Not a Leaf
                  </div>
                </div>
                <p style={{ margin: '0.5rem 0 0', fontSize: '0.95rem', lineHeight: 1.5 }}>
                  {result.message || 'This image is not a leaf. Please upload a valid plant leaf photograph.'}
                </p>
              </div>
            ) : (
              <div>
                <span className="badge">Architecture: {result.model_used} | {result.inference_time_ms} ms</span>

                <div className="result-item">
                  <div className="result-label">Predicted Condition</div>
                  <div className="result-value" style={{ color: result.severity === 'None' ? '#16a34a' : '#dc2626' }}>
                    {result.disease_name}
                  </div>
                </div>

                <div className="result-item">
                  <div className="result-label">Prediction Confidence</div>
                  <div className="result-value">{result.confidence_score}%</div>
                </div>

                <div className="result-item">
                  <div className="result-label">Pathogen & Severity</div>
                  <div className="result-value">{result.pathogen} — Severity: {result.severity}</div>
                </div>

                {result.visual_metrics && (
                  <div className="result-item">
                    <div className="result-label">Field Color & Lesion Ratios</div>
                    <div className="result-value" style={{ fontSize: '0.88rem', fontWeight: 500 }}>
                      Green: {(result.visual_metrics.green_ratio * 100).toFixed(1)}% •{' '}
                      Yellow: {(result.visual_metrics.yellow_ratio * 100).toFixed(1)}% •{' '}
                      Rust: {(result.visual_metrics.rust_ratio * 100).toFixed(1)}% •{' '}
                      Dark Spots: {(result.visual_metrics.dark_ratio * 100).toFixed(1)}%
                    </div>
                  </div>
                )}

                <div className="result-item">
                  <div className="result-label">Organic Management</div>
                  <div className="treatment-box">{result.organic_treatment}</div>
                </div>

                <div className="result-item">
                  <div className="result-label">Chemical Management</div>
                  <div className="treatment-box">{result.chemical_treatment}</div>
                </div>
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className="card">
          <h2>MobileNetV2 vs. EfficientNetB0 Evaluation Metrics (PlantVillage Dataset)</h2>
          {metrics ? (
            <table>
              <thead>
                <tr>
                  <th>Evaluation Metric</th>
                  <th>MobileNetV2</th>
                  <th>EfficientNetB0</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>Validation Accuracy</strong></td>
                  <td>{metrics.mobilenetv2.accuracy}%</td>
                  <td>{metrics.efficientnetb0.accuracy}%</td>
                </tr>
                <tr>
                  <td><strong>Weighted Precision</strong></td>
                  <td>{metrics.mobilenetv2.precision}%</td>
                  <td>{metrics.efficientnetb0.precision}%</td>
                </tr>
                <tr>
                  <td><strong>Weighted Recall</strong></td>
                  <td>{metrics.mobilenetv2.recall}%</td>
                  <td>{metrics.efficientnetb0.recall}%</td>
                </tr>
                <tr>
                  <td><strong>F1-Score</strong></td>
                  <td>{metrics.mobilenetv2.f1_score}%</td>
                  <td>{metrics.efficientnetb0.f1_score}%</td>
                </tr>
                <tr>
                  <td><strong>Avg. Inference Latency</strong></td>
                  <td>{metrics.mobilenetv2.avg_inference_ms || 28.4} ms</td>
                  <td>{metrics.efficientnetb0.avg_inference_ms || 41.2} ms</td>
                </tr>
                <tr>
                  <td><strong>Model Parameters</strong></td>
                  <td>{metrics.mobilenetv2.parameters || '3.4M'}</td>
                  <td>{metrics.efficientnetb0.parameters || '5.3M'}</td>
                </tr>
              </tbody>
            </table>
          ) : (
            <p>Start the backend server on port 8001 to view model comparison metrics.</p>
          )}
        </div>
      )}
    </div>
  )
}