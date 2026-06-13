# AI Vision Studio — Interactive ML & DL Portfolio

AI Vision Studio is a premium, full-stack web application designed to demonstrate the power of Deep Learning in the browser. Powered by **Flask** and **TensorFlow** on the backend, and featuring a state-of-the-art **Glassmorphic Dark-Mode** interface, this project serves as a comprehensive portfolio piece showcasing real-time image recognition, model interpretation, network architecture exploration, and performance analytics.

---

## 🚀 Live Demo & Features

### 🖼️ 1. Image Classification & Interpretability
*   **Top-5 Classification**: Uses **MobileNetV2** (trained on ImageNet) to classify uploaded images with real-time confidence scores and animated visualization bars.
*   **Grad-CAM (Gradient-weighted Class Activation Mapping)**: Generates heatmaps highlighting the exact pixel regions the neural network focused on to make its prediction.

### 🎯 2. Real-Time Object Detection
*   **Single-Shot Detector (SSD)**: Identifies up to 90 object classes using **SSD MobileNet V2** from TensorFlow Hub.
*   **Canvas Bounding Boxes**: Automatically renders color-coded bounding boxes, confidence tags, and class names dynamically over the uploaded image.
*   **Detection Analytics**: Summarizes metrics such as total items detected, unique classes, average confidence score, and raw inference time.

### 🧠 3. Neural Network Architecture Explorer
*   **Interactive SVG Diagram**: A serpentine, color-coded node map outlining the structural pipeline of MobileNetV2 (from input stem, through inverted residual bottlenecks, to classification heads).
*   **Layer-by-Layer Metadata**: Click on any layer (Conv2D, DepthwiseConv2D, BatchNorm, Add, GlobalAveragePooling, Dense) to view shape transitions, parameter counts, and activation functions.
*   **Visual Data Pulse**: Micro-animations simulating data packet propagation through the network nodes.

### 📊 4. Performance & Comparison Dashboard
*   **Interactive Charts**: Powered by **Chart.js** with customized dark themes.
*   **Metrics Tracked**:
    *   *Inference Time comparison* across different tasks (Classification, Grad-CAM, Object Detection).
    *   *Confidence Distribution* chart.
    *   *Object Class Frequencies* from detection tasks.
    *   *Model Trade-offs* (Radar chart mapping MobileNetV2 vs. ResNet50 on size, speed, params, and accuracy).

---

## 🛠️ Architecture & Tech Stack

```
                     ┌──────────────────┐
                     │    Browser UI    │
                     │  (HTML5/CSS3/JS) │
                     └────────┬─────────┘
                              │ HTTP Requests
                              ▼
                     ┌──────────────────┐
                     │   Flask Server   │
                     │  (app.py: Port)  │
                     └────────┬─────────┘
                              │
         ┌────────────────────┼────────────────────┐
         ▼                    ▼                    ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│  MobileNetV2    │  │ SSD MobileNetV2 │  │ Grad-CAM Engine │
│  (Classifier)   │  │   (Detector)    │  │ (Interpretability)
└─────────────────┘  └─────────────────┘  └─────────────────┘
```

*   **Backend**: Python, Flask, TensorFlow 2.x, TensorFlow Hub, Keras, OpenCV, NumPy, Pillow.
*   **Frontend**: Vanilla HTML5, Vanilla CSS3 (Custom properties, HSL theme, Glassmorphic effects, CSS animations), Vanilla ES6 JavaScript, Chart.js.

---

## 📦 Getting Started

### 📋 Prerequisites
Make sure you have **Python 3.8 - 3.11** installed.

### 🔧 Installation

1.  **Clone the Repository & Navigate to Folder**:
    ```bash
    git clone <your-repo-url>
    cd charapp
    ```

2.  **Install Required Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Flask Development Server**:
    ```bash
    python app.py
    ```

4.  **Access the Application**:
    Open [http://localhost:5000](http://localhost:5000) in your web browser.

> 💡 **Note**: The first classification and detection operations will take a couple of seconds as TensorFlow lazy-loads the model weights into memory. Subsequent runs are near-instantaneous (~150ms-250ms).

---

## 📁 Repository Structure

```
charapp/
├── app.py                     # Main Flask Application & API Routes
├── requirements.txt           # Project Dependencies
├── models/
│   ├── __init__.py
│   ├── classifier.py          # MobileNetV2 classification & Grad-CAM helper
│   ├── detector.py            # SSD MobileNet V2 detection pipeline
│   └── feature_extractor.py   # Activation and feature extraction logic
├── templates/
│   └── index.html             # Single Page Application HTML structure
├── static/
│   ├── css/
│   │   └── style.css          # Core Design System, Theme Variables & Layout
│   └── js/
│       ├── app.js             # Main SPA Controller & Drag-Drop listeners
│       ├── classifier.js      # Classification module & Grad-CAM overlays
│       ├── detector.js        # Detection canvas renderer
│       ├── explorer.js        # Interactive SVG Neural Network Explorer
│       └── charts.js          # Chart.js initialization & data updates
└── uploads/                   # Temporary folder for processed images
```

---

## 📄 License
This project is open-source and licensed under the MIT License.
