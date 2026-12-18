# BearingGuard-AI 🔍

### Industrial Bearing Anomaly Detection using Machine Learning and Deep Learning

BearingGuard-AI is an industrial anomaly detection project that analyzes vibration data from rolling element bearings to identify unusual operating patterns and potential equipment faults.

The project uses the NASA IMS Bearing Dataset and compares two anomaly detection approaches: Isolation Forest and Autoencoder.

## 🚀 Project Overview

The goal is to explore how machine learning and deep learning techniques can help identify abnormal bearing behavior using vibration-based features.

## 🛠️ Technologies Used

- Python
- NumPy and Pandas
- SciPy
- Scikit-learn
- TensorFlow / Keras
- Streamlit
- Matplotlib and Seaborn
- Joblib

## 📊 Dataset

**NASA IMS Bearing Dataset**

The project uses vibration measurements from the NASA IMS bearing test data.

Raw dataset files are not included in this repository. Download and extract the dataset separately before running the complete data-processing pipeline.

## ⚙️ Methodology

1. **Data Inspection:** Examine the NASA IMS vibration data.
2. **Feature Extraction:** Calculate statistical features such as RMS, standard deviation, kurtosis, skewness, and peak-to-peak values.
3. **Exploratory Data Analysis:** Analyze vibration patterns and visualize feature distributions.
4. **Data Preparation:** Select relevant bearing features and prepare chronological training, validation, and testing datasets.
5. **Model Training:** Train Isolation Forest and Autoencoder models.
6. **Model Comparison:** Compare anomaly detection outputs and analyze detection behavior.
7. **Visualization:** Present results through an interactive Streamlit dashboard.

## 🤖 Models Implemented

### 1. Isolation Forest
An unsupervised machine learning algorithm used to identify unusual observations in bearing vibration features.

### 2. Autoencoder
A neural network trained to reconstruct normal data patterns. Reconstruction errors are analyzed to identify potentially abnormal observations.

## 📈 Project Features

- Vibration signal feature extraction
- Exploratory data analysis
- Unsupervised anomaly detection
- Isolation Forest and Autoencoder comparison
- Anomaly timeline analysis
- Alert analysis
- Interactive Streamlit dashboard

## 📁 Project Structure

```text
BearingGuard-AI/
│
├── dashboard/
│   └── app.py
│
├── data/
│   └── processed/
│
├── models/
│   ├── bearing3_autoencoder.keras
│   ├── bearing3_scaler.pkl
│   └── isolation_forest.pkl
│
├── reports/
│   └── figures/
│
├── src/
│   ├── feature_extraction.py
│   ├── eda.py
│   ├── prepare_model_data.py
│   ├── scale_features.py
│   ├── train_autoencoder.py
│   ├── train_isolation_forest.py
│   └── compare_models.py
│
├── requirements.txt
└── README.md
```

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/aditya45-eng/BearingGuard-AI.git
cd BearingGuard-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the dashboard

```bash
streamlit run dashboard/app.py
```

Open `http://localhost:8501` in your browser.

**Note:** The dashboard and saved models are included in the repository. Running the complete data-processing pipeline requires the NASA IMS raw dataset.

## 🎯 Learning Outcomes

- Practical experience with vibration data analysis.
- Understanding of unsupervised anomaly detection.
- Implementation of machine learning and deep learning models.
- Model evaluation and comparison.
- Building interactive dashboards using Streamlit.

## 👨‍💻 Author

**Aditya Ashok Jamdar**

B.Tech – Artificial Intelligence and Data Science

Government College of Engineering, Kolhapur

GitHub: [aditya45-eng](https://github.com/aditya45-eng)

LinkedIn: [Aditya Jamdar](https://www.linkedin.com/in/aditya-jamdar-78a85541b/)

---

*This project is developed for learning and exploring AI-based industrial anomaly detection techniques.*