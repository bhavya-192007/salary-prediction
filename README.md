# 💼 Automated Fair Salary Prediction System

A Streamlit web app that turns the ML notebook into a fully interactive HR tool.

## 📁 Folder Structure

```
salary_predictor_app/
│
├── app.py                         # Main Streamlit application
├── requirements.txt               # Python dependencies
├── README.md                      # This file
└── data/
    └── expected_ctc.csv           # ← Place your dataset here
```

## ⚙️ Setup Instructions (VS Code)

### Step 1 — Clone / open the folder in VS Code
Open the `salary_predictor_app` folder in VS Code.

### Step 2 — Create a virtual environment
```bash
python -m venv venv
```

### Step 3 — Activate the virtual environment
**Windows:**
```bash
venv\Scripts\activate
```
**Mac / Linux:**
```bash
source venv/bin/activate
```

### Step 4 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 5 — Run the app
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501` in your browser.

## 🗂️ App Tabs

| Tab | Description |
|-----|-------------|
| 📊 Data Overview | Shape, missing values, preview, stats |
| 📈 EDA | CTC distribution, correlation heatmap, boxplots |
| 🤖 Model Performance | R², MAE, RMSE, feature importance, residuals, CV scores |
| 🔮 Predict Salary | Enter a candidate's details → get fair salary range |
| 📥 HR Recommendations | Full test set predictions with download button |

## 📌 Notes
- Upload your `expected_ctc.csv` via the sidebar when the app loads.
- The model trains automatically on upload and is cached — no re-training on page refresh.
- The Predict tab dynamically reads unique values from your dataset for dropdowns.