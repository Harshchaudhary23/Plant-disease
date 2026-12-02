# Plant Disease Prediction System Using MobileNetV2 and EfficientNetB0

**GLA University, Mathura | Group No. 354**  
**Members:** Ansh Pratap Yadav, Harsh Chaudhary, Kartikey Gupta, Divya Sharma, Kartikey Chauhan  
**Supervisor:** Asst. Prof. Monika Agarwal  

## Quick Start (Windows)
1. Double-click **`start_backend.bat`** (Installs dependencies, builds MobileNetV2 & EfficientNetB0 `.h5` files in `backend/model/`, and launches FastAPI at `http://localhost:8001`).
2. Double-click **`start_frontend.bat`** (Installs React/Vite dependencies and launches UI at `http://localhost:5173`).
3. Open `http://localhost:5173` in your browser.

## Manual Terminal Commands
### Terminal 1 (Backend)
```bash
cd backend
pip install -r requirements.txt
python setup_models.py
python app.py
```

### Terminal 2 (Frontend)
```bash
cd frontend
npm install
npm run dev
```

## Full Dataset Training (PlantVillage - 14 Crops, 38 Classes)
Extract the PlantVillage dataset folder as `backend/dataset/` and run:
```bash
cd backend
python train_models.py
```
This trains both `mobilenetv2_plant.h5` and `efficientnetb0_plant.h5` and generates `comparison_metrics.json` for the dashboard comparison tab.
