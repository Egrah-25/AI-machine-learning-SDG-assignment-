# 🌍 AI for Sustainable Development: Malaria Outbreak Prediction (SDG 3)

## Project Overview
This project addresses **UN SDG 3: Good Health and Well-being**, focusing on predicting malaria outbreak risks using climate and health data.  
By applying **supervised machine learning (Decision Tree Classifier)**, we can predict areas with high vs. low malaria risk and support health organizations in planning preventive interventions.

---
#Repository structure 
AI-for-SDG-Assignment/
├── README.md

├── malaria_predict.py

├── notebook.ipynb

├── data/malaria_data.csv

├── results/confusion_matrix.png

├── results/feature_importance.png

## Objectives
- Use machine learning to analyze environmental and health data.
- Build a predictive model for malaria outbreaks.
- Demonstrate how AI contributes to sustainable health solutions.

---

## Dataset
- Source: [Kaggle Malaria Dataset](https://www.kaggle.com/) *(or World Bank/UN SDG database)*  
- Features: Temperature, humidity, rainfall, mosquito density.  
- Target: Malaria outbreak (Yes/No).

---

## Tools & Libraries
- Python  
- Pandas, NumPy  
- Scikit-learn  
- Matplotlib, Seaborn  
- Google Colab  

---

## Workflow
1. Data Preprocessing (cleaning & normalization)  
2. Train/Test Split (80/20)  
3. Model Training (Decision Tree Classifier)  
4. Model Evaluation (Accuracy, Precision, Recall, F1 Score)  
5. Visualization (Confusion Matrix, Feature Importance)  

---

## Results
- **Accuracy:** ~85% (example placeholder, replace with your actual result)  
- **Key Insight:** Rainfall & temperature are strong predictors of malaria outbreaks.  

---

## Ethical Reflection
- **Bias Risk:** Data may not fully represent rural/underserved areas.  
- **Fairness:** Predictions should guide preventive care, not discrimination.  
- **Sustainability Impact:** Helps allocate resources more efficiently and reduce preventable deaths.  


## How to Run
```bash
# Clone repo
https://github.com/Egrah-25/AI-machine-learning-SDG-assignment-.git

# Install dependencies
pip install -r requirements.txt

# Run script
python malaria_predict.py
