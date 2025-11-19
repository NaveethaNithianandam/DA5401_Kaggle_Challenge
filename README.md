# **DA5401 – Metric Learning Challenge for Predicting Prompt–Response Fitness Scores**

## **Student Information**

**Name:** NAVEETHA NITHIANANDAM  
**Roll Number:** DA25D005

---

# **Project Overview**

This document accompanies my submission for the **DA5401 End-Semester Data Challenge**. The objective of this challenge is to **predict the fitness score (1–10)** that an LLM judge would assign to a (prompt, response) pair, based on a predefined **evaluation metric**.

The key components of the project are:

* Understanding the **metric learning formulation** of the problem  
* Preparing textual embeddings and engineered features  
* Training regression models including LightGBM, CatBoost, and ensembles  
* Evaluating performance using **Root Mean Squared Error (RMSE)**  
* Building a final prediction model for Kaggle submission

---

# **Tasks Completed**

## **Part A: Dataset Understanding & Feature Construction**

###  **i) Loaded and analyzed the dataset:**

* 5000 training samples  
* 145 unique evaluation metrics  
* Multilingual data: English \+ 6 Indian languages  
* Input fields: metric, prompt, system prompt, response, expected response, score

### **ii)  Embedding generation:**

* Used **SentenceTransformer (google/embeddinggemma-300m)**  
* Created 768-dim embeddings for:  
  * Metric names  
  * Merged prompt–response text  
* Computed cosine similarity features between embeddings

### **iii) Textual & structural feature engineering:**

* High-dimensional bag-of-words patterns → reduced via PCA (200 components)  
* Structural features (length, token counts, etc.)  
* Language indicator features  
* Combined feature matrix: **1759 features**

---

## **Part B: Baseline & Regression Models**

### **i) Regression modeling chosen because:**

* RMSE rewards continuous predictions  
* Classification fails to capture ordinal distances  
* Regression aligns better with minimizing squared error

### **ii) Baseline Models Trained:**

* **LightGBM Regressor**  
* Multi-seed ensembling  
* Grouped cross-validation (no metric leakage)  
* Clipping & rounding of predictions  
* RMSE computed per fold and aggregated

**Baseline RMSE:** **0.9415**

## **Part C: Hyperparameter Tuning & Boosting Models**

### **i) Optuna Hyperparameter Optimization:**

* 25 trials  
* Tuned LightGBM RMSE: **0.9425**

### **ii) CatBoost Model:**

* Strong performance due to robust handling of:  
  * Noisy text  
  * Multilingual content  
  * Non-linear interactions

**CatBoost RMSE:** **0.1251**  
(*Very high fit capability, but blending required for generalization*)

### **iii) Blending & Ensemble Calibration:**

* Weighted blend: **0.6 (LGB) \+ 0.4 (CB) → RMSE 0.7246**  
* Linear regression calibration improved ensemble predictions

**Final Calibrated Ensemble RMSE:** **0.6029**

---

# **Part D: Final Results & Analysis**

## **1\. Model RMSE Comparison**

| Model | RMSE |
| ----- | ----- |
| LightGBM Baseline | **0.9415** |
| Tuned LightGBM | **0.9425** |
| CatBoost | **0.1251** |
| Blended Ensemble (0.6 LGB \+ 0.4 CB) | **0.7246** |
| **Calibrated Final Ensemble** | **0.6029** |

---

## **2\. Conclusion**

* The task required **metric–text alignment**, making embedding-based features essential.  
* Regression modeling was more appropriate than classification due to RMSE-based evaluation.  
* LightGBM captured structural patterns; CatBoost modeled multilingual textual noise effectively.  
* The final **calibrated ensemble** offered the best performance and generalization ability.  
* The project demonstrates strong integration of:  
  * semantic embeddings  
  * statistical modeling  
  * ensemble learning techniques

**Final Recommendation:**  
Use the **calibrated ensemble model** for test predictions, as it strikes the best balance between bias, variance, and multilingual robustness.

---

# **Reproducibility Notes**

## **Dataset Source**

The dataset was provided as part of the **DA5401 2025 End-Semester Data Challenge (Kaggle)**.

## **Environment Setup**

Use **Google Colab** or a local Python environment.

Install dependencies:

pip install sentence-transformers lightgbm catboost optuna scikit-learn numpy pandas

## **Execution Order**

Run all notebook cells **top to bottom**:

1. Load data  
2. Generate embeddings  
3. Build feature matrix  
4. Train baseline models  
5. Hyperparameter tuning  
6. Train CatBoost  
7. Blend \+ calibrate  
8. Generate test predictions

## **Random Seeds**

All models use fixed seeds to ensure reproducibility.

## **Expected Outputs**

RMSE values in this README match those produced by the notebook when executed with the same environment and seed.

---

# **Contact**

For any queries regarding this submission, please contact:

**NAVEETHA NITHIANANDAM**  
**Roll Number: DA25D005**

