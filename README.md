# NYC Airbnb Open Data

This repository contains code, data, and visualizations for analyzing the **NYC Airbnb Open Data** (from Kaggle) as part of the **CMPT 459** final project by **Trevor Schmidt**, **Kaung Thu** and **Ashhal Vellani**. The project aims to explore how listing attributes relate to price and reviews, and to evaluate whether we can predict price range reliably.

## Project Structure  
```plaintext
📂 dataset                 # Raw and processed data used for analysis
📂 notebooks               # End-to-end Jupyter notebooks for each project task
📂 modules                 # Methods used in the notebooks
```

## Dependencies
The project requires the following Python libraries:
- `pandas`: Data manipulation and cleaning
- `numpy`: Numerical computations
- `scipy-stats`: Statistical analysis
- `seaborn`: Data visualization
- `matplotlib`: Plotting
- `sklearn`: Machine learning

Use this *command* to install the libraries, if needed: 
```
  pip install pandas numpy scipy seaborn matplotlib scikit-learn  
```

## Notebooks

#### Cluster_Analysis:  
- DBSCAN
- Heirarchical Clustering
- K-Means

#### Outlier_Detection:  
- Local Outlier Factor (LOF)
- Elliptic Envelope
- Isolation Forest

#### Feature_Selection:  
- Recursive Feature Elimination (RFE)
- Mutual Information (MI)
- Lasso Regression

#### Classification:  
- Support Vector Machines (SVM)
- k-NN
- Random Forest


## How to Run  

1. **Clone this repository**:  
	```bash  
	git clone https://github.sfu.ca/nts3/459-DataMining.git
	cd 459-DataMining
2. **Install the dependencies**
3. **Run notebooks in sequence**:
    - Cluster_Analysis.ipynb
    - Outlier_Detection.ipynb
    - Feature_Selection.ipynb
    - Classification_And_Hyperparameter_tuning.ipynb
