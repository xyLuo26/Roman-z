Roman-z: Photometric Redshift Estimation
=========================================

Project Overview
----------------
This project utilizes a Long Short-Term Memory (LSTM) network combined with a Mixture Density Network (MDN) architecture to predict photometric redshifts based on simulated data from the Roman Space Telescope. 

Instead of providing only a point estimate, the model predicts the complete posterior probability density function (PDF). This provides a solid foundation for subsequent analyses, such as catastrophic outlier detection and Probability Integral Transform (PIT) calibration tests.

Directory Structure
-------------------
Roman-z/
├── data/                        # Data folder
│   ├── roman_train.dat          # Training set
│   ├── roman_validation.dat     # Validation set (for early stopping & tuning)
│   ├── roman_test.dat           # Test set
│   ├── roman_test22.dat         # Test set for specific depth (22f)
│   └──  roman_test25.dat         # Test set for standard depth (25f)
├── Roman_z_LSTM.py              # Main script for model training and prediction
├── roman_test25_lstm7.csv       # Model prediction output (for downstream analysis)
└── README.md                   # This documentation

Requirements & Dependencies
---------------------------
To run the script, the following Python libraries are required. You can install them using pip or conda:

pip install numpy pandas torch scikit-learn tqdm scipy

*Note: Please ensure your PyTorch version matches your CUDA environment to enable GPU acceleration.*

Model Training & Prediction
---------------------------
The main execution script is "Roman_z_LSTM.py".

1. Data Preparation: Ensure the .dat files in the "data/" folder match the paths configured in the script.
2. Execution: Run the following command in your terminal:
   python Roman_z_LSTM.py
3. Architecture Overview:
   - Input Features: Photometric fluxes and errors (flux and flux_err) combined into sequential features.
   - Network Structure: Bidirectional LSTM (BiLSTM) -> Dense Layers -> MDN Output Heads.
   - Output: Parameters of the Gaussian Mixture Model (pi, mu, sigma) with 5 Gaussian components by default.

Output Data Description
-----------------------
Upon completion of the training, prediction result files will be generated in the root directory:
- Validation Results: roman_val25_lstm7.csv (used for probability calibration and validation)
- Test Results: roman_test25_lstm7.csv

Column Descriptions for roman_test25_lstm7.csv:
- object_id: Unique identifier for the astronomical source.
- true_redshift: True/reference redshift.
- pi_0 ~ pi_4: Weights of the 5 Gaussian mixture components (summing to 1).
- mu_0 ~ mu_4: Means of the 5 components (redshift predictions).
- sigma_0 ~ sigma_4: Standard deviations of the 5 components (redshift uncertainties).

*Note: If multi-model ensembling is enabled (N_MODELS > 1), the number of Gaussian components in the CSV will be N_MODELS * N_COMPONENTS (e.g., 5 models ensembled into 25 components).*

Downstream Analysis
-------------------
All subsequent statistical analyses and plotting (such as PIT histogram calibration tests, CRPS evaluations, catastrophic outlier analyses, and feature distribution comparisons) are based on the probability distribution parameters contained in roman_test25_lstm7.csv. Other plotting and analysis scripts in the repository can directly read this file.
