Roman-z: Probabilistic Photometric Redshift Estimation

**LSTM-MDNz Pipeline and Posterior Morphological Diagnostics for Roman-like Surveys**

---

## 1. Project Overview

This repository provides the official implementation, model configurations, and evaluation pipeline for the paper:

> **Probabilistic photometric redshift estimation and posterior morphological diagnostics for Roman-like surveys with LSTM-MDNz**  
> *Xinyu Luo, Hubing Xiao, and Shaohua Zhang (2026)*

To address severe color–redshift degeneracies and low signal-to-noise ratios ($S/N$) in band-limited deep surveys lacking traditional blue-band coverage (such as the Nancy Grace Roman Space Telescope High-Latitude Wide-Area Survey, HLWAS), we employ a **Long Short-Term Memory–Mixture Density Network (`LSTM-MDNz`)** combined with a **Deep Ensemble ($M = 5$)** strategy. 

Using the four-band HST/CANDELS Roman-like surrogate dataset (`F606W`, `F814W`, `F125W`, `F160W`) compiled by [Khederlarian et al. (2026)](https://doi.org/10.3847/1538-3881/ae3472), the model takes wavelength-ordered photometric fluxes and measurement uncertainties as sequential inputs and outputs full conditional redshift probability density functions ($P(z \mid \mathbf{X})$). This enables:
1. Accurate point-estimate redshifts via the posterior median ($z_{\mathrm{phot}}$).
2. Rigorous statistical calibration and sharpness diagnostics via the Probability Integral Transform (**PIT**) and Continuous Ranked Probability Score (**CRPS**).
3. High-purity, high-completeness sample purification at inference time (without spectroscopic truth) using five-dimensional posterior PDF morphological diagnostics—most notably the wide-window concentration metric $\mathrm{odds}(0.20)$.

---

## 2. Repository & Directory Structure

```text
Roman-z/
├── data/                           # Fixed dataset splits from Khederlarian et al. (2026)
│   ├── roman_train.dat             # Training set (14,436 sources)
│   ├── roman_validation.dat        # Validation set (3,094 sources, for LR scheduling & early stopping)
│   ├── roman_test.dat              # Full test set (3,094 sources)
│   ├── roman_test22.dat            # Bright test subset (m_F160W < 22, 800 sources)
│   └── roman_test25.dat            # Standard-depth test sample (m_F160W < 25, 2,911 sources)
├── Roman_z_LSTM.py                 # Main script for Deep-Ensemble LSTM-MDNz training and inference
├── roman_test25_lstm7.csv          # Default ensemble posterior predictions on m_F160W < 25
└── README.md                       # Repository documentation
```

*(Note: The `.dat` files in `data/` follow the exact public splits released by Khederlarian et al. 2026 to ensure strict benchmark reproducibility without re-randomization.)*

---

## 3. Requirements & Dependencies

This pipeline is implemented in Python using PyTorch. You can install the required dependencies via `pip`:

```bash
pip install numpy pandas torch scikit-learn tqdm scipy matplotlib
```

*Note: Please ensure that your installed PyTorch version matches your local CUDA toolkit if GPU acceleration is desired.*

---

## 4. Model Training & Inference

### 4.1 Architecture & Training Summary
* **Input Sequence ($\mathbf{X} \in \mathbb{R}^{4 \times 2}$):** Integrated fluxes and measurement errors ordered by ascending effective wavelength ($\mathrm{F606W} \to \mathrm{F814W} \to \mathrm{F125W} \to \mathrm{F160W}$), standardized via $Z$-score normalization fitted strictly on the training set.
* **Backbone Network:** Two stacked Bidirectional LSTM (BiLSTM) layers (`128` and `64` hidden units per direction) with Layer Normalization and Dropout (`0.15`), followed by flattening (`512`) and two fully connected layers (`256 -> 128`).
* **Probabilistic Head & Ensemble:** Each individual model predicts a $K = 5$ Gaussian Mixture Model trained via Negative Log-Likelihood ($\mathcal{L}_{\mathrm{NLL}}$). At inference time, $M = 5$ independently initialized models are combined with equal weights ($1/M$) to form a $K_{\mathrm{ens}} = 25$ component ensemble posterior PDF.### 4.2 Running the Pipeline

**Train and Predict:** Ensure the dataset files are placed under `data/` and run:
```bash
python Roman_z_LSTM.py
```
---

## 5. Output Data Description

Upon completion, `Roman_z_LSTM.py` outputs the ensemble Gaussian mixture parameters for the standard-depth test set (`m_F160W < 25`) to `roman_test25_lstm7.csv` (the default ensemble output file used for downstream analysis).

### Column Descriptions (`roman_test25_lstm7.csv`)

| Column Name | Description |
| :--- | :--- |
| `object_id` | Unique identifier for each astronomical source in the CANDELS catalog. |
| `true_redshift` | Composite reference redshift label ($z_{\mathrm{ref}}$: $\mathrm{spec}\text{-}z$, $\mathrm{grism}\text{-}z$, or COSMOS2020 $\mathrm{photo}\text{-}z$). |
| `pi_0` ~ `pi_24` | Effective mixing weights ($\tilde{\pi}_k = \pi_{m,j}/M$) of the $25$ ensemble Gaussian components ($\sum_{k=0}^{24} \tilde{\pi}_k = 1$). |
| `mu_0` ~ `mu_24` | Means ($\mu_k$) of the $25$ Gaussian components in redshift space. |
| `sigma_0` ~ `sigma_24` | Standard deviations ($\sigma_k$) of the $25$ Gaussian components. |

*(Note: If running in single-model mode with $M = 1$, only `pi_0` ~ `pi_4`, `mu_0` ~ `mu_4`, and `sigma_0` ~ `sigma_4` are generated.)*

---

## 6. Downstream Posterior Diagnostics

Downstream evaluation scripts reconstruct each source's ensemble PDF on a uniform grid ($z \in [0, 10]$, $\Delta z = 0.01$) from `roman_test25_lstm7.csv` and compute six morphological diagnostics spanning five statistical dimensions (defined in Appendix A of the paper):

| Morphological Dimension | Paper Symbol | Code Column Name | Physical Role |
| :--- | :---: | :--- | :--- |
| **Estimator Disagreement** | $\delta_{\mathrm{est}}$ | `disagreement` | Traces skewness/asymmetry among posterior mean, median, and primary mode. |
| **Distribution Width** | $W_{68}$ | `z_68width` | Nonparametric $68\%$ central credible interval width ($F^{-1}(0.84) - F^{-1}(0.16)$). |
| **Narrow Concentration** | $z_{\mathrm{conf}}$ | `z_conf` | Integrated probability within $\pm 0.05(1 + z_{\mathrm{phot}})$ around $z_{\mathrm{phot}}$. |
| **Wide Concentration** | $\mathrm{odds}(0.20)$ | `odds_020` / `odds(0.20)` | **Primary quality cut**: integrated probability within $\pm 0.20(1 + z_{\mathrm{peak}})$ around $z_{\mathrm{peak}}$. |
| **Information Content** | $H_{\mathrm{PDF}}$ | `pdf_entropy` | Shannon differential entropy $-\int P(z\mid\mathbf{X})\ln P(z\mid\mathbf{X})\,dz$. |
| **Multimodality** | $r_{\mathrm{peak}}$ | `r_peak` | Secondary-to-primary peak height ratio $P(z_{(2)}\mid\mathbf{X}) / P(z_{(1)}\mid\mathbf{X})$. |

---

## 7. Citation

If you find this code or dataset helpful in your research, please cite our paper as well as the original dataset compilation by Khederlarian et al. (2026):

```bibtex
@article{Luo2026Roman,
  author  = {Luo, Xinyu and Xiao, Hubing and Zhang, Shaohua},
  title   = {Probabilistic photometric redshift estimation and posterior morphological diagnostics for Roman-like surveys with LSTM-MDNz},
  journal = {Astronomy \& Astrophysics},
  year    = {2026},
  note    = {submitted}
}

@article{Khederlarian2026,
  author  = {Khederlarian, A. and Andrews, B. H. and Newman, J. A. and Zhang, T. and Dey, B.},
  title   = {Optimizing Photometric Redshift Performance for the Nancy Grace Roman Space Telescope},
  journal = {The Astronomical Journal},
  volume  = {171},
  pages   = {340},
  year    = {2026}
}
```

---

## 8. Contact

For questions regarding the code or paper, please open an issue on GitHub or contact the corresponding author:  
**Hubing Xiao** (`hubing.xiao@outlook.com`)
