# Machine Learning with DNA Methylation for Breast Cancer Subtype, Copy-Number, and Drug-Response Prediction

**MSc Bioinformatics research project, University of Cape Town (Department of Computational Biology).** Author: Zusiphe Mzazela. Supervisor: Dr Musalula Sinkala.

I asked one question: *how much of a breast tumour's biology can a single data type, DNA methylation, predict?* I answered it three ways with interpretable machine learning, and this repository holds the analysis notebooks, figures and documentation behind my dissertation, *Utilizing DNA Methylation Epigenetic Signatures for Predicting Disease Subtype, Genomic Alterations (CNV) and Drug Response in Breast Cancer*.

![Analytical workflow: data ingestion, preprocessing, feature selection, three modelling tasks, evaluation and interpretation](figures/workflow-overview.png)

## Results at a glance

| Objective | Task | Data | Method | Headline result (dissertation) | Analysis |
| --- | --- | --- | --- | --- | --- |
| **1. Subtype** | Classify Basal-like, HER2-enriched, Luminal A and Luminal B tumours | TCGA-BRCA methylation, 931 tumours, 22,601 CpG features | Mutual-information selection, K-means/PCA/t-SNE/UMAP, Random Forest, Gradient Boosting, **XGBoost**, SHAP, differential methylation, enrichment | Test accuracy **0.87**, macro F1 0.85; one-vs-rest AUC 1.00 / 0.95 / 0.95 / 0.91 | [Notebook](notebooks/01-subtype-classification.ipynb) |
| **2. Copy number** | Predict deletion, neutral or amplification for each of 37 genes | TCGA methylation matched to GISTIC2 calls, 1,053 tumours | One model per gene, six model families compared, SHAP | Mean ROC-AUC **0.898**; 25 of 37 genes above 0.90 | [Notebook](notebooks/02-cnv-prediction.ipynb) |
| **3. Drug response** | Predict sensitive or resistant for breast cell line and drug | DepMap methylation and GDSC2 responses, 1,398 records, 17 cell lines | XGBoost on methylation plus drug descriptors, SHAP | Test accuracy **0.79**, ROC-AUC 0.85. Drug descriptors contribute about twice as much as methylation | [Notebook](notebooks/03-drug-response.ipynb) |

The honest reading: methylation alone separates subtypes well and carries real copy-number signal at many genes. For drug response, the drug and pathway descriptors do most of the work, and methylation adds a smaller contribution. Every result is an internal validation. No independent cohort was used. The [limitations](#limitations-stated-plainly) section lists what this does not show.

## A closer look

| Subtype structure (PCA) | Selected XGBoost model (confusion matrix) |
| --- | --- |
| ![PCA of methylation coloured by K-means cluster and PAM50 subtype](figures/o1-fig03-pca-kmeans-vs-subtype.jpg) | ![XGBoost confusion matrix on 187 test samples](figures/o1-fig08-xgboost-confusion-matrix.png) |

| Copy-number prediction (AUC across 37 genes) | ERBB2 amplification: SHAP |
| --- | --- |
| ![Distribution of ROC-AUC across 37 genes, mean 0.898](figures/o2-fig18-auc-distribution.png) | ![ERBB2 SHAP beeswarm for the amplification class](figures/o2-fig23a-shap-erbb2-amplification.jpg) |

| Drug response (ROC and precision-recall) | What drives drug-response predictions |
| --- | --- |
| ![ROC AUC 0.85 and precision-recall AP 0.79](figures/o3-fig24-roc-and-pr.jpg) | ![Mean SHAP by feature type: drug descriptors versus methylation](figures/o3-fig26-shap-by-feature-category.png) |

Every dissertation figure and the supplementary appendix figures are in [`figures/`](figures/). The prefix shows the objective (`o1`, `o2`, `o3`) and the number is the figure number in the dissertation. Files starting `supp-` are the appendix figures S1 to S9. The tables, model settings and appendix figures are under [Supplementary material](#supplementary-material).

## Start here

1. **Browse the real analysis:** the notebooks open on GitHub with their saved outputs and need no data download.
   - Objective 1: [subtype notebook](notebooks/01-subtype-classification.ipynb) and a [pairwise feature-selection trial](notebooks/01b-pairwise-feature-selection-trial.ipynb).
   - Objective 2: [copy-number notebook](notebooks/02-cnv-prediction.ipynb).
   - Objective 3: [drug-response notebook](notebooks/03-drug-response.ipynb).
2. **Run the code:** a revised, leakage-checked Objective 1 implementation is in [`src/msc_breast_cancer`](src/msc_breast_cancer/subtype.py). Install with `pip install -e ".[test]"`, run `pytest` (the tests use synthetic data) and see `config/subtype.example.json` for the settings.

## How the work was done

- **Data alignment.** I matched TCGA methylation, clinical subtype, copy-number calls, DepMap cell lines and GDSC drug responses. I kept track of which unit each analysis used: tumour sample, cell line, or cell-line and drug record.
- **Leakage-aware selection.** For Objective 2 and for the revised Objective 1 code, feature selection is fitted on training data only.
- **Imbalance.** I did not oversample. The dissertation argues that synthetic samples in high-dimensional omics data can create patterns that do not generalise.
- **Interpretation.** SHAP identified the CpG sites and pathways behind each model. Differential methylation and pathway enrichment tied the subtype model to biology (for example, most significant Basal-like sites are hypomethylated, while the Luminal B enrichment analysis focuses on hypermethylated promoter genes).
- **Tools.** Python, pandas, NumPy, SciPy, scikit-learn, XGBoost, LightGBM, SHAP, gseapy, matplotlib and seaborn.

## Limitations, stated plainly

- **Internal validation only.** No external cohort (for example METABRIC) was used. Results may not transfer across methylation platforms.
- **Objective 1.** Normal-like tumours were excluded. Luminal B had the lowest recall (24 of 39 test tumours correct, 0.62). In the saved notebook, feature selection ran before the train/test split, so the test score can be optimistic. The revised code in `src/` fixes this and is not yet run on the research data.
- **Objective 2.** Rare copy-number classes (under 100 samples) were dropped, so many genes became two-class tasks. Models were chosen on a validation split and then cross-validated on the same samples.
- **Objective 3.** The data are 17 cell lines, and the split is by record, so the score does not measure performance on unseen cell lines or drugs. Drug descriptors, not methylation, contribute most.
- **Not rerun.** The saved results come from my original MSc notebooks. They have not been rerun in this cleaned repository. Where the dissertation and the saved outputs differ (for example 35 versus 37 genes), the values quoted here are the dissertation values.

## Supplementary material

Each block opens on click. The values are copied from the dissertation tables and appendices.

<details>
<summary><b>Result tables from the dissertation</b></summary>

**Table 1. Subtype F1 by model (test set).**

| Subtype | Random Forest | Gradient Boosting | XGBoost |
| --- | --- | --- | --- |
| Basal | 0.97 | 0.97 | 0.99 |
| HER2 | 0.83 | 0.79 | 0.80 |
| Luminal A | 0.88 | 0.88 | 0.90 |
| Luminal B | 0.62 | 0.69 | 0.70 |

**Table 2. XGBoost subtype classification (accuracy 0.87, 3,720 selected features).**

| Subtype | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Basal | 0.97 | 1.00 | 0.99 |
| HER2 | 0.86 | 0.75 | 0.80 |
| Luminal A | 0.86 | 0.95 | 0.90 |
| Luminal B | 0.80 | 0.62 | 0.70 |

**Table 3. Ten best copy-number genes.**

| Gene | Best model | Accuracy | ROC-AUC | Classes |
| --- | --- | --- | --- | --- |
| ERBB2 | XGBoost | 0.81 | 0.94 | 3 |
| GOLT1A | LightGBM | 0.85 | 0.911 | 2 |
| FGFR1 | LightGBM | 0.73 | 0.88 | 3 |
| SOX13 | XGBoost | 0.85 | 0.88 | 2 |
| LEMD1 | XGBoost | 0.86 | 0.91 | 2 |
| LINC00628 | XGBoost | 0.87 | 0.93 | 2 |
| REN | XGBoost | 0.85 | 0.92 | 2 |
| PPP1R15B | XGBoost | 0.87 | 0.93 | 2 |
| SRGAP2D | XGBoost | 0.91 | 0.93 | 2 |
| TP53 | LightGBM | 0.88 | 0.94 | 2 |

Across all 37 genes: mean ROC-AUC 0.898 (range 0.80 to 0.94), mean accuracy 0.833, and 25 genes (67.6%) above 0.90. LightGBM was the best model for 21 genes and XGBoost for 13.

**Table 4. Representative copy-number classification reports.** CNV state: -2 deletion, 0 neutral, 2 amplification.

| Gene | Accuracy | CNV state | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- | --- | --- |
| TP53 | 0.88 | -2 | 0.87 | 0.95 | 0.91 | 128 |
| | | 0 | 0.90 | 0.75 | 0.82 | 72 |
| ETNK2 | 0.85 | 0 | 0.75 | 0.50 | 0.60 | 48 |
| | | 2 | 0.85 | 0.90 | 0.90 | 160 |
| ERBB2 | 0.81 | -2 | 0.79 | 0.83 | 0.76 | 54 |
| | | 0 | 0.79 | 0.85 | 0.82 | 94 |
| | | 2 | 0.86 | 0.82 | 0.84 | 60 |
| BRCA2 | 0.73 | -2 | 0.76 | 0.74 | 0.75 | 87 |
| | | 0 | 0.70 | 0.82 | 0.76 | 101 |
| | | 2 | 0.67 | 0.26 | 0.38 | 23 |

**Table 5. Drug response (XGBoost, 280 test records, accuracy 0.79).**

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Resistant | 0.81 | 0.85 | 0.83 | 168 |
| Sensitive | 0.76 | 0.70 | 0.73 | 112 |
| Macro average | 0.78 | 0.77 | 0.78 | 280 |
| Weighted average | 0.79 | 0.79 | 0.79 | 280 |

</details>

<details>
<summary><b>Model settings (dissertation Appendix A)</b></summary>

Subtype models were tuned with `RandomizedSearchCV`, 5-fold stratified cross-validation, scored on macro F1.

| Task | Model | Settings |
| --- | --- | --- |
| Subtype | XGBoost | `multi:softprob`, 400 trees, max depth 3, learning rate 0.2, min child weight 3, gamma 0.1, subsample 0.8, colsample by tree 0.8 |
| Subtype | Random Forest | 200 trees, max depth 20, min samples split 12, min samples leaf 1, max features 0.3 |
| Subtype | Gradient Boosting | 200 trees, max depth 3, learning rate 0.1, subsample 0.8, min samples split 10, min samples leaf 2, max features log2 |
| Copy number | Random Forest | 300 trees, max depth 25, min samples split 5, max features 0.5, balanced subsample class weights |
| Copy number | LightGBM | 2000 trees, unlimited depth, subsample 0.8, min child samples 20 |
| Copy number | Gradient Boosting | 1000 trees, learning rate 0.01, max depth 7, min samples split 5, max features sqrt |
| Copy number | Logistic regression | elastic net, saga solver, C 0.1, l1 ratio 0.5, balanced class weights, 5000 iterations |
| Copy number | Decision tree | min samples split 10, min samples leaf 5, balanced class weights |
| Drug response | XGBoost | 300 trees, max depth 3, learning rate 0.1, gamma 0.5, subsample 0.6, colsample by tree 0.5 |

</details>

<details>
<summary><b>Software and environment (dissertation Appendix D)</b></summary>

The dissertation analyses ran on Python 3.11 in JupyterLab, with some model training on Kaggle Notebooks, on a Windows workstation (Dell Vostro, Intel Core i7). Libraries: pandas, NumPy, SciPy, statsmodels, scikit-learn, XGBoost, LightGBM, imbalanced-learn, matplotlib, seaborn and SHAP. The revised code in `src/` is pinned separately in `pyproject.toml` (Python 3.12).

</details>

<details>
<summary><b>Appendix figures S1 to S9</b></summary>

**Objective 1.** S1: 3D PCA. S2 and S3: Random Forest ROC and confusion matrix. S4 and S5: Gradient Boosting ROC and confusion matrix. S6: enrichment without the promoter filter.

| | | | |
| --- | --- | --- | --- |
| ![S1 3D PCA](figures/supp-s01-3d-pca.jpg) | ![S2 Random Forest ROC](figures/supp-s02-random-forest-roc.jpg) | ![S3 Random Forest confusion matrix](figures/supp-s03-random-forest-confusion-matrix.jpg) | ![S4 Gradient Boosting ROC](figures/supp-s04-gradient-boosting-roc.jpg) |
| ![S5 Gradient Boosting confusion matrix](figures/supp-s05-gradient-boosting-confusion-matrix.jpg) | ![S6 enrichment Luminal A and Basal](figures/supp-s06a-enrichment-luma-basal-unfiltered.jpg) | ![S6 enrichment HER2 and Luminal B](figures/supp-s06b-enrichment-her2-lumb-unfiltered.jpg) | |

**Objective 2.** S7: ROC curves for SOX13, LEMD1, REN, PPP1R15B and SRGAP2D. S8: global SHAP importance. S9: SHAP beeswarms for LINC00628, REN, LEMD1, PPP1R15B, SRGAP2D and SOX13.

All files are in [`figures/`](figures/) with names starting `supp-s07`, `supp-s08` and `supp-s09`.

</details>

## Repository map

```
notebooks/   The four MSc notebooks, with saved outputs
src/         Revised portable Objective 1 implementation (msc_breast_cancer/subtype.py)
tests/       Tests for that implementation, on synthetic data
config/      Example configuration for the implementation
figures/     Dissertation figures (o1, o2, o3) and appendix figures (supp)
data/        Where the datasets come from. Datasets are not redistributed
```

## Data, privacy and licence

The datasets come from TCGA (via cBioPortal), DepMap and GDSC. They are third-party resources and are not included here. [data/README.md](data/README.md) lists each input and where to get it. Outputs that printed specimen barcodes, cell-line identifiers, record previews or local file paths were removed from the notebooks; the analysis code is unchanged. The dissertation PDF is not included in this repository.

No open-source licence has been chosen for this repository yet, so the usual copyright rules apply to the code, text and figures. The third-party data keep their providers' terms.

## Citation

Mzazela, Z. *Utilizing DNA Methylation Epigenetic Signatures for Predicting Disease Subtype, Genomic Alterations (CNV) and Drug Response in Breast Cancer.* MSc dissertation, University of Cape Town, 2025.

Acknowledgements: this research was supported by the Mastercard Foundation Program, and Dr Musalula Sinkala supervised it.
