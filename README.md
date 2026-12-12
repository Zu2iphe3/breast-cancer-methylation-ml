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

All 45 dissertation figures are in [`figures/`](figures/). The prefix shows the objective (`o1`, `o2`, `o3`) and the number is the figure number in the dissertation.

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

## Repository map

```
notebooks/   The four MSc notebooks, with saved outputs
src/         Revised portable Objective 1 implementation (msc_breast_cancer/subtype.py)
tests/       Tests for that implementation, on synthetic data
config/      Example configuration for the implementation
figures/     The 45 dissertation figures
data/        Where the datasets come from. Datasets are not redistributed
```

## Data, privacy and licence

The datasets come from TCGA (via cBioPortal), DepMap and GDSC. They are third-party resources and are not included here. [data/README.md](data/README.md) lists each input and where to get it. Outputs that printed specimen barcodes, cell-line identifiers, record previews or local file paths were removed from the notebooks; the analysis code is unchanged. The dissertation PDF is not included in this repository.

No open-source licence has been chosen for this repository yet, so the usual copyright rules apply to the code, text and figures. The third-party data keep their providers' terms.

## Citation

Mzazela, Z. *Utilizing DNA Methylation Epigenetic Signatures for Predicting Disease Subtype, Genomic Alterations (CNV) and Drug Response in Breast Cancer.* MSc dissertation, University of Cape Town, 2025.

Acknowledgements: this research was supported by the Mastercard Foundation Program, and Dr Musalula Sinkala supervised it.
