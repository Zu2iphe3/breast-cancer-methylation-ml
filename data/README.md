# Data

No data are stored in this repository. All inputs are public resources with their own terms of use. Download them from the providers.

| Used for | Source | What I used |
| --- | --- | --- |
| Objectives 1 and 2: methylation, subtype labels, copy number | TCGA PanCancer Atlas breast cohort (`brca_tcga_pan_can_atlas_2018`) through [cBioPortal](https://www.cbioportal.org/) | HM27 and HM450 methylation, PAM50 subtype annotation, GISTIC2 discrete copy-number calls |
| Objective 3: cell-line methylation | [DepMap](https://depmap.org/portal/) | Methylation (1 kb upstream of the transcription start site) |
| Objective 3: cell-line identifiers | DepMap Achilles 19Q4 sample information | Name-to-DepMap-ID mapping |
| Objective 3: drug response | [GDSC](https://www.cancerrxgene.org/) fitted dose-response, GDSC2 | Z-scores and drug annotations (name, pathway, target) |

The exact release or export date of each file was not recorded when the work was done, so it cannot be stated here.

The notebooks expect these files in their working directory: `data_methylation_imputed.csv` and `data_clinical_filtered.csv` (Objective 1), `brca_tcga_data_CNA.csv` (Objective 2), and `GDSC2_fitted_dose_response.csv`, `Methylation_(1kb_upstream_TSS).csv` and `Achilles_sample_info_19Q4.csv` (Objective 3). Run them in an empty working folder, because they overwrite and create files.
