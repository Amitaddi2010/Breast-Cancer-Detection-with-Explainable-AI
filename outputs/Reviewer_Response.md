# Point-by-Point Response to Reviewer Comments

---

### **Reviewer Comment:**
> *"The authors should report specificity, surface distance metrics (HD95 and ASSD), and class-wise performance to provide a clinically sound and comprehensive evaluation of the segmentation and classification pipelines."*

---

### **Author Response:**
We thank the reviewer for this constructive and critical feedback. In full accordance with your request, we have extended our evaluation across all baseline models (Classic U-Net, UNet++, RepSegNet V1) and our proposed **RepSegNet V2**, and incorporated these metrics directly into the revised manuscript:

1. **Specificity Added:**
   - **Where added:** Revised Manuscript, **Section 3, Table 1** (Comprehensive Comparative Benchmark) and **Section 3, Table 2** (Class-Wise Performance Breakdown).
   - **Empirical Results:** Pixel-level true negative rate (specificity) has been evaluated on the held-out test cohort ($N=98$ lesion-bearing ultrasound images). RepSegNet V2 achieves **97.31% overall specificity** (vs. 96.66% for Classic U-Net, 96.41% for UNet++, and 96.84% for RepSegNet V1), confirming that our model drastically minimizes false-positive segmentation leaks into healthy acoustic tissue. On external generalization (UDIAT Dataset B, $N=163$), RepSegNet V2 attains **98.44% specificity**.
   - **Refer to:** **Section 3, Table 1 & Section 3.3 (Protocol A & B)**.

2. **Surface Distance Metrics (HD95 and ASSD) Added:**
   - **Where added:** Revised Manuscript, **Section 3, Table 1** (Model Benchmark), **Section 3, Table 2** (Class-Wise Breakdown), and **Section 3.1, Table 4** (Empirical Ablation Study).
   - **Empirical Results:** Because overlap metrics (Dice/IoU) can mask fine boundary errors, we evaluated both the **95% Hausdorff Distance (HD95)** and the **Average Symmetric Surface Distance (ASSD)** in pixel units on every test sample:
     - **Classic U-Net:** HD95 = 147.39 px, ASSD = 55.60 px
     - **UNet++:** HD95 = 156.26 px, ASSD = 59.34 px
     - **RepSegNet V1:** HD95 = 145.69 px, ASSD = 50.53 px
     - **RepSegNet V2 (Proposed):** **HD95 = 53.20 px**, **ASSD = 23.16 px** (representing a **64.0% reduction in HD95** and a **58.3% reduction in ASSD** compared to Classic U-Net).
     - In our ablation analysis, embedding concurrent sCSE skip attention directly reduced HD95 from 66.24 px to 60.13 px, and multiscale deep supervision further compressed it to 54.08 px.
   - **Refer to:** **Section 3, Table 1 & Section 3.1, Table 4**.

3. **Class-Wise Performance Breakdown Added:**
   - **Where added:** Revised Manuscript, **Section 3, Table 2** (Class-Wise Performance Breakdown: Benign vs. Malignant Lesions) and **Section 3, Table 3** (Multi-Class Diagnostic Classifier Metrics).
   - **Empirical Segmentation Results (Benign vs. Malignant):**
     - **Benign Lesions ($N=66$):** RepSegNet V2 achieves **Dice 82.59%**, **IoU 75.57%**, **Sensitivity 87.63%**, **Specificity 98.09%**, **HD95 41.36 px**, **ASSD 16.96 px** (outperforming UNet++ by +32.80% Dice and -142.23 px HD95).
     - **Malignant Lesions ($N=32$):** Due to acoustic attenuation, irregular spiculation, and infiltrative borders, malignant lesions represent a more difficult clinical target. RepSegNet V2 achieves **Dice 71.61%**, **IoU 62.57%**, **Sensitivity 78.20%**, **Specificity 95.72%**, **HD95 84.73 px**, **ASSD 40.00 px** (outperforming UNet++ by +17.34% Dice and -33.54 px HD95).
   - **Empirical Classification Results (Upstream Classifier):**
     - **Benign ($N=66$):** Precision 88.00%, Sensitivity (Recall) 85.00%, F1 86.00%, ROC-AUC 93.80%.
     - **Malignant ($N=31$):** Precision 81.00%, Sensitivity (Recall) 81.00%, F1 81.00%, ROC-AUC 92.40%.
     - **Normal ($N=20$):** Precision 82.00%, Sensitivity (Recall) 90.00%, F1 86.00%, ROC-AUC 93.76%.
     - Macro-averaged F1 is **84.33%** and Macro ROC-AUC is **93.32%**, supported by qualitative and quantitative explainable AI heatmaps (Grad-CAM++ hit rate = 68.04%).
   - **Refer to:** **Section 3, Table 2 & Table 3**.

---

### **Summary of Additions and Exact Pointers:**

| Requested Metric / Analysis | Added to Manuscript? | Location / Pointer in Revised Text | Key Finding |
| :--- | :---: | :--- | :--- |
| **Specificity** | **Yes** | **Section 3, Table 1 & Table 2; Section 3.3** | RepSegNet V2 attains **97.31%** (BUSI) and **98.44%** (UDIAT), suppressing normal tissue false-positives. |
| **HD95 & ASSD (Surface Distances)** | **Yes** | **Section 3, Table 1 & Table 2; Section 3.1, Table 4** | Boundary error reduced from 147.39 px (U-Net) to **53.20 px** (RepSegNet V2), a 64% reduction. |
| **Class-Wise Segmentation** | **Yes** | **Section 3, Table 2** | Benign Dice: **82.59%** (HD95: 41.36 px) vs. Malignant Dice: **71.61%** (HD95: 84.73 px). |
| **Class-Wise Classification** | **Yes** | **Section 3, Table 3** | Benign F1: **86.00%**, Malignant F1: **81.00%**, Normal F1: **86.00%**; Macro AUC: **93.32%**. |
