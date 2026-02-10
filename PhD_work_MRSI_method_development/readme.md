## Thesis Overview

My thesis primarily consists of four projects:

1. **2D and 3D Rosette-Based Magnetic Resonance Spectroscopic Imaging (MRSI)**  
   Development of 2D and 3D MRSI acquisition sequences using a rosette k-space trajectory. The proposed methods achieve temporal resolutions of **22 s (2D)** and **5 min 39 s (3D)**, with spatial resolutions of **4.48 × 4.48 mm²** (matrix size: 50 × 50) for 2D and **4.48 × 4.48 × 4.5 mm³** (matrix size: 50 × 50 × 20) for 3D acquisitions.  
   Retrospective compressed sensing combined with parallel imaging was applied to the 3D datasets, achieving acceleration factors of up to **3**, while maintaining structural similarity index (SSIM) values above **0.8** for Glu, NAA, tCr, and tCho metabolic maps.  
   The paper was published in [Human Brain Mapping](https://onlinelibrary.wiley.com/doi/epdf/10.1002/hbm.70176)


2. **2D and 3D Functional Metabolic Imaging**  
   Development of 2D and 3D functional metabolic imaging based on the above MRSI sequences, adapted for functional paradigms. Consistent activation patterns were observed using both **general linear model (GLM)** and **independent component analysis (ICA)** approaches.  
   The 2D results were accepted for **oral presentation at ISMRM 2026 (South Africa)**.  
   *Due to data privacy constraints, relevent materials not publicly available at this time.*

3. **31P Diffusion MRS Using STEAM**  
   Development of a **³¹P diffusion-weighted MRS** sequence based on the **STEAM** localization scheme. The method enabled successful in vivo measurements of **PCr, ATP, GPC, and Pi** in human calf muscle. Notably, diffusion measurements of **ATP, GPC, and Pi** in this context are reported for the first time.  
   The paper was published in [Magnetic Resonance Materials in Physics, Biology and Medicine](https://link.springer.com/article/10.1007/s10334-023-01065-3)

4. **Circadian Effects on Brain Metabolites**  
   Investigation of circadian rhythm influences on brain metabolism in collaboration with **Nestlé**. Repeated **³¹P-MRS** and **¹H-MRS** measurements were acquired in the morning and afternoon from a cohort of **25 healthy subjects**.  
   This work has been published in [Frontiers in Physiology](https://pubmed.ncbi.nlm.nih.gov/38028810/)

In addition, a side project on whole-brain **³¹P metabolite mapping** was conducted, in which whole-brain **NAD⁺/NADH** mapping was successfully demonstrated in humans at **7T**. This technique enables the investigation of region-specific bioenergetics under different pathological conditions. This work was presented as a **Power Pitch** at [ISMRM 2024, Singapore](https://archive.ismrm.org/2024/0482.html).  
The code for whole-brain **³¹P metabolic map generation** has been integrated into the [MRSpecLab toolbox](https://github.com/MRSEPFL/MRspecLAB).

The projects were primarily implemented in MATLAB and Siemens IDEA (C++, VB17, XA60), including raw data reading (Siemens `.twix` format), image reconstruction (**NUFFT**, [MIRT](https://web.eecs.umich.edu/~fessler/code/), [BART](https://mrirecon.codeberg.page)), post-processing (self-written Matlab scripts), and spectral quantification ([LCModel](https://s-provencher.com/lcmodel.shtml)). Due to data privacy constraints, the full codebase is not publicly available; however, some related code examples can be found [here](https://github.com/MRSEPFL).
