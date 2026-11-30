#!/usr/bin/env python3
"""
scripts/50_build_paper2_neuroinformatics_v6.py
----------------------------------------------
Builds the complete, Springer-Neuroinformatics-compliant v6 submission package:
  - 01_Cover_Letter_Neuroinformatics.(md, docx)
  - 02_Research_Highlights_Neuroinformatics.(md, docx)
  - 03_Title_Page_Neuroinformatics.(md, docx) [Official 'Original Article', deduplicated metadata]
  - 04_Main_Manuscript_Neuroinformatics.(md, docx) + manuscript/PAPER_2_NEUROINFORMATICS_v6.(md, docx)
      * Shortened, precise Title & Running Title
      * 150-250 word Abstract with zero undefined abbreviations
      * Fixed-width OOXML tables (Table 1, Table 2, split Table 3a/3b, split Table 4a/4b, clarified Table 5)
      * Springer Fig. 1..4 bold captions (no trailing punctuation, lowercase (a)-(d))
      * Clean single centered PAGE footer OOXML (no Footer style conflicts)
      * AI-assisted workflow disclosed directly inside Methods Section 2.7
      * Full v6 sensitivities: Study 7 Pz/CAR 18-ch & Spline, Study 4/6 participant-level 10x5 AUC,
        k=7 shared-HC-free & Holm TOST equivalence, Excl-Study-2 macro-AUCs, 4-model max-stat clinical
        regression permutations, fold-wise Spatial Cov Fréchet invariance, Study 2 181-EDF accounting,
        full 13,927-spectra fooof v1.1.1 check, and separated MIT code vs CC BY 4.0 data licensing.
  - 05_Online_Resource_1_Neuroinformatics.(md, docx, pdf) [Typeset PDF via Chrome + Pandoc]
  - 05b_Online_Resource_2_Benchmark_Tables.xlsx [Machine-readable workbook of key v6 CSVs]
  - 06_Declarations_CRediT_COI_Ethics.(md, docx)
  - 07_Suggested_Reviewers.(md, docx)
  - 08_Submission_Checklist_Neuroinformatics.md
"""

import json
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
RELEASE_DIR = ROOT / "release_artifacts"
MANUSCRIPT_DIR = ROOT / "manuscript"
SUBMISSION_DIR = ROOT / "submission_Neuroinformatics" / os.environ.get("PAPER_OUT_SUBDIR", "") if os.environ.get("PAPER_OUT_SUBDIR") else ROOT / "submission_Neuroinformatics"
ARTIFACT_DIR = Path("/Users/tan/.gemini/antigravity/brain/874c84f2-3204-455c-a632-daaf2336a273")
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

JOURNAL_NAME = "Neuroinformatics"
PUBLISHER_NAME = "Springer Nature"
EDITOR_NAME = "Prof. John Darrell Van Horn, Ph.D."
EDITOR_TITLE = "Editor-in-Chief, Neuroinformatics"
EDITOR_AFFIL = (
    "Department of Psychology and School of Data Science, "
    "University of Virginia, Charlottesville, VA, USA"
)

EXACT_TITLE = (
    "An Open Multi-Cohort EEG Benchmark for Spectral Parameterization, "
    "Sensor Graphs, and Reproducibility Audits"
)
SHORT_TITLE = "Open Multi-Cohort EEG Benchmarking Suite"
ARTICLE_TYPE = "Original Article"

AUTHOR_NAME = "Chushu Tan"
AFFIL_1 = "School of Sociology, China University of Political Science and Law, Beijing, China"
AFFIL_2 = "Department of Psychology, University at Buffalo, The State University of New York, Buffalo, NY 14260, USA"
CORRESPONDENCE = "Beijing, China; Email: chushuta@gmail.com; ORCID: 0009-0007-3093-0160"
GITHUB_URL = "https://github.com/chushuta-cmyk/transdiagnostic-eeg-benchmark"
RELEASE_TAG = "v6.0.0"
SUBMISSION_DATE = "November 19, 2026"

MAIN_MD = MANUSCRIPT_DIR / "PAPER_2_NEUROINFORMATICS_v6.md"
MAIN_DOCX = MANUSCRIPT_DIR / "PAPER_2_NEUROINFORMATICS_v6.docx"
MAIN_PDF = MANUSCRIPT_DIR / "PAPER_2_NEUROINFORMATICS_v6.pdf"
SUPP_MD = MANUSCRIPT_DIR / "PAPER_2_ONLINE_RESOURCE_1_v6.md"
SUPP_DOCX = MANUSCRIPT_DIR / "PAPER_2_ONLINE_RESOURCE_1_v6.docx"
SUPP_PDF = MANUSCRIPT_DIR / "PAPER_2_ONLINE_RESOURCE_1_v6.pdf"

REFS_ALPHA = [
    ("Anjum et al., 2024", "Anjum, M. F., Espinoza, A. I., Cole, R. C., Singh, A., May, P., Uc, E. Y., Dasgupta, S., & Narayanan, N. S. (2024). Resting-state EEG measures cognitive impairment in Parkinson's disease. *npj Parkinson's Disease*, 10, 6. https://doi.org/10.1038/s41531-023-00602-0"),
    ("Barachant et al., 2013", "Barachant, A., Bonnet, S., Congedo, M., & Jutten, C. (2013). Classification of covariance matrices using a Riemannian-based kernel for BCI applications. *Neurocomputing*, 112, 172–178. https://doi.org/10.1016/j.neucom.2012.12.039"),
    ("Bosboom et al., 2006", "Bosboom, J. L. W., Stoffers, D., Stam, C. J., van Dijk, B. W., Verbunt, J., Berendse, H. W., & Wolters, E. C. (2006). Resting state oscillatory brain dynamics in Parkinson's disease: An MEG study. *Clinical Neurophysiology*, 117(11), 2521–2531. https://doi.org/10.1016/j.clinph.2006.06.720"),
    ("Brookshire et al., 2024", "Brookshire, G., Kasper, J., Blauch, N. M., Wu, Y. C., Glatt, R., Merrill, D. A., Gerrol, S., Yoder, K. J., Quirk, C., & Lucero, C. (2024). Data leakage in deep learning studies of translational EEG. *Frontiers in Neuroscience*, 18, 1373515. https://doi.org/10.3389/fnins.2024.1373515"),
    ("Bullmore & Sporns, 2009", "Bullmore, E., & Sporns, O. (2009). Complex brain networks: Graph theoretical analysis of structural and functional systems. *Nature Reviews Neuroscience*, 10(3), 186–198. https://doi.org/10.1038/nrn2575"),
    ("Buzsáki, 2006", "Buzsáki, G. (2006). *Rhythms of the Brain*. Oxford University Press. https://doi.org/10.1093/acprof:oso/9780195301069.001.0001"),
    ("Buzsáki & Draguhn, 2004", "Buzsáki, G., & Draguhn, A. (2004). Neuronal oscillations in cortical networks. *Science*, 304(5679), 1926–1929. https://doi.org/10.1126/science.1099745"),
    ("Cavanagh et al., 2019", "Cavanagh, J. F., Bismark, A. W., Frank, M. J., & Allen, J. J. B. (2019). Multiple dissociations between comorbid depression and anxiety on reward and punishment processing: Evidence from computationally informed EEG. *Computational Psychiatry*, 3, 1–17. https://doi.org/10.1162/cpsy_a_00024 (Dataset: OpenNeuro ds003478, https://doi.org/10.18112/openneuro.ds003478.v1.1.0)"),
    ("Cavanagh & Frank, 2014", "Cavanagh, J. F., & Frank, M. J. (2014). Frontal theta as a mechanism for cognitive control. *Trends in Cognitive Sciences*, 18(8), 414–421. https://doi.org/10.1016/j.tics.2014.04.012"),
    ("Cavanagh et al., 2018", "Cavanagh, J. F., Kumar, P., Mueller, A. A., Richardson, S. P., & Mueen, A. (2018). Diminished EEG habituation to novel events effectively classifies Parkinson's patients. *Clinical Neurophysiology*, 129(2), 409–418. https://doi.org/10.1016/j.clinph.2017.11.023 (Dataset: OpenNeuro ds003490, https://doi.org/10.18112/openneuro.ds003490.v1.1.0)"),
    ("Cohen, 2014", "Cohen, M. X. (2014). *Analyzing Neural Time Series Data: Theory and Practice*. MIT Press."),
    ("Cole & Voytek, 2017", "Cole, S. R., & Voytek, B. (2017). Brain oscillations and the importance of waveform shape. *Trends in Cognitive Sciences*, 21(2), 137–149. https://doi.org/10.1016/j.tics.2016.12.008"),
    ("Colombo et al., 2019", "Colombo, M. A., Napolitani, M., Boly, M., Gosseries, O., Casarotto, S., Rosanova, M., Brichant, J.-F., Boveroux, P., Rex, S., Laureys, S., Massimini, M., Chieregato, A., & Sarasso, S. (2019). The spectral exponent of the resting EEG indexes the presence of consciousness during unresponsiveness induced by propofol, xenon, and ketamine. *NeuroImage*, 189, 631–644. https://doi.org/10.1016/j.neuroimage.2019.01.024"),
    ("Congedo et al., 2017", "Congedo, M., Barachant, A., & Bhatia, R. (2017). Riemannian geometry for EEG-based brain-computer interfaces: A primer and a review. *Brain-Computer Interfaces*, 4(3), 155–174. https://doi.org/10.1080/2326263X.2017.1297192"),
    ("Delorme & Makeig, 2004", "Delorme, A., & Makeig, S. (2004). EEGLAB: An open source toolbox for analysis of single-trial EEG dynamics including independent component analysis. *Journal of Neuroscience Methods*, 134(1), 9–21. https://doi.org/10.1016/j.jneumeth.2003.10.009"),
    ("DerSimonian & Laird, 1986", "DerSimonian, R., & Laird, N. (1986). Meta-analysis in clinical trials. *Controlled Clinical Trials*, 7(3), 177–188. https://doi.org/10.1016/0197-2456(86)90046-2"),
    ("Dimitriadis et al., 2017a", "Dimitriadis, S. I., Antonakakis, M., Simos, P., Fletcher, J. M., & Papanicolaou, A. C. (2017a). Data-driven topological filtering based on orthogonal minimal spanning trees: Application to multigroup magnetoencephalography resting-state connectivity. *Brain Connectivity*, 7(10), 661–670. https://doi.org/10.1089/brain.2017.0512"),
    ("Dimitriadis et al., 2017b", "Dimitriadis, S. I., Salis, C., Tarnanas, I., & Linden, D. E. J. (2017b). Topological filtering of dynamic functional brain networks unfolds informative chronnectomics: A novel data-driven thresholding scheme based on orthogonal minimal spanning trees (OMSTs). *Frontiers in Neuroinformatics*, 11, 28. https://doi.org/10.3389/fninf.2017.00028"),
    ("Donoghue et al., 2020", "Donoghue, T., Haller, M., Peterson, E. J., Varma, P., Sebastian, P., Gao, R., Noto, T., Lara, A. H., Wallis, J. D., Knight, R. T., Shestyuk, A., & Voytek, B. (2020). Parameterizing neural power spectra into periodic and aperiodic components. *Nature Neuroscience*, 23(12), 1655–1665. https://doi.org/10.1038/s41593-020-00744-x"),
    ("Donoghue et al., 2022", "Donoghue, T., Schaworonkow, N., & Voytek, B. (2022). Methodological considerations for studying neural oscillations. *European Journal of Neuroscience*, 55(11–12), 3502–3527. https://doi.org/10.1111/ejn.15361"),
    ("Finelli et al., 2000", "Finelli, L. A., Baumann, H., Borbély, A. A., & Achermann, P. (2000). Dual electroencephalogram markers of human sleep homeostasis: Correlation between theta activity in waking and slow-wave activity in sleep. *Neuroscience*, 101(3), 523–529. https://doi.org/10.1016/s0306-4522(00)00409-7"),
    ("Fries, 2005", "Fries, P. (2005). A mechanism for cognitive dynamics: Neuronal communication through coherence. *Trends in Cognitive Sciences*, 9(10), 474–480. https://doi.org/10.1016/j.tics.2005.08.011"),
    ("Gao et al., 2017", "Gao, R., Peterson, E. J., & Voytek, B. (2017). Inferring synaptic excitation/inhibition balance from field potentials. *NeuroImage*, 158, 70–78. https://doi.org/10.1016/j.neuroimage.2017.06.078"),
    ("Gemein et al., 2020", "Gemein, L. A. W., Schirrmeister, R. T., Chrabąszcz, P., Wilson, D., Boedecker, J., Schulze-Bonhage, A., Hutter, F., & Ball, T. (2020). Machine-learning-based diagnostics of EEG pathology. *NeuroImage*, 220, 117021. https://doi.org/10.1016/j.neuroimage.2020.117021"),
    ("George et al., 2013", "George, J. S., Strunk, J., Mak-McCully, R., Houser, M., Poizner, H., & Aron, A. R. (2013). Dopaminergic therapy in Parkinson's disease decreases cortical beta band coherence in the resting state and increases beta coherence during motor control. *NeuroImage: Clinical*, 3, 261–270. https://doi.org/10.1016/j.nicl.2013.07.013"),
    ("Gerster et al., 2022", "Gerster, M., Waterstraat, G., Litvak, V., Lehnertz, K., Schnitzler, A., Florin, E., Curio, G., & Nikulin, V. (2022). Separating neural oscillations from aperiodic 1/f activity: Challenges and recommendations. *Neuroinformatics*, 20(4), 991–1012. https://doi.org/10.1007/s12021-022-09581-8"),
    ("Gramfort et al., 2013", "Gramfort, A., Luessi, M., Larson, E., Engemann, D. A., Strohmeier, D., Brodbeck, C., Goj, R., Jas, M., Brooks, T., Parkkonen, L., & Hämäläinen, M. (2013). MEG and EEG data analysis with MNE-Python. *Frontiers in Neuroscience*, 7, 267. https://doi.org/10.3389/fnins.2013.00267"),
    ("Hartung & Knapp, 2001", "Hartung, J., & Knapp, G. (2001). On tests of the overall treatment effect in meta-analysis with normally distributed responses. *Statistics in Medicine*, 20(12), 1771–1782. https://doi.org/10.1002/sim.791"),
    ("Holm, 1979", "Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70."),
    ("Jaworska et al., 2012", "Jaworska, N., Blier, P., Fusee, W., & Knott, V. (2012). Alpha power, alpha asymmetry and anterior cingulate cortex activity in depressed males and females. *Journal of Psychiatric Research*, 46(11), 1483–1491. https://doi.org/10.1016/j.jpsychires.2012.08.003"),
    ("Kapur et al., 2012", "Kapur, S., Phillips, A. G., & Insel, T. R. (2012). Why has it taken so long for biological psychiatry to develop clinical tests and what to do about it? *Molecular Psychiatry*, 17(12), 1174–1179. https://doi.org/10.1038/mp.2012.105"),
    ("Kipf & Welling, 2017", "Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. *Proceedings of the 5th International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1609.02907"),
    ("Knott et al., 2001", "Knott, V., Mahoney, C., Kennedy, S., & Evans, K. (2001). EEG power, frequency, asymmetry and coherence in male depression. *Psychiatry Research: Neuroimaging*, 106(2), 123–140. https://doi.org/10.1016/s0925-4927(00)00080-9"),
    ("Lakens, 2017", "Lakens, D. (2017). Equivalence tests: A practical primer for t tests, correlations, and meta-analyses. *Social Psychological and Personality Science*, 8(4), 355–362. https://doi.org/10.1177/1948550617697177"),
    ("Lawhern et al., 2018", "Lawhern, V. J., Solon, A. J., Waytowich, N. R., Gordon, S. M., Hung, C. P., & Lance, B. J. (2018). EEGNet: A compact convolutional neural network for EEG-based brain–computer interfaces. *Journal of Neural Engineering*, 15(5), 056013. https://doi.org/10.1088/1741-2552/aace8c"),
    ("Little et al., 2017", "Little, M. A., Varoquaux, G., Saeb, S., Lonini, L., Jayaraman, A., Mohr, D. C., & Kording, K. P. (2017). Using and understanding cross-validation strategies: Perspectives on Saeb et al. *GigaScience*, 6(5), gix020. https://doi.org/10.1093/gigascience/gix020"),
    ("Lopes da Silva, 2013", "Lopes da Silva, F. H. (2013). EEG and MEG: Relevance to neuroscience. *Neuron*, 80(5), 1112–1128. https://doi.org/10.1016/j.neuron.2013.10.017"),
    ("Mahato & Paul, 2020", "Mahato, S., & Paul, S. (2020). Classification of depression patients and normal subjects based on electroencephalogram (EEG) signal using alpha power and theta asymmetry. *Journal of Medical Systems*, 44(1), 28. https://doi.org/10.1007/s10916-019-1486-z"),
    ("Miltiadous et al., 2023", "Miltiadous, A., Tzimourta, K. D., Afrantou, T., Ioannidis, P., Grigoriadis, N., Tsalikakis, D. G., Angelidis, P., Tsipouras, M. G., Glavas, E., Giannakeas, N., & Tzallas, A. T. (2023). A dataset of scalp EEG recordings of Alzheimer's disease, frontotemporal dementia and healthy subjects from routine EEG. *Data*, 8(6), 95. https://doi.org/10.3390/data8060095 (Dataset: OpenNeuro ds004504, https://doi.org/10.18112/openneuro.ds004504.v1.0.6)"),
    ("Mitchell et al., 2008", "Mitchell, D. J., McNaughton, N., Flanagan, D., & Kirk, I. J. (2008). Frontal-midline theta from the perspective of hippocampal 'theta'. *Progress in Neurobiology*, 86(3), 156–185. https://doi.org/10.1016/j.pneurobio.2008.09.005"),
    ("Mumtaz et al., 2017", "Mumtaz, W., Xia, L., Ali, S. S. A., Yasin, M. A. M., Hussain, M., & Malik, A. S. (2017). Electroencephalogram (EEG)-based computer-aided technique to diagnose major depressive disorder (MDD). *Biomedical Signal Processing and Control*, 31, 108–115. https://doi.org/10.1016/j.bspc.2016.07.006 (Dataset: Figshare 4244171, https://doi.org/10.6084/m9.figshare.4244171.v5)"),
    ("Nadeau & Bengio, 2003", "Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3), 239–281. https://doi.org/10.1023/A:1024068626366"),
    ("Newson & Thiagarajan, 2019", "Newson, J. J., & Thiagarajan, T. C. (2019). EEG frequency bands in psychiatric disorders: A review of resting state studies. *Frontiers in Human Neuroscience*, 12, 521. https://doi.org/10.3389/fnhum.2018.00521"),
    ("Nunez & Srinivasan, 2006", "Nunez, P. L., & Srinivasan, R. (2006). *Electric Fields of the Brain: The Neurophysics of EEG* (2nd ed.). Oxford University Press."),
    ("Olbrich & Arns, 2013", "Olbrich, S., & Arns, M. (2013). EEG biomarkers in major depressive disorder: Discriminative power and prediction of treatment response. *International Review of Psychiatry*, 25(5), 604–618. https://doi.org/10.3109/09540261.2013.816269"),
    ("Rockhill et al., 2020", "Rockhill, A. P., Jackson, N., George, J., Aron, A., & Swann, N. C. (2020). UC San Diego Resting State EEG Data from Patients with Parkinson's Disease. *OpenNeuro*, ds002778. https://doi.org/10.18112/openneuro.ds002778.v1.0.5"),
    ("Roy et al., 2019", "Roy, Y., Banville, H., Albuquerque, I., Gramfort, A., Falk, T. H., & Faubert, J. (2019). Deep learning-based electroencephalography analysis: A systematic review. *Journal of Neural Engineering*, 16(5), 051001. https://doi.org/10.1088/1741-2552/ab260c"),
    ("Rubinov & Sporns, 2010", "Rubinov, M., & Sporns, O. (2010). Complex network measures of brain connectivity: Uses and interpretations. *NeuroImage*, 52(3), 1059–1069. https://doi.org/10.1016/j.neuroimage.2009.10.003"),
    ("Rutherford et al., 2022", "Rutherford, S., Kia, S. M., Wolfers, T., Fraza, C., Zabihi, M., Dinga, R., Berthet, P., Worker, A., Verdi, S., Ruhe, H. G., Beckmann, C. F., & Marquand, A. F. (2022). The normative modeling framework for computational psychiatry. *Nature Protocols*, 17(7), 1711–1734. https://doi.org/10.1038/s41596-022-00696-5"),
    ("Saeb et al., 2017", "Saeb, S., Lonini, L., Jayaraman, A., Mohr, D. C., & Kording, K. P. (2017). The need to approximate the use-case in clinical machine learning. *GigaScience*, 6(5), gix019. https://doi.org/10.1093/gigascience/gix019"),
    ("Saeedi et al., 2021", "Saeedi, A., Saeedi, M., Maghsoudi, A., & Shalbaf, A. (2021). Major depressive disorder diagnosis based on effective connectivity in EEG signals: A convolutional neural network and long short-term memory approach. *Cognitive Neurodynamics*, 15(2), 239–252. https://doi.org/10.1007/s11571-020-09619-0"),
    ("Scheinost et al., 2019", "Scheinost, D., Noble, S., Horien, C., Greene, A. S., Lake, E. M. R., Salehi, M., Gao, S., Shen, X., O'Connor, D., Barron, D. S., Yip, S. W., Rosenberg, M. D., & Constable, R. T. (2019). Ten simple rules for predictive modeling of individual differences in neuroimaging. *NeuroImage*, 193, 35–45. https://doi.org/10.1016/j.neuroimage.2019.02.057"),
    ("Schirrmeister et al., 2017", "Schirrmeister, R. T., Springenberg, J. T., Fiederer, L. D. J., Glasstetter, M., Eggensperger, K., Tangermann, M., Hutter, F., Burgard, W., & Ball, T. (2017). Deep learning with convolutional neural networks for EEG decoding and visualization. *Human Brain Mapping*, 38(11), 5391–5420. https://doi.org/10.1002/hbm.23730"),
    ("Schuirmann, 1987", "Schuirmann, D. J. (1987). A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics*, 15(6), 657–680. https://doi.org/10.1007/BF01068419"),
    ("Singh et al., 2023", "Singh, A., Cole, R., Espinoza, A., Cavanagh, J., & Narayanan, N. (2023). Rest eyes open (Version v1.0.0) [Data set]. *OpenNeuro*, ds004584. https://doi.org/10.18112/openneuro.ds004584.v1.0.0"),
    ("Stam, 2010", "Stam, C. J. (2010). Use of magnetoencephalography (MEG) to study functional brain networks in neurodegenerative disorders. *Journal of the Neurological Sciences*, 289(1–2), 128–134. https://doi.org/10.1016/j.jns.2009.08.028"),
    ("Stam, 2014", "Stam, C. J. (2014). Modern network science of neurological disorders. *Nature Reviews Neuroscience*, 15(10), 683–695. https://doi.org/10.1038/nrn3801"),
    ("Stam et al., 2007", "Stam, C. J., Nolte, G., & Daffertshofer, A. (2007). Phase lag index: Assessment of functional connectivity from multi-channel EEG and MEG with diminished bias from common sources. *Human Brain Mapping*, 28(11), 1178–1193. https://doi.org/10.1002/hbm.20346"),
    ("Stoffers et al., 2007", "Stoffers, D., Bosboom, J. L. W., Deijen, J. B., Wolters, E. C., Berendse, H. W., & Stam, C. J. (2007). Slowing of oscillatory brain activity is a stable characteristic of Parkinson's disease without dementia. *Brain*, 130(7), 1847–1860. https://doi.org/10.1093/brain/awm034"),
    ("Varoquaux, 2018", "Varoquaux, G. (2018). Cross-validation failure: Small sample sizes lead to large error bars. *NeuroImage*, 180, 68–77. https://doi.org/10.1016/j.neuroimage.2017.06.061"),
    ("Vinck et al., 2011", "Vinck, M., Oostenveld, R., van Wingerden, M., Battaglia, F., & Pennartz, C. M. A. (2011). An improved index of phase-synchronization for electrophysiological data in the presence of volume-conduction, noise and sample-size bias. *NeuroImage*, 55(4), 1548–1565. https://doi.org/10.1016/j.neuroimage.2011.01.055"),
    ("von Hippel, 2015", "von Hippel, P. T. (2015). The heterogeneity statistic I2 can be biased in small meta-analyses. *BMC Medical Research Methodology*, 15, 35. https://doi.org/10.1186/s12874-015-0024-z"),
    ("Voytek et al., 2015", "Voytek, B., Kramer, M. A., Case, J., Lepage, K. Q., Tempesta, Z. R., Knight, R. T., & Gazzaley, A. (2015). Age-related changes in 1/f neural electrophysiological noise. *Journal of Neuroscience*, 35(38), 13257–13265. https://doi.org/10.1523/JNEUROSCI.2332-14.2015"),
    ("Wolfers et al., 2018", "Wolfers, T., Doan, N. T., Kaufmann, T., Alnæs, D., Moberget, T., Agartz, I., Buitelaar, J. K., Ueland, T., Melle, I., Franke, B., Andreassen, O. A., Beckmann, C. F., Westlye, L. T., & Marquand, A. F. (2018). Mapping the heterogeneous phenotype of schizophrenia and bipolar disorder using normative models. *JAMA Psychiatry*, 75(11), 1146–1155. https://doi.org/10.1001/jamapsychiatry.2018.2467"),
    ("Xiang et al., 2024", "Xiang, C., Fan, X., Bai, D., Lv, K., & Lei, X. (2024). A resting-state EEG dataset for sleep deprivation. *Scientific Data*, 11, 427. https://doi.org/10.1038/s41597-024-03268-2 (Dataset: OpenNeuro ds004902, https://doi.org/10.18112/openneuro.ds004902.v1.1.0)"),
]


def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "—"
    if p < 1e-4:
        exp = int(np.floor(np.log10(max(p, 1e-300))))
        mant = p / (10.0 ** exp)
        return f"{mant:.2f} × 10^{exp}"
    return f"{p:.4f}"


def fmt_sig(p: float) -> str:
    if pd.isna(p):
        return "ns"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def strip_md_bold(s: str) -> str:
    return str(s).replace("**", "").strip()


# ==============================================================================
# OOXML Document Styling Helpers (Fixed-Width Tables + Clean Single Page Footer)
# ==============================================================================
def add_continuous_line_numbering(doc):
    for section in doc.sections:
        sectPr = section._sectPr
        lnNumType = OxmlElement("w:lnNumType")
        lnNumType.set(qn("w:countBy"), "1")
        lnNumType.set(qn("w:restart"), "continuous")
        sectPr.append(lnNumType)


def _compute_col_widths_dxa(col_count: int, total_dxa: int = 9020) -> list[int]:
    """Allocate generous width to Column 1 (Study/Contrast) so row labels never stack on standard A4 (6.27 in / 9020 dxa body)."""
    if col_count <= 1:
        return [total_dxa]
    if col_count == 2:
        return [int(total_dxa * 0.36), total_dxa - int(total_dxa * 0.36)]
    if col_count <= 6:
        c0 = 2600
    elif col_count <= 8:
        c0 = 2300
    else:
        c0 = 2100
    rem = total_dxa - c0
    cw = rem // (col_count - 1)
    widths = [c0] + [cw] * (col_count - 1)
    widths[0] += total_dxa - sum(widths)
    return widths


def apply_three_line_table_styling(tbl):
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    for tag in ("w:tblBorders", "w:tblLayout", "w:tblW"):
        for existing in tblPr.findall(qn(tag)):
            tblPr.remove(existing)
    tblPr.append(parse_xml('<w:tblW xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:w="9020" w:type="dxa"/>'))
    tblPr.append(parse_xml('<w:tblLayout xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:type="fixed"/>'))
    tblPr.append(parse_xml(r"""
        <w:tblBorders xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
            <w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>
            <w:left w:val="none"/><w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>
            <w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>
        </w:tblBorders>
    """))

    col_count = len(tbl.rows[0].cells) if tbl.rows else len(tbl.columns)
    widths = _compute_col_widths_dxa(col_count, 9020)

    tblGrid = tbl._tbl.tblGrid
    if tblGrid is not None:
        for gc in list(tblGrid):
            tblGrid.remove(gc)
        for w_dxa in widths:
            tblGrid.append(parse_xml(f'<w:gridCol xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:w="{w_dxa}"/>'))

    is_wide = col_count >= 8
    hdr_pt, data_pt = (Pt(8.2), Pt(7.8)) if is_wide else (Pt(9.0), Pt(8.6))
    line_sp, sp_pad = (1.05, Pt(1.5)) if is_wide else (1.12, Pt(2.0))

    for r_idx, row in enumerate(tbl.rows):
        trPr = row._tr.get_or_add_trPr()
        if trPr.find(qn("w:cantSplit")) is None:
            trPr.append(parse_xml(r'<w:cantSplit xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>'))
        if r_idx == 0 and trPr.find(qn("w:tblHeader")) is None:
            trPr.append(parse_xml(r'<w:tblHeader xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>'))
        for c_idx, cell in enumerate(row.cells):
            tcPr = cell._tc.get_or_add_tcPr()
            for existing in tcPr.findall(qn("w:tcW")):
                tcPr.remove(existing)
            w_val = widths[c_idx] if c_idx < len(widths) else widths[-1]
            tcPr.append(parse_xml(f'<w:tcW xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:w="{w_val}" w:type="dxa"/>'))

    if len(tbl.rows) > 0:
        for cell in tbl.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            for existing in tcPr.findall(qn("w:tcBorders")):
                tcPr.remove(existing)
            tcPr.append(parse_xml(r"""
                <w:tcBorders xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
                    <w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>
                    <w:top w:val="none"/><w:left w:val="none"/><w:right w:val="none"/>
                </w:tcBorders>
            """))
            for cp in cell.paragraphs:
                pPr = cp._p.get_or_add_pPr()
                if pPr.find(qn("w:noLnn")) is None:
                    pPr.append(parse_xml(r'<w:noLnn xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>'))
                cp.paragraph_format.line_spacing = line_sp
                cp.paragraph_format.space_before = sp_pad
                cp.paragraph_format.space_after = sp_pad
                for r in cp.runs:
                    r.font.name = "Times New Roman"
                    r.font.size = hdr_pt
                    r.font.bold = True
                    r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    for row in tbl.rows[1:]:
        for cell in row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            for existing in tcPr.findall(qn("w:tcBorders")):
                tcPr.remove(existing)
            tcPr.append(parse_xml(r"""
                <w:tcBorders xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
                    <w:top w:val="none"/><w:left w:val="none"/>
                    <w:bottom w:val="none"/><w:right w:val="none"/>
                </w:tcBorders>
            """))
            for cp in cell.paragraphs:
                pPr = cp._p.get_or_add_pPr()
                if pPr.find(qn("w:noLnn")) is None:
                    pPr.append(parse_xml(r'<w:noLnn xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>'))
                cp.paragraph_format.line_spacing = line_sp
                cp.paragraph_format.space_before = sp_pad
                cp.paragraph_format.space_after = sp_pad
                for r in cp.runs:
                    r.font.name = "Times New Roman"
                    r.font.size = data_pt
                    r.font.color.rgb = RGBColor(0x11, 0x18, 0x27)


def add_footer_page_numbering(doc):
    """Add a single clean centered OOXML PAGE field without non-existent Footer pStyle or empty runs."""
    for idx, s in enumerate(doc.sections):
        if idx > 0:
            s.footer.is_linked_to_previous = True
            continue
        s.footer.is_linked_to_previous = False
        footer = s.footer
        for ep in list(footer.paragraphs)[1:]:
            ep._element.getparent().remove(ep._element)
        p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        for child in list(p._p):
            p._p.remove(child)
        pPr = p._p.get_or_add_pPr()
        pPr.append(parse_xml('<w:jc xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:val="center"/>'))
        rPr = '<w:rPr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="20"/><w:color w:val="475569"/></w:rPr>'
        for frag in [
            f'<w:r xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">{rPr}<w:fldChar w:fldCharType="begin"/></w:r>',
            f'<w:r xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">{rPr}<w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>',
            f'<w:r xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">{rPr}<w:fldChar w:fldCharType="separate"/></w:r>',
            f'<w:r xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">{rPr}<w:fldChar w:fldCharType="end"/></w:r>',
        ]:
            p._p.append(parse_xml(frag))


def style_submission_doc(doc_path: Path, is_main: bool = False):
    doc = docx.Document(doc_path)
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    doc.core_properties.comments = ""
    for s in doc.sections:
        s.page_width = Inches(8.27); s.page_height = Inches(11.69)
        s.top_margin = Inches(1.0); s.bottom_margin = Inches(1.0)
        s.left_margin = Inches(1.0); s.right_margin = Inches(1.0)
    if is_main:
        add_continuous_line_numbering(doc)
    add_footer_page_numbering(doc)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(0x11, 0x18, 0x27)

    in_references = False
    for p in doc.paragraphs:
        txt = p.text.strip()
        if is_main:
            p.paragraph_format.line_spacing = 1.35
        if p.style.name.startswith("Heading 1"):
            in_references = False
            p.paragraph_format.space_before = Pt(14); p.paragraph_format.space_after = Pt(6)
            for r in p.runs:
                r.font.name = "Times New Roman"; r.font.size = Pt(14); r.font.bold = True; r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        elif p.style.name.startswith("Heading 2"):
            in_references = (txt == "References")
            p.paragraph_format.space_before = Pt(11); p.paragraph_format.space_after = Pt(4)
            for r in p.runs:
                r.font.name = "Times New Roman"; r.font.size = Pt(12); r.font.bold = True; r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        elif p.style.name.startswith("Heading 3"):
            p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(3)
            for r in p.runs:
                r.font.name = "Times New Roman"; r.font.size = Pt(11); r.font.bold = True; r.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
        elif in_references and re.search(r"\((?:19|20)\d{2}[a-z]?\)\.", txt):
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.first_line_indent = Inches(-0.35)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(3)
            for r in p.runs:
                r.font.name = "Times New Roman"; r.font.size = Pt(10)

    for tbl in doc.tables:
        apply_three_line_table_styling(tbl)
    doc.save(doc_path)


def patch_settings(docx_path: Path):
    math_ns = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'
    math_pr = (
        '<m:mathPr><m:mathFont m:val="Cambria Math"/><m:brkBin m:val="before"/>'
        '<m:brkBinSub m:val="--"/><m:smallFrac m:val="0"/><m:dispDef/>'
        '<m:lMargin m:val="0"/><m:rMargin m:val="0"/><m:defJc m:val="centerGroup"/>'
        '<m:wrapIndent m:val="1440"/><m:intLim m:val="subSup"/><m:naryLim m:val="undOvr"/></m:mathPr>'
    )
    with zipfile.ZipFile(docx_path, "r") as z_in:
        contents = {item.filename: z_in.read(item.filename) for item in z_in.infolist()}
    settings_xml = contents["word/settings.xml"].decode("utf-8")
    if "xmlns:m=" not in settings_xml:
        settings_xml = re.sub(r"(<w:settings [^>]*)(>)", r"\1 " + math_ns + r"\2", settings_xml, count=1)
    if "<m:mathPr>" not in settings_xml:
        open_end = settings_xml.find(">", settings_xml.find("<w:settings")) + 1
        settings_xml = settings_xml[:open_end] + math_pr + settings_xml[open_end:]
    contents["word/settings.xml"] = settings_xml.encode("utf-8")
    with zipfile.ZipFile(docx_path, "w", zipfile.ZIP_DEFLATED) as z_out:
        for fname, data in contents.items():
            z_out.writestr(fname, data)


def add_markdown_sub_sup(s: str) -> str:
    """Convert statistical and parameter notation to Markdown ~sub~/^sup^ strictly outside code/LaTeX/URL spans."""
    token_re = re.compile(r"(```[\s\S]*?```|`[^`\n]+`|\$\$[\s\S]*?\$\$|\$[^$\n]+?\$|https?://[^\s\)\]]+)")

    def _conv(seg: str) -> str:
        seg = re.sub(r"\b10\^(-?\d+)\b(?!\^)", r"10^\1^", seg)
        seg = re.sub(r"\bP_train\^\((-?[^)]+)\)", r"*P*~train~^\1^", seg)
        seg = re.sub(r"\bP_tr\^\((-?[^)]+)\)", r"*P*~tr~^\1^", seg)
        seg = re.sub(r"\bX\^T\b(?!\^)", r"*X*^T^", seg)
        seg = re.sub(r"\bd_RE\b(?!~)", r"*d*~RE~", seg)
        seg = re.sub(r"\bd_theta\b(?!~)", r"*d*~θ~", seg)
        seg = re.sub(r"\bd_z\b(?!~)", r"*d*~z~", seg)
        seg = re.sub(r"\bp_HKSJ\b(?!~)", r"*p*~HKSJ~", seg)
        seg = re.sub(r"\bp_max\b(?!~)", r"*p*~max~", seg)
        seg = re.sub(r"\bp_perm\b(?!~)", r"*p*~perm~", seg)
        seg = re.sub(r"\bp_adj\b(?!~)", r"*p*~adj~", seg)
        seg = re.sub(r"\bq_50\b(?!~)", r"*q*~50~", seg)
        seg = re.sub(r"\bq_10\b(?!~)", r"*q*~10~", seg)
        seg = re.sub(r"\br_chi\b(?!~)", r"*r*~χ~", seg)
        seg = re.sub(r"\br_χ\b(?!~)", r"*r*~χ~", seg)
        seg = re.sub(r"\br_theta\b(?!~)", r"*r*~θ~", seg)
        seg = re.sub(r"\br_θ\b(?!~)", r"*r*~θ~", seg)
        seg = re.sub(r"\bχ_OLS\b(?!~)", r"*χ*~OLS~", seg)
        seg = re.sub(r"\bχ_sp\b(?!~)", r"*χ*~sp~", seg)
        seg = re.sub(r"\bλ_min\b(?!~)", r"*λ*~min~", seg)
        seg = re.sub(r"1/f\^(?:chi|χ)\^?", r"1/*f*^χ^", seg)
        seg = re.sub(r"\bI_19\b(?!~)", r"*I*~19~", seg)
        seg = re.sub(r"\bSE_NB\b(?!~)", r"*SE*~NB~", seg)
        seg = re.sub(r"\bSE_RE\b(?!~)", r"*SE*~RE~", seg)
        seg = re.sub(r"\blog10\b(?!~)", r"log~10~", seg)
        return seg

    parts = token_re.split(s)
    return "".join(chunk if idx % 2 == 1 else _conv(chunk) for idx, chunk in enumerate(parts))



def normalize_docx_fonts(path: Path) -> None:
    """Force one type family (Times New Roman) across body, tables, and inline code."""
    tmp = path.with_suffix(".tmp.docx")
    with zipfile.ZipFile(path, "r") as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/styles.xml":
                txt = data.decode("utf-8")
                txt = re.sub(
                    r'<w:docDefaults>.*?</w:docDefaults>',
                    '<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Times New Roman" '
                    'w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="SimSun"/>'
                    '<w:sz w:val="24"/><w:szCs w:val="24"/>'
                    '<w:lang w:bidi="ar-SA" w:eastAsia="zh-CN" w:val="en-US"/></w:rPr></w:rPrDefault>'
                    '<w:pPrDefault><w:pPr><w:spacing w:after="200"/></w:pPr></w:pPrDefault></w:docDefaults>',
                    txt, flags=re.S)
                txt = re.sub(r'w:ascii="Consolas"', 'w:ascii="Times New Roman"', txt)
                txt = re.sub(r'w:hAnsi="Consolas"', 'w:hAnsi="Times New Roman"', txt)
                txt = txt.replace('<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>',
                                  '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>')
                data = txt.encode("utf-8")
            elif item.filename == "word/document.xml":
                txt = data.decode("utf-8")
                txt = re.sub(r'w:ascii="Consolas"', 'w:ascii="Times New Roman"', txt)
                txt = re.sub(r'w:hAnsi="Consolas"', 'w:hAnsi="Times New Roman"', txt)
                txt = re.sub(r'w:asciiTheme="minorHAnsi"', 'w:ascii="Times New Roman"', txt)
                data = txt.encode("utf-8")
            zout.writestr(item, data)
    tmp.replace(path)


def assert_no_file_identifiers(md_text: str) -> None:
    """Fail the build if the main manuscript embeds a filename or repo-internal path."""
    patterns = [r"\b[\w\-]+?\.(?:py|csv|tsv|json|txt|cff|xlsx|md|docx|edf|bdf|fif|mat|npy|zip|h5)\b",
                r"\b(?:scripts|src|release_artifacts|manuscript|submission_Neuroinformatics)/",
                r"`?requirements_lock"]
    hits = []
    for pat in patterns:
        hits.extend(m.group(0) for m in re.finditer(pat, md_text, flags=re.I))
    assert not hits, f"File-level identifiers found in main manuscript: {sorted(set(hits))}"

def md_to_docx(md_path: Path, docx_path: Path, is_main: bool = False):
    scratch_dir = Path("/Users/tan/.gemini/antigravity/scratch")
    scratch_dir.mkdir(parents=True, exist_ok=True)
    proc_md = scratch_dir / f"{md_path.stem}_docx_proc.md"
    raw_txt = md_path.read_text(encoding="utf-8")
    proc_md.write_text(add_markdown_sub_sup(raw_txt), encoding="utf-8")
    res_path = f"{MANUSCRIPT_DIR}:{REPORTS_DIR}"
    cmd = ["pandoc", str(proc_md), f"--resource-path={res_path}", "-f", "markdown+tex_math_dollars", "-t", "docx", "-o", str(docx_path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Pandoc failed for {md_path.name}:\n{res.stderr}")
    style_submission_doc(docx_path, is_main=is_main)
    patch_settings(docx_path)
    normalize_docx_fonts(docx_path)


def md_to_pdf_via_chrome(md_path: Path, pdf_path: Path, is_main: bool = False):
    """Render Main Manuscript or Online Resource 1 Markdown to a cleanly typeset Springer A4 PDF via Pandoc MathML + Chrome."""
    scratch_dir = Path("/Users/tan/.gemini/antigravity/scratch")
    scratch_dir.mkdir(parents=True, exist_ok=True)
    md_pdf_tmp = scratch_dir / f"{md_path.stem}_pdf.md"
    md_txt = md_path.read_text(encoding="utf-8")
    # Strip explicit {width=...} Pandoc attribute when rendering Chrome PDF (CSS max-width handles scaling cleanly)
    md_txt = re.sub(r"(\!\[[^\]]*\]\([^)]+\))\{width=[^}]+\}", r"\1", md_txt)
    md_txt = add_markdown_sub_sup(md_txt)
    md_pdf_tmp.write_text(md_txt, encoding="utf-8")
    html_tmp = scratch_dir / f"{md_path.stem}.html"
    res_path = f"{MANUSCRIPT_DIR}:{REPORTS_DIR}"
    cmd = [
        "pandoc", str(md_pdf_tmp), f"--resource-path={res_path}",
        "--standalone", "--embed-resources", "--mathml",
        "-f", "markdown+tex_math_dollars", "-t", "html5", "-o", str(html_tmp),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Pandoc HTML failed for {md_path.name}:\n{res.stderr}")

    body_pt = "10.5pt" if is_main else "9.5pt"
    body_lh = "1.42" if is_main else "1.38"
    page_m = "0.75in 0.70in" if is_main else "0.55in 0.50in"
    css = f"""
    <style>
      @page {{ size: A4; margin: {page_m}; }}
      body {{ font-family: "Times New Roman", Times, Georgia, serif; font-size: {body_pt}; line-height: {body_lh}; color: #111827; max-width: 100%; }}
      h1 {{ font-size: 14pt; color: #0f172a; border-bottom: 1.5px solid #cbd5e1; padding-bottom: 4px; }}
      h2 {{ font-size: 11.5pt; color: #1e293b; margin-top: 16px; page-break-after: avoid; }}
      h3 {{ font-size: 10pt; color: #1e293b; margin-top: 12px; page-break-after: avoid; }}
      h4 {{ font-size: 9.5pt; color: #334155; margin-top: 8px; page-break-after: avoid; }}
      math[display="block"] {{ margin: 10px auto; font-size: 10.5pt; }}
      img {{ max-width: 100%; height: auto; display: block; margin: 6px auto; page-break-inside: avoid; }}
      table {{ width: 100%; border-collapse: collapse; margin: 6px 0 12px 0; font-size: 7.4pt; page-break-inside: auto; }}
      thead {{ display: table-header-group; }}
      tr {{ page-break-inside: avoid; }}
      th, td {{ border: none; padding: 3px 4px; text-align: center; vertical-align: middle; }}
      th:first-child, td:first-child {{ text-align: left; }}
      thead tr {{ border-top: 1.5px solid #000; border-bottom: 0.8px solid #000; font-weight: bold; }}
      tbody tr:last-child {{ border-bottom: 1.5px solid #000; }}
      code {{ font-family: "Times New Roman", Times, serif; font-style: italic; font-size: {body_pt}; color: #111827; }}
      hr {{ border: 0; border-top: 1px solid #cbd5e1; margin: 12px 0; }}
    </style>
    """
    raw_html = html_tmp.read_text(encoding="utf-8")
    if is_main:
        assert "<math " in raw_html, "Expected MathML <math> elements in Main HTML!"
    assert "$$" not in raw_html, "Found raw $$ LaTeX delimiter in generated HTML!"
    html_txt = raw_html.replace("</head>", css + "\n</head>", 1)
    html_tmp.write_text(html_txt, encoding="utf-8")

    pdf_cmd = [
        str(CHROME_BIN), "--headless", "--disable-gpu", "--no-sandbox",
        "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", html_tmp.as_uri(),
    ]
    pres = subprocess.run(pdf_cmd, capture_output=True, text=True)
    if pres.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Chrome PDF export failed:\n{pres.stderr}")


def load_all_benchmark_data() -> dict:
    with open(REPORTS_DIR / "master_results.json", encoding="utf-8") as f:
        master = json.load(f)
    with open(REPORTS_DIR / "real_permutation_distributions.json", encoding="utf-8") as f:
        perms = json.load(f)
    with open(REPORTS_DIR / "extra_biophysics_summary.json", encoding="utf-8") as f:
        extra_bio = json.load(f)

    data = {
        "master": master, "perms": perms, "extra_bio": extra_bio,
        "fit": pd.read_csv(REPORTS_DIR / "specparam_fit_diagnostics_by_cohort.csv"),
        "gain_chk": pd.read_csv(REPORTS_DIR / "specparam_gain_invariance_check.csv"),
        "bio_wide": pd.read_csv(REPORTS_DIR / "ablation_specparam_vs_ols_biophysics_wide.csv"),
        "bio_ab": pd.read_csv(REPORTS_DIR / "ablation_specparam_vs_ols_biophysics.csv"),
        "boot_d": pd.read_csv(REPORTS_DIR / "ablation_specparam_vs_ols_bootstrap_deltas.csv"),
        "sim_mc": pd.read_csv(REPORTS_DIR / "synthetic_spectral_leakage_simulation.csv"),
        "meta": pd.read_csv(REPORTS_DIR / "meta_analysis_frontal_theta_polarity.csv"),
        "bio_exp": pd.read_csv(REPORTS_DIR / "multicohort_biophysical_effect_sizes_expanded.csv"),
        "f3f4": pd.read_csv(REPORTS_DIR / "biophysics_f3_fz_f4_sensitivity.csv"),
        "cls0": pd.read_csv(REPORTS_DIR / "multicohort_7cohort_extended_model_comparison.csv"),
        "mum_eo": pd.read_csv(REPORTS_DIR / "mumtaz_eo_model_comparison.csv"),
        "wilcoxon": pd.read_csv(REPORTS_DIR / "multicohort_wilcoxon_model_comparisons.csv"),
        "lofo": pd.read_csv(REPORTS_DIR / "multicohort_7cohort_feature_ablation.csv"),
        "hparam": pd.read_csv(REPORTS_DIR / "benchmark_gcn_hyperparameter_sensitivity.csv"),
        "rep10": pd.read_csv(REPORTS_DIR / "benchmark_repeated_10x5_summary.csv"),
        "pli_audit": pd.read_csv(REPORTS_DIR / "pli_spd_eigenvalue_audit.csv"),
        "pli_sum": pd.read_csv(REPORTS_DIR / "pli_spd_eigenvalue_summary.csv"),
        "riem": pd.read_csv(REPORTS_DIR / "benchmark_riemannian_tangent_space.csv"),
        "pd_tx": pd.read_csv(REPORTS_DIR / "cross_site_pd_transfer_benchmarks.csv"),
        "td_tx": pd.read_csv(REPORTS_DIR / "comprehensive_transdiagnostic_transfer_matrix.csv"),
        "gain_cal": pd.read_csv(REPORTS_DIR / "benchmark_gain_and_calibration_ablation.csv"),
        "leakage": pd.read_csv(REPORTS_DIR / "benchmark_leakage_ablation.csv"),
        "heur": pd.read_csv(REPORTS_DIR / "benchmark_heuristic_slowing.csv"),
        "reg": pd.read_csv(REPORTS_DIR / "multicohort_clinical_regression_benchmarks_v6.csv"),
        "ancova": pd.read_csv(REPORTS_DIR / "multicohort_age_ancova_complete.csv"),
        "anc_dur": pd.read_csv(REPORTS_DIR / "multicohort_age_and_duration_ancova.csv"),
        "med": pd.read_csv(REPORTS_DIR / "unm_ucsd_paired_medication_biophysics.csv"),
        "unm_sens": pd.read_csv(REPORTS_DIR / "unm_ec_vs_eo_sensitivity.csv"),
        "iapf": pd.read_csv(REPORTS_DIR / "iapf_biophysics_summary.csv"),
        "mum_conc": pd.read_csv(REPORTS_DIR / "mumtaz_ec_eo_concordance.csv"),
        "mum_tx": pd.read_csv(REPORTS_DIR / "mumtaz_eo_state_matched_transfer.csv"),
        "ep_audit": pd.read_csv(REPORTS_DIR / "cohort_epoch_duration_audit.csv"),
        "s1_omst": pd.read_csv(REPORTS_DIR / "table_s1_omst_channel_metrics.csv"),
        "mum_dups": pd.read_csv(REPORTS_DIR / "mumtaz_duplicate_edf_hashes.csv"),
        "mum_forensic": pd.read_csv(REPORTS_DIR / "study2_duplicate_and_batch_sensitivity.csv"),
        "s2_unfilt": pd.read_csv(REPORTS_DIR / "study2_unfiltered_psd_and_header_audit.csv"),
        "grid2d": pd.read_csv(REPORTS_DIR / "specparam_2d_window_grid_sensitivity.csv"),
        "fooof_eq": pd.read_csv(REPORTS_DIR / "fooof_v1_vs_specparam_v2_equivalence.csv"),
        # v6 & v7 sensitivity / remediation datasets
        "s7_pz": pd.read_csv(REPORTS_DIR / "study7_pz_car_sensitivity.csv"),
        "part_sess": pd.read_csv(REPORTS_DIR / "participant_vs_session_level_auc_10x5.csv"),
        "tost_v6": pd.read_csv(REPORTS_DIR / "tost_dependency_and_holm_sensitivity.csv"),
        "macro_v6": pd.read_csv(REPORTS_DIR / "macro_auc_study2_sensitivity.csv"),
        "scov_fm": pd.read_csv(REPORTS_DIR / "spatial_cov_foldwise_frechet_check.csv"),
        "s2_181": pd.read_csv(REPORTS_DIR / "study2_complete_181_file_accounting.csv"),
        "fooof_full": pd.read_csv(REPORTS_DIR / "fooof_v111_full13927_verification.csv"),
        "v7_tost": pd.read_csv(REPORTS_DIR / "v7_per_contrast_and_mixed_effects_tost.csv"),
        "v7_airm": pd.read_csv(REPORTS_DIR / "v7_airm_foldwise_riemannian_benchmark.csv"),
        "v7_deep": pd.read_csv(REPORTS_DIR / "v7_deep_baseline_and_tuned_gcn_10x5.csv"),
        "v7_lc": pd.read_csv(REPORTS_DIR / "v7_sample_size_learning_curves.csv"),
    }
    data["reg"]["cohort"] = data["reg"]["cohort"].apply(strip_md_bold)
    return data


# ==============================================================================
# Dynamic Main Tables Builders (Split Wide Tables + Disambiguated Regressions)
# ==============================================================================
def build_table_1(d: dict) -> str:
    fit_230 = d["fit"][d["fit"]["fit_window_hz"] == "2.0-30.0"].set_index("cohort_key")
    bio = d["bio_exp"]
    f3 = d["f3f4"].set_index("cohort")
    rows_cfg = [
        ("Study 1: Sleep Deprivation (N=71 pairs)", "Study 1: Acute Sleep Deprivation", "sleep_ds004902", "Paired t"),
        ("Study 2: Outpatient MDD EC (29 vs 27)†", "Study 2: Outpatient MDD", "mumtaz_ec", "Welch t"),
        ("Study 3: Univ. Depression (44 vs 75)", "Study 3: Univ. Depression Screening", "cavanagh_ds003478", "Welch t"),
        ("Study 4: UCSD PD SubjMean (15 vs 16)", "Study 4: UCSD Parkinson All", "ucsd_ds002778", "Welch t"),
        ("Study 5a: Dementia AD (36 vs 29)", "Study 5a: Alzheimer's Disease (AD)", "dementia_ds004504", "Welch t"),
        ("Study 5b: Dementia FTD (23 vs 29)", "Study 5b: Frontotemporal Dementia (FTD)", "dementia_ds004504", "Welch t"),
        ("Study 5c: Dementia All (59 vs 29)", "Study 5c: Clinical Dementia (All)", "dementia_ds004504", "Welch t"),
        ("Study 6a: UNM PD-OFF EO (25 vs 25)", "Study 6a: UNM Parkinson OFF", "unm_ds003490", "Welch t"),
        ("Study 6b: UNM PD-ON EO (25 vs 25)", "Study 6b: UNM Parkinson ON", "unm_ds003490", "Welch t"),
        ("Study 7: Iowa PD (100 vs 49)", "Study 7: Iowa Parkinson Cohort", "iowa_ds004584", "Welch t"),
    ]
    lines = [
        "### Table 1. Parameterized [2.0, 30.0] Hz Spectral Effects and Fit Quality Across Ten Contrasts",
        "| Study & Contrast | Design | Frontal θ (4–8 Hz) d [95% CI] | p / q_10 | Posterior α d (p) | Global χ d (p) | Fit R² / MAE (B) | F3–Fz–F4 θ d (p) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, bname, fkey, design in rows_cfg:
        ft = bio[(bio["cohort"] == bname) & (bio["marker_key"] == "frontal_theta")].iloc[0]
        pa = bio[(bio["cohort"] == bname) & (bio["marker_key"] == "posterior_alpha")].iloc[0]
        gc = bio[(bio["cohort"] == bname) & (bio["marker_key"] == "global_chi")].iloc[0]
        f3r, finfo = f3.loc[bname], fit_230.loc[fkey]
        lines.append(
            f"| {label} | {design} | {ft['cohens_d']:+.3f} [{ft['ci_lower']:+.3f}, {ft['ci_upper']:+.3f}] | "
            f"{fmt_p(ft['p_value'])} / {fmt_p(ft['fdr_q_10'])} | {pa['cohens_d']:+.3f} ({fmt_p(pa['p_value'])}) | "
            f"{gc['cohens_d']:+.3f} ({fmt_p(gc['p_value'])}) | {finfo['r2_median']:.3f} / {finfo['mae_median']:.3f} | "
            f"{f3r['cohens_d']:+.3f} ({fmt_p(f3r['p_value'])}) |"
        )
    meta_p = d["meta"][(d["meta"]["method"] == "specparam_2to30_resid") & (d["meta"]["analysis_set"] == "Primary_K6_SubjMean_PD_OFF")].set_index("subgroup")
    loo_dem = d["meta"][(d["meta"]["method"] == "specparam_2to30_resid") & (d["meta"]["analysis_set"] == "LOO_Omit_Dementia") & (d["meta"]["subgroup"] == "PD_Dementia_Cohorts")].iloc[0]
    ndg = meta_p.loc["PD_Dementia_Cohorts"]
    ucsd_all = d["extra_bio"]["UCSD_All_theta"]
    lines.append("")
    lines.append(
        f"*Note.* Spectral fit error (MAE) is reported in Bels (B, log10[μV^2^/Hz]). All estimates use `specparam` over [2.0, 30.0] Hz (validated against `fooof v1.1.1` in Section 2.3 and Online Resource 1, Supplementary Table S27B). †Study 2 removes two SHA-256 duplicate pairs (29 MDD vs. 27 HC unique; batch sensitivity in Supplementary Table S26). In Study 4, participant averaging avoids treating repeated PD sessions as independent (pooled sessions d = {ucsd_all['cohens_d']:+.3f}, p = {fmt_p(ucsd_all['p_value'])}). Across k = 4 neurodegenerative PD and dementia cohorts (Studies 4 SubjMean, 5c, 6a, 7), frontal periodic theta pools in a consistent positive direction at d_RE = {ndg['pooled_d']:+.3f} (DL 95% CI [{ndg['ci_lower']:+.3f}, {ndg['ci_upper']:+.3f}], p_DL = {fmt_p(ndg['p_value'])}; HKSJ 95% CI [{ndg['hksj_ci_lower']:+.3f}, {ndg['hksj_ci_upper']:+.3f}], p_HKSJ = {fmt_p(ndg['p_hksj'])}, I² = {ndg['I2_percent']:.1f}%; Studies 4 and 6a individually span zero), remaining consistent across eyes-open PD cohorts (Studies 4, 6a, 7; k = 3: d_RE = {loo_dem['pooled_d']:+.3f}, HKSJ 95% CI [{loo_dem['hksj_ci_lower']:+.3f}, {loo_dem['hksj_ci_upper']:+.3f}], p_HKSJ = {fmt_p(loo_dem['p_hksj'])}, I² = {loo_dem['I2_percent']:.1f}%, noting wide I² uncertainty at small k per von Hippel, 2015); however, small-k HKSJ intervals are sensitive to subgroup choice (e.g., substituting AD-only Study 5a for combined Study 5c gives HKSJ 95% CI [−0.114, +1.767], p_HKSJ = 0.0681, I² = 54.6%; omitting Study 7 gives p_HKSJ = 0.1164; Supplementary Table S22)."
    )
    return "\n".join(lines)


def build_table_2(d: dict) -> str:
    w, boot = d["bio_wide"], d["boot_d"]
    ft_df = w[w["marker"] == "frontal_theta_5ch"].set_index("cohort")
    chi_df = w[w["marker"] == "global_chi"].set_index("cohort")
    b_win = boot[(boot["marker"] == "frontal_theta_5ch") & (boot["comparison"] == "SP_1_40_minus_SP_2_30")].set_index("cohort")
    b_ols = boot[(boot["marker"] == "frontal_theta_5ch") & (boot["comparison"] == "OLS_1_40_minus_SP_2_30")].set_index("cohort")
    lines = [
        "### Table 2. Spectral Estimators and Fit Windows on Frontal Theta and Aperiodic Exponent",
        "| Cohort Contrast | Masked OLS [1–40] θ d (p) | `specparam` [1–40] θ d (p) | `specparam` [2–30] Peaks θ d (p) | `specparam` [2–30] Resid θ d (p) | Δd [1–40 vs 2–30] (Boot p) | Global χ [1–40 vs 2–30] d |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    cohort_order = [
        ("Study 1: Acute Sleep Deprivation", "Study 1: Sleep Deprivation (N=71 pairs)"),
        ("Study 2: Outpatient MDD", "Study 2: Outpatient MDD EC (29 vs 27)"),
        ("Study 3: Univ. Depression Screening", "Study 3: Univ. Depression (44 vs 75)"),
        ("Study 4: UCSD Parkinson All", "Study 4: UCSD PD SubjMean (15 vs 16)"),
        ("Study 5a: Alzheimer's Disease (AD)", "Study 5a: Dementia AD (36 vs 29)"),
        ("Study 5b: Frontotemporal Dementia (FTD)", "Study 5b: Dementia FTD (23 vs 29)"),
        ("Study 5c: Clinical Dementia (All)", "Study 5c: Dementia All (59 vs 29)"),
        ("Study 6a: UNM Parkinson OFF", "Study 6a: UNM PD-OFF EO (25 vs 25)"),
        ("Study 6b: UNM Parkinson ON", "Study 6b: UNM PD-ON EO (25 vs 25)"),
        ("Study 7: Iowa Parkinson Cohort", "Study 7: Iowa PD (100 vs 49)"),
    ]
    for cname, label in cohort_order:
        fr, cr, bw = ft_df.loc[cname], chi_df.loc[cname], b_win.loc[cname]
        lines.append(
            f"| {label} | {fr['cohens_d_masked_ols_1to40']:+.3f} ({fmt_p(fr['p_value_masked_ols_1to40'])}) | "
            f"{fr['cohens_d_specparam_resid_1to40']:+.3f} ({fmt_p(fr['p_value_specparam_resid_1to40'])}) | "
            f"{fr['cohens_d_specparam_peaks_2to30']:+.3f} ({fmt_p(fr['p_value_specparam_peaks_2to30'])}) | "
            f"{fr['cohens_d_specparam_resid_2to30']:+.3f} ({fmt_p(fr['p_value_specparam_resid_2to30'])}) | "
            f"{bw['delta_d']:+.3f} ({fmt_p(bw['boot_p'])}) | {cr['cohens_d_specparam_resid_1to40']:+.3f} / {cr['cohens_d_specparam_resid_2to30']:+.3f} |"
        )
    b_s2 = b_win.loc["Study 2: Outpatient MDD"]
    b_s3_ols140 = b_ols.loc["Study 3: Univ. Depression Screening"]
    b_s3_ols230 = boot[(boot["cohort"] == "Study 3: Univ. Depression Screening") & (boot["marker"] == "frontal_theta_5ch") & (boot["comparison"] == "OLS_2_30_minus_SP_2_30")].iloc[0]
    lines.append("")
    lines.append(
        f"*Note.* $Δd$ denotes 1,000-bootstrap paired shifts ($d_{{[1,40]}} - d_{{[2,30]}}$ or estimator minus `specparam` [2, 30] Hz; complete comparisons including OLS [2, 30] Hz appear in Online Resource 1, Supplementary Table S11). Fitting into Study 2's 40 Hz band-edge attenuation attenuated nominal [1, 40] Hz theta (d = {ft_df.loc['Study 2: Outpatient MDD', 'cohens_d_specparam_resid_1to40']:+.3f} vs. {ft_df.loc['Study 2: Outpatient MDD', 'cohens_d_specparam_resid_2to30']:+.3f}; Δd = {b_s2['delta_d']:+.3f}, p = {fmt_p(b_s2['boot_p'])}) and inverted global χ; in Study 3, masked [7, 14] Hz OLS yielded more negative theta estimates than [2, 30] Hz `specparam` even within the same [2, 30] Hz window (OLS [2, 30] d = {ft_df.loc['Study 3: Univ. Depression Screening', 'cohens_d_masked_ols_2to30']:+.3f} vs. `specparam` {ft_df.loc['Study 3: Univ. Depression Screening', 'cohens_d_specparam_resid_2to30']:+.3f}, Δd = {b_s3_ols230['delta_d']:+.3f}, p = {fmt_p(b_s3_ols230['boot_p'])}; OLS [1, 40] d = {ft_df.loc['Study 3: Univ. Depression Screening', 'cohens_d_masked_ols_1to40']:+.3f}, Δd = {b_s3_ols140['delta_d']:+.3f}, p = {fmt_p(b_s3_ols140['boot_p'])})."
    )
    return "\n".join(lines)


def build_table_3(d: dict) -> str:
    """Split Table 3 cleanly into Table 3a (Graph Topologies) and Table 3b (Classical & Univariate) + sensitivity rows."""
    rep = d["rep10"]
    piv = rep.pivot(index="cohort", columns="model", values="mean_auc")
    mac = d["macro_v6"].set_index("scope")
    tost = d["tost_v6"]
    ps = d["part_sess"].set_index(["cohort", "model"])

    p9_cohorts = [
        ("Study 2: Mumtaz MDD (Eyes Closed)", "Study 2: MDD EC (N=56)"),
        ("Study 3: Cavanagh University Depression", "Study 3: Univ. Dep. (N=119)"),
        ("Study 4: UCSD Parkinson All Sessions", "Study 4: UCSD PD Sess. (N=46)"),
        ("Study 5a: Dementia AD vs Control", "Study 5a: Dementia AD (N=65)"),
        ("Study 5b: Dementia FTD vs Control", "Study 5b: Dementia FTD (N=52)"),
        ("Study 5c: Dementia All (AD+FTD) vs Control", "Study 5c: Dementia All (N=88)"),
        ("Study 6a: UNM PD-OFF vs Control", "Study 6a: UNM PD-OFF EO (N=50)"),
        ("Study 7: Iowa Parkinson (ds004584)", "Study 7: Iowa PD (N=149)"),
        ("Study 1: Sleep Deprivation (ds004902)", "Study 1: Sleep Depr. (N=142)"),
    ]
    gnn_cols = [("GCN_OMST", "GCN-OMST"), ("GCN_Weighted_PLI", "GCN-WPLI"), ("GCN_Identity", "GCN-Id"), ("GCN_Random_EdgeMatched", "GCN-Rand\\*"), ("GCN_Full", "GCN-Full")]
    cls_cols = [("Tuned_LogisticRegression", "Tuned LR"), ("Tuned_Ridge", "Ridge"), ("Linear_SVM", "Lin-SVM"), ("RBF_SVM", "RBF-SVM"), ("RandomForest", "RF"), ("GBDT", "GBDT"), ("Single_Theta", "Single θ"), ("Single_Chi", "Single χ")]

    lines = [
        "### Table 3. Repeated 10×5 Participant-Grouped ROC-AUC Across Graph Topologies and Baselines",
        "#### Panel 3a. Fixed-Hyperparameter 19-Node `NormativeGCN` Topologies",
        "| Contrast | " + " | ".join(lbl for _, lbl in gnn_cols) + " | Best Baseline (Table 3b) |",
        "| :--- | " + " | ".join(":---:" for _ in range(len(gnn_cols) + 1)) + " |",
    ]
    for cname, slabel in p9_cohorts:
        g_vals = [float(piv.loc[cname, m]) for m, _ in gnn_cols]
        c_max = max(float(piv.loc[cname, m]) for m, _ in cls_cols)
        lines.append(f"| {slabel} | " + " | ".join(f"**{v:.3f}**" if abs(v - max(g_vals)) < 1e-9 else f"{v:.3f}" for v in g_vals) + f" | {c_max:.3f} |")

    s4_p_vals = [float(ps.loc[("Study 4: UCSD Parkinson All Sessions", m), "participant_mean_auc_10x5"]) for m, _ in gnn_cols]
    s4_p_cls = max(float(ps.loc[("Study 4: UCSD Parkinson All Sessions", m), "participant_mean_auc_10x5"]) for m, _ in cls_cols)
    lines.append(f"| Study 4 Participant-Level (n = 31) | " + " | ".join(f"{v:.3f}" for v in s4_p_vals) + f" | {s4_p_cls:.3f} |")

    for s_key, s_lbl in [
        ("k=8 Non-Nested (Session-Level Study 4)", "Mean k = 8 Non-Nested (Session Study 4)"),
        ("k=8 Non-Nested (Participant-Level Study 4)", "Sensitivity k = 8 (Part-Level Study 4)"),
        ("k=7 Excl. Study 2 Batch-Confounded", "Mean k = 7 Excl. Study 2 (Batch-Confounded)"),
        ("k=7 Drop 5b Shared-HC (AD Only)", "Mean k = 7 Drop Shared-HC 5b (AD Only)"),
        ("k=9 Primary (Incl. 5c)", "Mean k = 9 Primary (Incl. Nested 5c)"),
    ]:
        r = mac.loc[s_key]
        gv = [float(r[m]) for m, _ in gnn_cols]
        cm = max(float(r[m]) for m, _ in cls_cols)
        lines.append(f"| {s_lbl} | " + " | ".join(f"**{v:.3f}**" if abs(v - max(gv)) < 1e-9 else f"{v:.3f}" for v in gv) + f" | {cm:.3f} |")

    lines.extend([
        "",
        "#### Panel 3b. Tuned 76-D Classical and Univariate Baselines",
        "| Contrast | " + " | ".join(lbl for _, lbl in cls_cols) + " |",
        "| :--- | " + " | ".join(":---:" for _ in cls_cols) + " |",
    ])
    for cname, slabel in p9_cohorts:
        vals = [float(piv.loc[cname, m]) for m, _ in cls_cols]
        mx = max(vals)
        lines.append(f"| {slabel} | " + " | ".join(f"**{v:.3f}**" if abs(v - mx) < 1e-9 else f"{v:.3f}" for v in vals) + " |")
    s4_c_vals = [float(ps.loc[("Study 4: UCSD Parkinson All Sessions", m), "participant_mean_auc_10x5"]) for m, _ in cls_cols]
    lines.append(f"| Study 4 Participant-Level (n = 31) | " + " | ".join(f"{v:.3f}" for v in s4_c_vals) + " |")
    for s_key, s_lbl in [
        ("k=8 Non-Nested (Session-Level Study 4)", "Mean k = 8 Non-Nested (Session Study 4)"),
        ("k=8 Non-Nested (Participant-Level Study 4)", "Sensitivity k = 8 (Part-Level Study 4)"),
        ("k=7 Excl. Study 2 Batch-Confounded", "Mean k = 7 Excl. Study 2 (Batch-Confounded)"),
        ("k=7 Drop 5b Shared-HC (AD Only)", "Mean k = 7 Drop Shared-HC 5b (AD Only)"),
        ("k=9 Primary (Incl. 5c)", "Mean k = 9 Primary (Incl. Nested 5c)"),
    ]:
        r = mac.loc[s_key]
        cv = [float(r[m]) for m, _ in cls_cols]
        lines.append(f"| {s_lbl} | " + " | ".join(f"**{v:.3f}**" if abs(v - max(cv)) < 1e-9 else f"{v:.3f}" for v in cv) + " |")

    vtost = d["v7_tost"]
    vt8 = vtost[(vtost["record_type"] == "Random_Effects_Pool") & (vtost["scope"] == "k=8 Non-Nested")].set_index("comparator_model")
    vt7b = vtost[(vtost["record_type"] == "Random_Effects_Pool") & (vtost["scope"] == "k=7 Drop 5b (AD Only)")].set_index("comparator_model")
    vdeep = d["v7_deep"].groupby("model")["mean_auc"].mean()
    vairm = d["v7_airm"][(d["v7_airm"]["representation"] == "Foldwise_AIRM_Frechet_Z") & (d["v7_airm"]["classifier"] == "RF")]["auc_mean"].mean()
    lines.append("")
    lines.append(
        f"*Note.* Cells report 10-repeat mean out-of-fold ROC-AUC across 50 outer participant-grouped folds (full ± SD, Split-0 95% CIs, and Studies 2b/6b/6c in Online Resource 1, Supplementary Tables S10 and S20). Per-cohort Best Baseline reports the row maximum across all eight Panel 3b models (post-hoc mean of per-cohort maxima = 0.743 in k = 8), whereas summary Mean/Sensitivity Best Baseline rows report the maximum of the Panel 3b column means (e.g., Linear SVM = 0.721 in k = 8) to compare consistent single-model averages rather than an optimistic post-hoc envelope. Within Panel 3b, LR/Ridge/SVMs are inner 3-fold tuned whereas RF and GBDT use fixed defaults; in Study 4 (N = 46, fold training n ≈ 37), HistGradientBoosting default `min_samples_leaf=20` forced constant prior predictions (0.475 ± 0.000; GBDT k = 7 mean excluding Study 4 = 0.679 vs. 0.653 in k = 8). All Panel 3a `NormativeGCN` variants use fixed hyperparameters (`lr = 0.005`, `epochs = 50`, `hidden = 32`); `GCN-Rand*` denotes the session edge-count-matched Erdős–Rényi random graph baseline. Extended k = 8 comparisons—inner-tuned `GCN-OMST-Tuned` ({vdeep['GCN_OMST_Tuned']:.3f}), compact 1,770-parameter `ShallowSpecCNN` ({vdeep['ShallowSpecCNN']:.3f}), Identity Log-Euclidean RF (0.724), fold-wise AIRM RF ({vairm:.3f}), Linear SVM (0.721), and the zero-parameter θ−α heuristic reaching 0.863–0.878 on dementia contrasts—appear in Supplementary Tables S7c, S21, and S24B. Random-effects TOST pooling (DerSimonian & Laird, 1986; weighted pooled mean diff Δ_RE) over per-contrast Nadeau & Bengio (2003) variance anchors on the shared-control-free primary k = 7 family (`GCN-OMST` = 0.692): both `GCN-Rand*` (0.694, Δ_RE = {vt7b.loc['GCN_Random_EdgeMatched', 'mean_diff_auc']:+.4f}, Holm p = {vt7b.loc['GCN_Random_EdgeMatched', 'tost02_holm_gnn4']:.4f}) and `GCN-Full` (0.695, Δ_RE = {vt7b.loc['GCN_Full', 'mean_diff_auc']:+.4f}, Holm p = {vt7b.loc['GCN_Full', 'tost02_holm_gnn4']:.4f}) met ±0.02 equivalence (7/7 contrasts ≤ ±0.02), whereas `GCN-WPLI` (Δ_RE = {vt7b.loc['GCN_Weighted_PLI', 'mean_diff_auc']:+.4f}, Holm p = {vt7b.loc['GCN_Weighted_PLI', 'tost02_holm_gnn4']:.4f}, 6/7 ≤ ±0.02) met ±0.02 only in the inclusive k = 8 sensitivity set (Holm p = {vt8.loc['GCN_Weighted_PLI', 'tost02_holm_gnn4']:.4f}, 6/8 ≤ ±0.02). Isolated-node `GCN-Id` (I² = {vt7b.loc['GCN_Identity', 'i2_percent']:.1f}% in k = 7) was inconclusive at ±0.02 (k = 7 Holm p = {vt7b.loc['GCN_Identity', 'tost02_holm_gnn4']:.4f}; k = 8 p = {vt8.loc['GCN_Identity', 'tost02_holm_gnn4']:.4f}) and passed ±0.04 only in k = 8 (Holm p = {vt8.loc['GCN_Identity', 'tost04_holm_gnn4']:.4f}; k = 7: {vt7b.loc['GCN_Identity', 'tost04_holm_gnn4']:.4f}; Supplementary Table S10b)."
    )
    return "\n".join(lines)


def build_table_4(d: dict) -> str:
    """Clean single-panel Table 4 for disjoint Split-Target-HC transfer (Panel 4b reported in Supplementary Table S19)."""
    pd_tx, td_tx = d["pd_tx"], d["td_tx"]
    def mean_sd_str(row):
        return f"{row['auc']:.3f} (±{row['split_hc_sd']:.3f})"

    lines = [
        "### Table 4. Calibration-Assisted Cross-Cohort Transfer Without Retraining: Disjoint 50/50 Split-Target-HC (20-Split Mean ROC-AUC)",
        "| Source Cohort → Target Cohort | Domain Regime | GCN-OMST (±SD) | GCN-Identity | Tuned LR | Random Forest | GBDT |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    pd_piv = pd_tx.pivot(index=["source_cohort", "target_cohort"], columns="model", values="auc")
    pd_raw = pd_tx[pd_tx["model"] == "GCN_OMST"].set_index(["source_cohort", "target_cohort"])
    for src, tgt, lbl in [
        ("Iowa_PD", "UNM_PD_OFF", "Iowa PD (149) → UNM PD-OFF EO (50)"),
        ("Iowa_PD", "UCSD_PD", "Iowa PD (149) → UCSD PD (46)"),
        ("UCSD_PD", "Iowa_PD", "UCSD PD (46) → Iowa PD (149)"),
        ("UCSD_PD", "UNM_PD_OFF", "UCSD PD (46) → UNM PD-OFF EO (50)"),
        ("UNM_PD_OFF", "Iowa_PD", "UNM PD-OFF EO (50) → Iowa PD (149)"),
        ("UNM_PD_OFF", "UCSD_PD", "UNM PD-OFF EO (50) → UCSD PD (46)"),
    ]:
        r_g = pd_raw.loc[(src, tgt)]
        vals = [float(pd_piv.loc[(src, tgt), m]) for m in ("GCN_OMST", "GCN_Identity", "Tuned_LR", "RandomForest", "GBDT")]
        mx = max(vals)
        lines.append(f"| {lbl} | Cross-Site PD | " + " | ".join(f"**{mean_sd_str(r_g) if i == 0 else f'{v:.3f}'}**" if abs(v - mx) < 1e-9 else (mean_sd_str(r_g) if i == 0 else f"{v:.3f}") for i, v in enumerate(vals)) + " |")

    td_piv = td_tx.pivot(index=["source_cohort", "target_cohort"], columns="model", values="auc")
    td_raw = td_tx[td_tx["model"] == "GCN_OMST"].set_index(["source_cohort", "target_cohort"])
    for src, tgt, lbl, rtype in [
        ("Cavanagh_MDD", "Mumtaz_MDD", "Univ. Dep. (119) → Outpatient MDD EC (56)", "Affective"),
        ("Mumtaz_MDD", "Cavanagh_MDD", "Outpatient MDD EC (56) → Univ. Dep. (119)", "Affective"),
        ("Iowa_PD", "Dementia_All", "Iowa PD (149) → Dementia All (88)", "Elevated Theta (Cross-Disease)"),
        ("Sleep_Debt", "Dementia_All", "Sleep Deprivation (142) → Dementia All (88)", "Elevated Theta (Acute→Dem.)"),
        ("Sleep_Debt", "Iowa_PD", "Sleep Deprivation (142) → Iowa PD (149)", "Elevated Theta (Acute→PD)"),
        ("Dementia_All", "Mumtaz_MDD", "Dementia All (88) → Outpatient MDD EC (56)", "Cross-Disorder (Discordant)"),
        ("Sleep_Debt", "Mumtaz_MDD", "Sleep Deprivation (142) → Outpatient MDD EC (56)", "Cross-Disorder (Discordant)"),
        ("Mumtaz_MDD", "Dementia_All", "Outpatient MDD EC (56) → Dementia All (88)", "Cross-Disorder (Reverse)"),
    ]:
        r_g = td_raw.loc[(src, tgt)]
        vals = [float(td_piv.loc[(src, tgt), m]) for m in ("GCN_OMST", "GCN_Identity", "Tuned_LR", "RandomForest", "GBDT")]
        mx = max(vals)
        lines.append(f"| {lbl} | {rtype} | " + " | ".join(f"**{mean_sd_str(r_g) if i == 0 else f'{v:.3f}'}**" if abs(v - mx) < 1e-9 else (mean_sd_str(r_g) if i == 0 else f"{v:.3f}") for i, v in enumerate(vals)) + " |")

    lines.append("")
    lines.append("*Note.* Target healthy-control standardization parameters are estimated strictly on 50% of target controls held disjoint from evaluated target controls and patients across 20 random splits (`Oracle full-HC` references, calibration trade-offs, and 5× amplifier gain stress-tests appear in Online Resource 1, Supplementary Tables S15, S16, and S19). Spread columns report 20-split mean ± SD for the reference architecture; per-split distributions for every comparator are given in Supplementary Table S16, and comparators are otherwise reported as 20-split means.")
    return "\n".join(lines)


def build_table_5(d: dict) -> str:
    reg = d["reg"]
    lines = [
        "### Table 5. Out-of-Fold Clinical Severity Regressions With Paired Four-Model Max-Statistic Permutations",
        "| Cohort & Scope | Scale | N | Selected Model | Split-0 r | Split-0 2-S Perm p | Max-Stat 4M p (1-S / 2-S) | 10×5 Mean r (±SD) | Mean OOF R² |",
        "| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ckey, cname, sname, nval in [
        ("Dementia_MMSE_All_N88", "Study 5: Dementia All (ds004504)", "MMSE (4–30)", 88),
        ("Dementia_MMSE_Patients_Only_N59", "Study 5: Dementia Patients Only", "MMSE (4–29)", 59),
        ("Iowa_PD_MoCA_All_N149", "Study 7: Iowa PD All (ds004584)", "MoCA (9–30)", 149),
        ("Iowa_PD_MoCA_Patients_Only_N100", "Study 7: Iowa PD Patients Only", "MoCA (9–30)", 100),
        ("Iowa_PD_UPDRS_Patients_N100", "Study 7: Iowa PD Patients Only", "UPDRS-III (1–28)", 100),
    ]:
        sub = reg[reg["cohort_key"] == ckey]
        best = sub.loc[sub["pearson_r_mean"].idxmax()]
        bname = best["model"].replace("_Regressor", "").replace("_", " ")
        lines.append(
            f"| {cname} | {sname} | {nval} | {bname} | {best['split0_r']:+.3f} | "
            f"{fmt_p(best['perm_p_split0_2s'])} | {fmt_p(best['maxstat4_perm_p_1s'])} / {fmt_p(best['maxstat4_perm_p_2s'])} | "
            f"{best['pearson_r_mean']:+.3f} (±{best['pearson_r_sd']:.3f}) | {best['r2_mean']:+.3f} |"
        )
    lines.append("")
    lines.append(
        "*Note.* Selected Model identifies the highest 10×5 mean r regressor among GBDT, Random Forest, SVR RBF, and Ridge on 76-D [2.0, 30.0] Hz `specparam` features. Split-0 r reports the first cross-validation repeat paired with its two-sided permutation p (1,000 permutations), whereas 10×5 Mean r averages across all 10 repeats (Supplementary Table S14; e.g., Dementia All Random Forest reached Split-0 r = +0.433 vs. 10×5 mean r = +0.408, whereas SVR RBF reached Split-0 r = +0.393 vs. 10×5 mean r = +0.431). Max-Stat 4M p (1-S / 2-S) evaluates exact paired 1,000-permutation `max r` and `max |r|` null distributions across all four models per endpoint. Within patient-only Dementia MMSE (N = 59), 10×5 mean OOF R² spans −0.110 to −0.047 across all four regressors (Ridge: −0.105, RF: −0.110, GBDT: −0.094, SVR RBF: −0.047), and all 12 patient-only models explain ≤ 3.5% out-of-fold variance (10/12 negative)."
    )
    return "\n".join(lines)


# ==============================================================================
# Main Manuscript Builder (Neuroinformatics v6)
# ==============================================================================
def build_main_manuscript(d: dict) -> str:
    t1, t2, t3, t4, t5 = build_table_1(d), build_table_2(d), build_table_3(d), build_table_4(d), build_table_5(d)
    acc, omst = d["master"]["accounting"], d["master"]["omst_topology"]
    perms = d["perms"]
    bio_w = d["bio_wide"]
    ft_w = bio_w[bio_w["marker"] == "frontal_theta_5ch"].set_index("cohort")
    chi_w = bio_w[bio_w["marker"] == "global_chi"].set_index("cohort")
    bio_exp, boot_d, sim_mc = d["bio_exp"], d["boot_d"], d["sim_mc"]
    fit230 = d["fit"][d["fit"]["fit_window_hz"] == "2.0-30.0"].set_index("cohort_key")
    fit140 = d["fit"][d["fit"]["fit_window_hz"] == "1.0-40.0"].set_index("cohort_key")
    gchk = d["gain_chk"]
    pli_s = d["pli_sum"].iloc[0]
    pli_a = d["pli_audit"].set_index("cohort")
    riem = d["riem"]
    nn8_r_cohs = [c for c in riem["cohort"].unique() if "5c" not in c and "6b" not in c]
    no_s2_r_cohs = [c for c in nn8_r_cohs if not c.startswith("Study 2:")]
    riem_nn8 = riem[riem["cohort"].isin(nn8_r_cohs)].groupby(["representation", "classifier"])["auc"].mean()
    riem_no_s2 = riem[riem["cohort"].isin(no_s2_r_cohs)].groupby(["representation", "classifier"])["auc"].mean()
    scov_fm = d["scov_fm"]

    rep = d["rep10"]
    p9_cnames = [c for c in rep["cohort"].unique() if not any(k in c for k in ("2b", "6b", "6c"))]
    nn8_cnames = [c for c in p9_cnames if "5c" not in c]
    rep_p9 = rep[rep["cohort"].isin(p9_cnames)].pivot(index="cohort", columns="model", values="mean_auc")
    rep_nn8 = rep[rep["cohort"].isin(nn8_cnames)].pivot(index="cohort", columns="model", values="mean_auc")
    mac = d["macro_v6"].set_index("scope")
    tost_v6 = d["tost_v6"]
    vtost = d["v7_tost"]
    vt_pool = vtost[vtost["record_type"] == "Random_Effects_Pool"]
    vt8 = vt_pool[vt_pool["scope"] == "k=8 Non-Nested"].set_index("comparator_model")
    vt7b = vt_pool[vt_pool["scope"] == "k=7 Drop 5b (AD Only)"].set_index("comparator_model")
    vt7a = vt_pool[vt_pool["scope"] == "k=7 Drop 5a (FTD Only)"].set_index("comparator_model")
    vt7_nos2 = vt_pool[vt_pool["scope"] == "k=7 Excl. Study 2"].set_index("comparator_model")
    vt8_id_c = vtost[(vtost["record_type"] == "Per_Contrast") & (vtost["comparator_model"] == "GCN_Identity") & (vtost["cohort"].isin(nn8_cnames))].set_index("cohort")
    vdeep = d["v7_deep"].groupby("model")["mean_auc"].mean()
    vairm_m = d["v7_airm"].groupby(["representation", "classifier"])["auc_mean"].mean()
    vlc = d["v7_lc"].groupby(["cohort", "train_fraction", "model"])[["mean_n_train", "mean_auc"]].mean()
    ps_df = d["part_sess"].set_index(["cohort", "model"])

    meta_230 = d["meta"][(d["meta"]["method"] == "specparam_2to30_resid") & (d["meta"]["analysis_set"] == "Primary_K6_SubjMean_PD_OFF")].set_index("subgroup")
    loo_dem_m = d["meta"][(d["meta"]["method"] == "specparam_2to30_resid") & (d["meta"]["analysis_set"] == "LOO_Omit_Dementia") & (d["meta"]["subgroup"] == "PD_Dementia_Cohorts")].iloc[0]
    ndg_m = meta_230.loc["PD_Dementia_Cohorts"]

    leak = d["leakage"].set_index(["cohort", "regime", "model"])
    gc_sub = d["gain_cal"]
    cal_raw_lr_sp = gc_sub[(gc_sub["experiment"] == "Calibration_Strategy") & (gc_sub["calibration"] == "Uncalibrated_Raw") & (gc_sub["feature_type"] == "specparam_periodic_residual")]["lr_auc"].mean()
    cal_raw_lr_raw = gc_sub[(gc_sub["experiment"] == "Calibration_Strategy") & (gc_sub["calibration"] == "Uncalibrated_Raw") & (gc_sub["feature_type"] == "raw_log_band_power")]["lr_auc"].mean()
    cal_raw_lr_rel = gc_sub[(gc_sub["experiment"] == "Calibration_Strategy") & (gc_sub["calibration"] == "Uncalibrated_Raw") & (gc_sub["feature_type"] == "relative_band_power")]["lr_auc"].mean()
    cal_raw_bacc_sp = gc_sub[(gc_sub["experiment"] == "Calibration_Strategy") & (gc_sub["calibration"] == "Uncalibrated_Raw") & (gc_sub["feature_type"] == "specparam_periodic_residual")]["lr_bacc"].mean()
    cal_thc_lr_sp = gc_sub[(gc_sub["experiment"] == "Calibration_Strategy") & (gc_sub["calibration"] == "Target_HC_Normative") & (gc_sub["feature_type"] == "specparam_periodic_residual")]
    cal_thc_lr_rel = gc_sub[(gc_sub["experiment"] == "Calibration_Strategy") & (gc_sub["calibration"] == "Target_HC_Normative") & (gc_sub["feature_type"] == "relative_band_power")]
    amp_raw_5x = gc_sub[(gc_sub["experiment"] == "Amplifier_Gain_Ablation") & (gc_sub["feature_type"] == "raw_log_band_power") & (gc_sub["gain_k"].astype(str) == "5.0")]
    amp_raw_mix = gc_sub[(gc_sub["experiment"] == "Amplifier_Gain_Ablation") & (gc_sub["feature_type"] == "raw_log_band_power") & (gc_sub["gain_k"].astype(str) == "Heterogeneous_0.5x_5.0x")]

    reg = d["reg"]
    reg_pt_mmse = reg[reg["cohort_key"] == "Dementia_MMSE_Patients_Only_N59"]
    dem_all_rf = reg[(reg["cohort_key"] == "Dementia_MMSE_All_N88") & (reg["model"] == "Random_Forest_Regressor")].iloc[0]
    dem_all_svr = reg[(reg["cohort_key"] == "Dementia_MMSE_All_N88") & (reg["model"] == "SVR_RBF")].iloc[0]
    dem_pt_rf = reg[(reg["cohort_key"] == "Dementia_MMSE_Patients_Only_N59") & (reg["model"] == "Random_Forest_Regressor")].iloc[0]
    dem_pt_ridge = reg[(reg["cohort_key"] == "Dementia_MMSE_Patients_Only_N59") & (reg["model"] == "Ridge_Regression")].iloc[0]
    iowa_all_svr = reg[(reg["cohort_key"] == "Iowa_PD_MoCA_All_N149") & (reg["model"] == "SVR_RBF")].iloc[0]
    iowa_pt_svr = reg[(reg["cohort_key"] == "Iowa_PD_MoCA_Patients_Only_N100") & (reg["model"] == "SVR_RBF")].iloc[0]
    iowa_pt_ridge = reg[(reg["cohort_key"] == "Iowa_PD_MoCA_Patients_Only_N100") & (reg["model"] == "Ridge_Regression")].iloc[0]
    iowa_updrs_gbdt = reg[(reg["cohort_key"] == "Iowa_PD_UPDRS_Patients_N100") & (reg["model"] == "GBDT_Regressor")].iloc[0]
    iowa_updrs_rf = reg[(reg["cohort_key"] == "Iowa_PD_UPDRS_Patients_N100") & (reg["model"] == "Random_Forest_Regressor")].iloc[0]

    med_df = d["med"].set_index(["cohort", "marker"])
    unm_med_ft = med_df.loc[("Study 6: UNM PD Pure EO (>=15h Washout) (N=25)", "Frontal Periodic Theta (4–8 Hz)")]
    ucsd_med_ft = med_df.loc[("Study 4: UCSD PD (Acute Washout) (N=15)", "Frontal Periodic Theta (4–8 Hz)")]
    unm_sens_df = d["unm_sens"].set_index("condition")
    iapf_df = d["iapf"].set_index("cohort")
    iowa_iapf = iapf_df.loc["Study 7: Iowa Parkinson Cohort"]
    s3_iapf = iapf_df.loc["Study 3: Univ. Depression Screening"]
    heur_df = d["heur"].set_index("cohort")
    unm_a_pa = bio_exp[(bio_exp["cohort"] == "Study 6a: UNM Parkinson OFF") & (bio_exp["marker_key"] == "posterior_alpha")].iloc[0]
    iowa_pa = bio_exp[(bio_exp["cohort"] == "Study 7: Iowa Parkinson Cohort") & (bio_exp["marker_key"] == "posterior_alpha")].iloc[0]
    ucsd_pa = bio_exp[(bio_exp["cohort"] == "Study 4: UCSD Parkinson All") & (bio_exp["marker_key"] == "posterior_alpha")].iloc[0]
    mum_conc = d["mum_conc"].set_index("marker")
    hparam_means = d["hparam"].groupby("config_label")["auc"].mean()

    pd_tx = d["pd_tx"].pivot(index=["source_cohort", "target_cohort"], columns="model", values="auc")
    td_tx = d["td_tx"].pivot(index=["source_cohort", "target_cohort"], columns="model", values="auc")
    s2_for = d["mum_forensic"].set_index("subset")
    s2_b = d["s2_unfilt"][~d["s2_unfilt"]["is_duplicate_sha256"]].groupby("batch")[["logp_6hz", "drop_2_to_1hz", "drop_30_to_40hz", "line_50hz_excess"]].mean()
    ff_all = d["fooof_full"][d["fooof_full"]["scope"] == "All_733Sessions_13927Spectra"].iloc[0]
    g2d = d["grid2d"]
    g_s2_45 = g2d[(g2d["psd_source"] == "Unfiltered_Raw_EDF") & (g2d["f_min_hz"] == 1.0) & (g2d["f_max_hz"] == 45.0)].iloc[0]
    g_s2_230 = g2d[(g2d["psd_source"] == "Unfiltered_Raw_EDF") & (g2d["f_min_hz"] == 2.0) & (g2d["f_max_hz"] == 30.0)].iloc[0]
    s7_pz = d["s7_pz"].set_index("regime")

    eb_sl = d["extra_bio"]["Sleep_global_theta"]
    eb_m_eo_dl = d["extra_bio"]["Mumtaz_EO_delta"]
    eb_m_eo_ch = d["extra_bio"]["Mumtaz_EO_chi"]
    ad_pa = bio_exp[(bio_exp["cohort"] == "Study 5a: Alzheimer's Disease (AD)") & (bio_exp["marker_key"] == "posterior_alpha")].iloc[0]
    ad_gc = bio_exp[(bio_exp["cohort"] == "Study 5a: Alzheimer's Disease (AD)") & (bio_exp["marker_key"] == "global_chi")].iloc[0]
    b_s2_w = boot_d[(boot_d["cohort"] == "Study 2: Outpatient MDD") & (boot_d["marker"] == "frontal_theta_5ch") & (boot_d["comparison"] == "SP_1_40_minus_SP_2_30")].iloc[0]
    b_s3_o = boot_d[(boot_d["cohort"] == "Study 3: Univ. Depression Screening") & (boot_d["marker"] == "frontal_theta_5ch") & (boot_d["comparison"] == "OLS_1_40_minus_SP_2_30")].iloc[0]
    b_s3_o230 = boot_d[(boot_d["cohort"] == "Study 3: Univ. Depression Screening") & (boot_d["marker"] == "frontal_theta_5ch") & (boot_d["comparison"] == "OLS_2_30_minus_SP_2_30")].iloc[0]
    b_s3_w = boot_d[(boot_d["cohort"] == "Study 3: Univ. Depression Screening") & (boot_d["marker"] == "frontal_theta_5ch") & (boot_d["comparison"] == "SP_1_40_minus_SP_2_30")].iloc[0]
    sim_s2_ols = sim_mc[(sim_mc["scenario"] == "S2_TrueNullTheta_BroadAlphaAndSlowCurve") & (sim_mc["estimator"] == "Masked_OLS_1to40")].iloc[0]
    sim_s2_230 = sim_mc[(sim_mc["scenario"] == "S2_TrueNullTheta_BroadAlphaAndSlowCurve") & (sim_mc["estimator"] == "specparam_2to30")].iloc[0]
    sim_s3_140 = sim_mc[(sim_mc["scenario"] == "S3_FilterEdgeAttenuation_Study2Replica") & (sim_mc["estimator"] == "specparam_1to40")].iloc[0]
    sim_s3_230 = sim_mc[(sim_mc["scenario"] == "S3_FilterEdgeAttenuation_Study2Replica") & (sim_mc["estimator"] == "specparam_2to30")].iloc[0]

    # Abstract strictly <= 250 words with ZERO undefined acronyms!
    abstract_text = (
        f"Reproducible quantitative electroencephalography (EEG) requires open benchmarks testing whether spectral biomarkers, graph convolutional networks (GCNs), and deep models survive methodological auditing. "
        f"I present an open Python benchmark across seven 19-channel-harmonized datasets ({acc['total_unique_participants']} primary participants; {acc['total_analyzed_sessions']} primary sessions; {acc['total_spectra']:,} spectra) spanning sleep deprivation, depression, Parkinson's disease (PD), and dementia. "
        f"First, interior [2.0, 30.0] Hz `specparam` avoided filter-edge distortion in Study 2 yet diverged from window-matched masked regression in Study 3 (d = {ft_w.loc['Study 3: Univ. Depression Screening', 'cohens_d_specparam_resid_2to30']:+.3f} vs. {ft_w.loc['Study 3: Univ. Depression Screening', 'cohens_d_masked_ols_2to30']:+.3f}). "
        f"Raw European Data Format (EDF) forensics uncovered duplicates and diagnosis–batch confounding: excluding January-2013 controls rendered Study 2 theta separation undetectable (d = −0.082, p = 0.752), whereas neurodegenerative frontal theta elevation persisted across PD and dementia (k = 4: d = {ndg_m['pooled_d']:+.3f}, p = {ndg_m['p_hksj']:.4f}; eyes-open PD k = 3: d = {loo_dem_m['pooled_d']:+.3f}). "
        f"Second, in 10×5 participant-grouped validation, orthogonal-minimum-spanning-tree `GCN-OMST` achieved an area under the receiver operating characteristic curve (AUC) of 0.692 (primary shared-control-free k = 7; {rep_nn8['GCN_OMST'].mean():.3f} for k = 8). "
        f"Under k = 7 Nadeau–Bengio random-effects two one-sided tests (TOST), `GCN-OMST` matched random (0.694) and dense (0.695) graphs within ±0.02 AUC (Holm p = {vt7b.loc['GCN_Random_EdgeMatched', 'tost02_holm_gnn4']:.4f}), whereas phase-lag (0.685, p = {vt7b.loc['GCN_Weighted_PLI', 'tost02_holm_gnn4']:.4f}; k = 8 p = 0.037) and isolated-node (0.672, p = {vt7b.loc['GCN_Identity', 'tost02_holm_gnn4']:.4f}) were inconclusive. "
        f"Neither tuned `GCN-OMST` ({vdeep['GCN_OMST_Tuned']:.3f}) nor `ShallowSpecCNN` ({vdeep['ShallowSpecCNN']:.3f}) surpassed `Linear SVM` ({rep_nn8['Linear_SVM'].mean():.3f}), Log-Euclidean Random Forests (0.724), or Affine-Invariant Riemannian Metric (AIRM) Random Forests ({vairm_m.loc[('Foldwise_AIRM_Frechet_Z', 'RF')]:.3f}). "
        f"Finally, {pli_s['pct_indefinite_raw']:.2f}% of symmetrized phase-lag matrices were indefinite, session mixing biased AUC (−0.094 vs. +0.080), and patient-only regressions explained ≤ 3.5% variance."
    )
    abs_wc = len(abstract_text.split())
    assert 150 <= abs_wc <= 250, f"Abstract word count {abs_wc} outside [150, 250]!"
    print(f"   ✓ Abstract word count: {abs_wc} words (<= 250 limit)")

    refs_md = "\n\n".join(entry for _, entry in REFS_ALPHA)

    md = f"""# {EXACT_TITLE}

**Running Title:** {SHORT_TITLE}

**Article Type:** {ARTICLE_TYPE}

## Abstract

{abstract_text}

**Keywords:** Neuroinformatics Benchmark; Quantitative EEG; Spectral Parameterization; Graph Neural Networks; Dataset Forensics; Reproducibility Auditing

---

## 1. Introduction

Reliable translational neuroinformatics requires open benchmarks that evaluate whether quantitative electroencephalography (qEEG) biomarkers, deep architectures, and graph models generalize across clinical centers (Nunez & Srinivasan, 2006; Kapur et al., 2012; Lopes da Silva, 2013; Cohen, 2014; Roy et al., 2019; Gemein et al., 2020). Across sleep regulation, affective illness, and neurodegeneration (Buzsáki & Draguhn, 2004; Buzsáki, 2006; Fries, 2005; Stam, 2014), automated deep pipelines built on effective connectivity or band-power asymmetry often report near-perfect single-site accuracy (Mahato & Paul, 2020; Saeedi et al., 2021) yet degrade sharply under external evaluation (Varoquaux, 2018; Scheinost et al., 2019; Brookshire et al., 2024). In multi-cohort EEG workflows, these reproducibility failures arise sequentially across spectral parameterization, model evaluation on small correlated folds, and uncalibrated clinical generalization.

At the signal level, separating rhythmic oscillations from the broadband $1/f^\\chi$ aperiodic background is critical because spectral slope $\\chi$ varies with age, arousal, and cortical excitation–inhibition balance (Voytek et al., 2015; Cole & Voytek, 2017; Gao et al., 2017; Colombo et al., 2019; Donoghue et al., 2020). When shifts in aperiodic exponent are ignored, conventional band ratios conflate broadband slope changes with oscillatory power and obscure transdiagnostic frontal theta (4–8 Hz) findings (Mitchell et al., 2008; Cavanagh & Frank, 2014). While frontal theta reliably rises during sleep pressure (Finelli et al., 2000) and in Parkinson's disease (PD) and Alzheimer's disease (AD) alongside posterior alpha slowing (Bosboom et al., 2006; Stoffers et al., 2007; Stam, 2010), findings in major depressive disorder (MDD) remain mixed (Knott et al., 2001; Jaworska et al., 2012; Olbrich & Arns, 2013; Newson & Thiagarajan, 2019). Recent spectral guidelines documented how known digital filter skirts and `[7, 14] Hz`-masked ordinary least squares (OLS) bias synthetic fits (Donoghue et al., 2022; Gerster et al., 2022). Extending those observations to clinical European Data Format (EDF) archives, this work exposes an under-recognized failure mode: spectral attenuation that leaves EDF header labels identical across batches while covarying systematically with recording dates and diagnosis.

At the modeling level, routine clinical 19-channel 10–20 EEG studies typically involve modest sample sizes ($N = 31$–$149$; Varoquaux, 2018; Roy et al., 2019; Gemein et al., 2020; Brookshire et al., 2024). Within graph-theoretical brain-network frameworks (Bullmore & Sporns, 2009; Rubinov & Sporns, 2010), phase-lag index (PLI) connectivity attenuates volume conduction (Stam et al., 2007; Vinck et al., 2011), Orthogonal Minimum Spanning Trees (OMST) prune sensor graphs via Global Cost Efficiency (GCE; Dimitriadis et al., 2017a; Dimitriadis et al., 2017b), Riemannian tangent-space classifiers operate on symmetric positive-definite (SPD) spatial covariances (Barachant et al., 2013; Congedo et al., 2017), and Graph Convolutional Networks (GCNs; Kipf & Welling, 2017) as well as compact convolutional neural networks (CNNs; Lawhern et al., 2018; Schirrmeister et al., 2017) promise structured inductive bias. Within small harmonized 19-channel cohorts, however, three statistical questions remain untested: whether unconditioned symmetrized PLI matrices violate positive semi-definiteness when passed to SPD manifolds; whether `GCN-OMST` or compact spectral-spatial CNNs improve over random graphs, isolated nodes, linear baselines, or Affine-Invariant Riemannian Metric (AIRM) covariances when cross-validation correlation is modeled properly (Nadeau & Bengio, 2003); and how session-level data leakage distorts validation estimates across repeated visits (Saeb et al., 2017; Little et al., 2017; Brookshire et al., 2024).

At the translational level, single-cohort accuracy rarely indicates whether normative calibration transfers across scanners without retraining (Wolfers et al., 2018; Rutherford et al., 2022) or whether clinical severity correlations persist once healthy controls are removed. To examine all three stages within a single reproducible framework, I assembled an open Python benchmarking suite across seven public EEG datasets harmonized to a shared 19-channel 10–20 subset ({acc['total_unique_participants']} unique primary-cohort participants; {acc['total_analyzed_sessions']} primary sessions; {acc['total_spectra'] // 19} total recordings yielding {acc['total_spectra']:,} channel spectra; Online Resource 1, Supplementary Figure S5) implemented with `MNE-Python` (Gramfort et al., 2013) and `specparam v2.0.0rc7` (Donoghue et al., 2020). Specifically, I evaluated: (1) spectral boundary stability across a 2D frequency grid, `Pz` reference sensitivity, and raw EDF batch forensics; (2) architectural equivalence across graph topologies, tuned GCNs, compact CNNs, and fold-wise AIRM spatial covariances using Nadeau–Bengio random-effects equivalence tests (TOST); and (3) disjoint `Split-Target-HC` external transfer, gain calibration trade-offs, and within-patient clinical severity regressions.

---

## 2. Materials and Methods

### 2.1 Datasets and Participant Cohorts
Seven publicly available resting-state EEG archives from OpenNeuro and Figshare—two native 19-channel recordings (Studies 2 and 5) and five 32- or 64-channel recordings harmonized to the shared 19-channel 10–20 subset (Studies 1, 3, 4, 6, and 7)—were processed under EEGLAB, BIDS, and MNE conventions (Delorme & Makeig, 2004; Gramfort et al., 2013; cohort demographics and native hardware appear in Online Resource 1, Supplementary Table S3). Analyses respected multi-condition designs via dedicated sub-contrasts (`2b`, `4a–b`, `5a–c`, `6a–c`). Starting from 574 enrolled participants across the primary cohorts (685 primary sessions; 745 total recordings including available Study 2 EO files), two archive-level exclusions removed eight participants prior to modeling: in Study 2 (64 nominal enrollees: 34 MDD, 30 HC), six enrollees lacked an eyes-closed (`EC`) EDF file in the public Figshare deposit (zero of the 58 on-disk EC files failed the >20% artifact or bridging QC threshold; Supplementary Table S26 Panel D), and in Study 3 two participants had intermediate BDI-II scores (10–13) outside the $\\ge 14$ vs. $\\le 7$ design (`121 -> 119`). This left 566 nominal primary-cohort participants, 677 primary sessions, and 737 total recordings (after skipping 2 Figshare ID-prefixed copies of `H S15 EO`). Raw-file SHA-256 hashing in Study 2 further identified two exact byte-identical duplicate pairs (`H S27` = `H S30` and `MDD S33` = `MDD S34`) across both resting states, removing both their EC ($-2$ primary sessions) and EO ($-2$ secondary recordings; $-4$ total recordings, `737 -> 733`). Across the seven primary cohort benchmarks, unique participants sum to {acc['total_unique_participants']} (`71 + 56 + 119 + 31 + 88 + 50 + 149`), spanning {acc['total_analyzed_sessions']} primary sessions and 58 secondary Study 2b EO recordings (53 overlapping deduplicated EC–EO pairs [55 nominal before deduplication], 3 EC-only [`H S15`, `H S25`, `MDD S7`], and 5 EO-only [`H S12`, `H S18`, `MDD S4`, `MDD S12`, `MDD S16`], totaling 61 unique Study 2 individuals and 569 unique individuals across all 733 recordings and 13,927 channel spectra; Supplementary Figure S5):

1. Study 1 (Sleep Deprivation, OpenNeuro `ds004902`, $N = 71$ participants, 142 paired sessions; Xiang et al., 2024): Young adults (20.0 ± 1.4 years, 47.9% female) recorded eyes-open after normal sleep and after 36 h total sleep deprivation.
2. Study 2 (Outpatient MDD, Figshare `4244171`; Mumtaz et al., 2017): Deduplicated eyes-closed Study 2a ($N = 56$: 29 MDD vs. 27 HC) and secondary eyes-open Study 2b ($N = 58$: 31 MDD vs. 27 HC), parsed from all 181 public EDF files (61 task files excluded; 2 Figshare ID-prefixed copies of `H S15 EO` skipped; Supplementary Table S26 Panel D). Recordings used a 19-channel linked-ear (-LE) system at 256 Hz; individual ages were omitted from the public release. Acquisition-date auditing revealed strong diagnosis–batch confounding with sparse date-matched control overlap: all 29 MDD patients were recorded in Apr–Jul 2013, whereas 27 HCs spanned Jul–Aug 2011 ($n = 9$), Jan 12–14, 2013 ($n = 14$), and Apr–Jul 2013 ($n = 4$), i.e. only four date-matched controls against all 29 MDD cases.
3. Study 3 (University Depression Screening, OpenNeuro `ds003478`, $N = 119$; Cavanagh et al., 2019): Eyes-open resting screening cohort contrasting high-symptom undergraduates (BDI-II ≥ 14, $N = 44$: 11 current MDD, 11 past MDD, 8 non-MDD, 14 uninterviewed by SCID) against low-symptom controls (BDI-II ≤ 7, $N = 75$), rather than clinically diagnosed outpatients.
4. Study 4 (UCSD PD ON/OFF, OpenNeuro `ds002778`, $N = 31$ participants, 46 sessions; George et al., 2013; Rockhill et al., 2020): Fifteen PD patients recorded OFF (≥ 12 h withdrawal) and ON medication plus 16 HCs during eyes-open rest. Group biophysics average ON/OFF within participant (`Study 4 SubjMean`, 15 vs. 16), while 10×5 CV reports both session-level (46 sessions) and participant-averaged (31 participants) AUC.
5. Study 5 (AHEPA Clinical Dementia, OpenNeuro `ds004504`, $N = 88$; Miltiadous et al., 2023): Eyes-closed recordings across AD (`Study 5a`, 36 vs. 29 HC), frontotemporal dementia (`Study 5b`, 23 vs. 29 HC), and combined dementia (`Study 5c`, 59 vs. 29 HC) with MMSE scores. Because `5a` and `5b` share the same 29 controls and `5c` pools both patient groups, cross-cohort equivalence tests evaluate $k = 8$ non-nested contrasts (excluding `5c`) alongside $k = 7$ sensitivity subsets omitting `5b`, `5a`, or Study 2.
6. Study 6 (UNM PD Washout, OpenNeuro `ds003490`, $N = 50$ participants, 75 sessions; Cavanagh et al., 2018): Twenty-five PD patients recorded OFF (≥ 15 h withdrawal, `Study 6a`) and ON medication (`Study 6b`; combined `Study 6c`) plus 25 controls, extracted strictly from the initial contiguous ≈ 60 s pure eyes-open rest segment before oddball stimuli ($10.46 \\pm 3.27$ vs. $9.60 \\pm 3.06$ clean epochs, p = 0.267; pure eyes-closed sensitivity $N = 74$ in Supplementary Table S25).
7. Study 7 (Iowa PD Cohort, OpenNeuro `ds004584`, $N = 149$; Singh et al., 2023; Anjum et al., 2024): Eyes-open rest from 100 PD patients ON medication and 49 HCs with MoCA and UPDRS-III scores.

### 2.2 EEG Preprocessing and Archive Auditing
Recordings were mapped from their native 19-, 32-, or 64-channel arrays to the harmonized 19-channel 10–20 montage (`Fp1, Fp2, F7, F3, Fz, F4, F8, T7, C3, Cz, C4, T8, P7, P3, Pz, P4, P8, O1, O2`; Supplementary Table S5), common-average referenced (CAR), zero-phase FIR bandpass filtered (1.0–40.0 Hz, Hamming window), resampled to 250 Hz, and segmented into 4.0 s epochs using 150 μV peak-to-peak rejection (200 μV fallback in Study 7; Supplementary Table S8). Power spectral densities (PSD) and spectral fitting errors are expressed in Bels (B, log~10~[μV^2^/Hz]).

Two archive-level integrity checks verified recording fidelity. First, the Study 7 BIDS sidecar metadata specify 63 channels with an online `Pz` reference. Adding zero-initialized `Pz` prior to 19-channel CAR algebraically reconstructs $V_{{\\mathrm{{Pz}}}} - \\mathrm{{CAR}}_{{19}} = -\\mathrm{{CAR}}_{{19}}$; to confirm invariance against reconstruction assumptions across all 149 participants, I additionally built strictly 18-channel physically recorded `CAR18_NoPz` (72-D features, $18 \\times 18$ OMST) and spherical-spline interpolated `CAR19_SplinePz` pipelines directly from raw files (Supplementary Table S28). Clean epoch counts differed across groups in Studies 1 (p = 0.0103), 2a (p = 0.0063), and 5 (p = 0.0006), so chronological-age and clean-epoch ANCOVAs tested confounding (Supplementary Table S25). Second, raw unfiltered EDF headers (`sfreq`, `highpass`, `lowpass`, `prefilter`, `meas_date`, SHA-256) and unfiltered 0.5–80 Hz Welch PSDs (0.50 Hz step) were extracted across all 58 Study 2 EC files.

### 2.3 Spectral Parameterization
Welch PSDs (2.0 s Hamming sub-windows, 50% overlap, 0.50 Hz resolution) were parameterized across all 13,927 spectra with `SpectralGroupModel` in `specparam v2.0.0rc7` (formerly FOOOF; https://github.com/fooof-tools/fooof, documentation https://fooof-tools.github.io/fooof/; Donoghue et al., 2020, 2022; `aperiodic_mode='fixed'`, `peak_width_limits=[1.0, 12.0]` Hz, `max_n_peaks=6`, `min_peak_height=0.05` B, `peak_threshold=2.0` SD; Supplementary Section S1.1, Figure S1). Full-archive verification against stable `fooof v1.1.1` across all 13,927 spectra confirmed virtual identity (r_chi = {ff_all['pearson_r_chi']:.4f}, r_theta = {ff_all['pearson_r_theta']:.4f}; lowest cohort Iowa r_chi = 0.9902; Supplementary Table S27B). Sensitivity across fit boundaries was evaluated on a 25-configuration 2D grid (105 cohort evaluations crossing $f_{{\\min}} \\in [1.0, 3.0]$ Hz and $f_{{\\max}} \\in [25.0, 40.0]$ Hz across Studies 2, 3, 5c, and 7, plus $f_{{\\max}}$ up to 45.0 Hz on raw Study 2 EDFs; Supplementary Table S27A). Primary models fitted the passband-interior [2.0, 30.0] Hz interval:

$$\\log_{{10}} P(f) = (b - \\chi \\log_{{10}} f) + \\sum_{{k=1}}^{{K}} G_k(f), \\quad f \\in [2.0, 30.0]\\text{{ Hz}} \\qquad (1)$$

From each spectrum, I extracted flattened periodic residuals ($\\log_{{10}} P(f) - (b - \\chi \\log_{{10}} f)$) averaged across theta (4.0–8.0 Hz), low-frequency delta/theta (2.0–4.0 Hz), and alpha (8.0–13.0 Hz), alongside aperiodic exponent $\\chi$. Channel summaries spanned five frontal electrodes (`Fp1, Fp2, F3, F4, Fz`), dorsal `F3–Fz–F4`, five posterior electrodes (`P3, P4, Pz, O1, O2`), or all 19 channels, paired with posterior individual alpha peak frequency (IAPF, 7.0–13.5 Hz). Interior [2.0, 30.0] Hz estimates were compared against [1.0, 40.0] Hz `specparam`, `[7, 14] Hz`-masked OLS (1–40 and 2–30 Hz), and summed Gaussian peaks (`specparam_peaks_2to30`) via 1,000 stratified bootstraps ($\\Delta d$). Positive 4–8 Hz residual shifts denote frontal periodic theta elevation, whereas downward IAPF shifts index peak-frequency slowing. Mechanistic Monte Carlo simulations (150 trials × $N = 29$ vs. 27; SD($\\chi$) = 0.16, SD($\\theta$) = 0.12, SD($\\alpha$) = 0.20, SD($b$) = 0.30, spectral noise 0.035 B) demonstrated bias directionality by construction alongside exact multiplicative gain invariance ($b' = b + 2\\log_{{10}}\\gamma$ for $\\gamma \\in [0.01, 100.0]$ across 285 spectra; Supplementary Section S1.3, Table S2, Figure S3).

### 2.4 Functional Connectivity and Riemannian Covariance
Pairwise 4.0–13.0 Hz PLI matrices (Stam et al., 2007; Vinck et al., 2011) were mapped to edge costs $c_{{ij}} = (1 - \\mathrm{{PLI}}_{{ij}}) + 10^{{-4}}$ and pruned via OMST maximizing GCE (Dimitriadis et al., 2017a; Dimitriadis et al., 2017b; Supplementary Section S1.2, Figure S2). Because PLI is a pairwise phase-asymmetry measure rather than an inner-product kernel, symmetrized $C = I_{{19}} + \\mathrm{{PLI}}$ matrices are not guaranteed to be positive semi-definite; I therefore audited eigenvalues across all 675 primary sessions as a software-engineering guardrail and compared Euclidean 171-D PLI vectors against diagonal-loaded ($\\ge 0.01$) and eigen-clipped ($\\ge 10^{{-4}}$) SPD-conditioned PLI tangent spaces.

In parallel, $19 \\times 19$ sample spatial covariance matrices $\\Sigma = (1/T)XX^\\top + 10^{{-5}}(\\mathrm{{tr}}\\,\\Sigma / 19)I_{{19}}$ were computed from clean 1.0–40.0 Hz epochs (250 Hz) and projected onto the 190-D tangent space (Barachant et al., 2013; Congedo et al., 2017). Primary Log-Euclidean tangent features used the fixed $I_{{19}}$ reference (translation-invariant under training-fold linear centering shifts) with standardization fitted strictly inside each training fold. To test genuine congruence whitening without transductive leakage, I further benchmarked strict fold-wise Affine-Invariant Riemannian Metric (AIRM) Fréchet-mean whitening ($P_{{\\mathrm{{train}}}}^{{-1/2}} \\Sigma_i P_{{\\mathrm{{train}}}}^{{-1/2}}$) estimated inside each outer training split against an intentionally leaky global-AIRM reference (Supplementary Table S21C).

### 2.5 Classification Models and Equivalence Testing
Participants were partitioned across 10 repeats × 5 folds (50 outer folds, 0.0% participant overlap) via stratified cluster shuffling, with healthy-control normative standardization ($z_{{ij}} = (x_{{ij}} - \\mu_{{\\mathrm{{HC,train}}}}) / \\sigma_{{\\mathrm{{HC,train}}}}$; Rutherford et al., 2022) fitted strictly inside each training fold. Across 12 contrasts (Supplementary Tables S7, S7b, S10, S20), I evaluated a fixed 3,362-parameter `NormativeGCN` (`4→32→32` layers over $A + I$, mean+max readout, Adam `lr = 0.005`, `weight_decay = 1e-4`, dropout 0.25, 50 epochs) under five topologies: `GCN-OMST`, `GCN-Weighted-PLI`, `GCN-Identity` ($A = I_{{19}}$), `GCN-Random`\\* (session edge-count-matched Erdős–Rényi random graph baseline), and `GCN-Full`. Four inner 3-fold `GridSearchCV`-tuned 76-D linear/kernel classifiers (`Tuned LR`, `Tuned Ridge`, `Linear SVM`, `RBF SVM`), two fixed-hyperparameter tree ensembles (100-tree `Random Forest` at `max_depth = 5`, and `HistGradientBoostingClassifier` `GBDT` at 100 iterations, `max_depth = 4`, default `min_samples_leaf = 20`), and univariate `Single Theta` / `Single Chi` baselines provided tabular comparisons.

To verify that fixed hyperparameters and modest training size did not artificially handicap neural architectures, I added three extensions across the $k = 8$ non-nested contrasts (Supplementary Table S7c): (1) `GCN-OMST-Tuned` with inner 3-fold selection over `lr` ($0.002, 0.005, 0.01$), hidden width ($16, 32$), and dropout ($0.1, 0.25$)—bounding `lr` at $\\ge 0.002$ so 50-epoch training converged reliably on smaller $2/3$ inner splits while covering the `hidden = 16` capacity reduction suggested by Split-0 sweeps (where `lr = 0.001` reached `0.722` across five Split-0 cohorts vs. `0.721` at `hidden = 16, lr = 0.005`; Panel A); (2) `ShallowSpecCNN`, a compact 1,770-parameter factorized spectral-spatial CNN operating directly on standardized $19 \\times 57$ [2.0, 30.0] Hz log-PSD tensors after EEGNet and ShallowConvNet (Lawhern et al., 2018; Schirrmeister et al., 2017); and (3) 5×5 learning curves across 25%–100% training fractions in Studies 1, 3, and 7 (reporting `±SD` as the between-repeat standard deviation across the five pooled OOF repeat AUCs). For repeated-visit cohorts (`Studies 4` and `6c`), both session-level and participant-averaged OOF AUCs were computed (Supplementary Table S10c).

Because repeated cross-validation folds share training observations, per-contrast AUC differences used the Nadeau & Bengio (2003) corrected variance estimator combining within-repeat fold variance ($1/K + n_{{\\mathrm{{te}}}} / n_{{\\mathrm{{tr}}}}$) and between-repeat variance ($df = 9$ for 90% and 95% intervals). Cross-cohort equivalence was pooled via DerSimonian & Laird (1986) random-effects meta-analysis (with Hartung & Knapp, 2001 adjustment) and Holm (1979) correction across the four topology comparisons (Supplementary Table S10b Panels B–D); random-effects TOST tests the inverse-variance-weighted pooled mean difference ($\\Delta_{{\\mathrm{{RE}}}}$) rather than uniform per-contrast equivalence, using $\\pm 0.02$ AUC as the primary smallest effect size of interest (below within-cohort fold SDs of 0.03–0.08 AUC) and $\\pm 0.04$ AUC as a secondary sensitivity bound (Schuirmann, 1987; Lakens, 2017). Because Studies 5a and 5b draw on the same 29 controls, primary equivalence inference is anchored strictly on the shared-control-free $k = 7$ family (omitting Study 5b), with the inclusive $k = 8$ set reported solely as a sensitivity check. Aligned 1,000-permutation tests (Supplementary Figure S6) and 10×5 session-mixing ablations audited leakage in Studies 1, 4, and 6c.

### 2.6 External Transfer, Clinical Regression, and Meta-Analysis
Six directed PD center pairs and eight cross-disorder pairs underwent 20 random 50/50 `Split-Target-HC` splits estimating target control statistics strictly on one disjoint control half, with no target label entering training (Supplementary Tables S15, S16, S19). This design is unsupervised target-domain calibration rather than zero-shot transfer; supervised adaptation with target labels was not evaluated, so none of the transfer results should be read as label-free generalization to a new site. Uniform ($k = 0.5$–$5.0$) and mixed ($0.5\\times / 5.0\\times$) voltage scaling evaluated gain robustness vs. target-control calibration error. For MMSE (Study 5) and MoCA/UPDRS-III (Study 7), 10×5 OOF regressions (`GBDT`, `Random Forest`, `RBF SVR`, `Ridge`) used identical 1,000-permutation splits across all four models to derive single-model Split-0 p-values and paired four-model max-statistic p-values (`max r` and `max |r|`; Supplementary Table S14). Because MMSE, MoCA, and UPDRS-III form a separate multiplicity family, four-model max-statistic p-values were additionally Holm-corrected across the three endpoints, and all cross-endpoint comparisons are reported as exploratory. Group comparisons used Welch or paired t-tests ($q_{{10}}$, $q_{{50}}$), and random-effects meta-analysis pooled frontal theta elevation across neurodegenerative PD and dementia cohorts ($k = 4$ overall; $k = 3$ eyes-open PD), noting that $I^2$ carries wide uncertainty at small $k$ (von Hippel, 2015; full $K = 6$ and $k = 2$ subgroup analyses in Supplementary Table S22).

### 2.7 Software Environment and Code Availability
All pipelines ran in Python 3.13.7 with PyTorch 2.8.0, MNE-Python 1.12.1, `specparam 2.0.0rc7`, scikit-learn 1.7.2, scipy 1.16.2, and statsmodels 0.14.6; the exact pinned dependency set is documented with the released environment (Online Resource 1, Supplementary Table S9). Every derived feature table is keyed by a unique recording identifier, so repeated sessions from one participant cannot be joined by accident. AI-assisted tools (generative language and coding assistants) were used to help draft pipeline scripts, structure summary tables, and refine English phrasing during manuscript preparation; the author manually verified all preprocessing code, file hashes, fold boundaries, statistical outputs, and written claims against deterministic pipeline results and takes full responsibility for the content of the article.

---

## 3. Results

### 3.1 Spectral Fit Windows, Archive Confounding, and Group Effects
Interior [2.0, 30.0] Hz `specparam` achieved zero failed fits across all 13,927 spectra (median $R^2$ = {fit230['r2_median'].min():.3f}–{fit230['r2_median'].max():.3f}, MAE = {fit230['mae_median'].min():.3f}–{fit230['mae_median'].max():.3f} B; Table 1, Supplementary Table S23, Figure S4) and matched stable `fooof v1.1.1` across all recordings (Supplementary Table S27B). Extending fits into [1.0, 40.0] Hz degraded Study 2 fits selectively (median $R^2$ falling from {fit230.loc['mumtaz_ec', 'r2_median']:.3f} to {fit140.loc['mumtaz_ec', 'r2_median']:.3f}, with {fit140.loc['mumtaz_ec', 'pct_r2_lt_080']:.1f}% < 0.80), which attenuated nominal theta (d = {ft_w.loc['Study 2: Outpatient MDD', 'cohens_d_specparam_resid_1to40']:+.3f} vs. {ft_w.loc['Study 2: Outpatient MDD', 'cohens_d_specparam_resid_2to30']:+.3f}; bootstrap Δd = {b_s2_w['delta_d']:+.3f}, p = {fmt_p(b_s2_w['boot_p'])}) and inverted $\\chi$ ({chi_w.loc['Study 2: Outpatient MDD', 'cohens_d_specparam_resid_1to40']:+.3f} vs. {chi_w.loc['Study 2: Outpatient MDD', 'cohens_d_specparam_resid_2to30']:+.3f}; Table 2, Fig. 2a). Across the 25-configuration 2D grid (105 evaluations, 0 failures; Supplementary Table S27A), Studies 3, 5c, and 7 remained invariant, whereas in Study 2 increasing $f_{{\\max}}$ from 30 to 45 Hz inverted $\\chi$ ($d = -0.945$ to $+1.803$) and flipped theta polarity even on unfiltered EDF spectra ({g_s2_230['theta_d']:+.3f} to {g_s2_45['theta_d']:+.3f}). Conversely, in clean BioSemi Study 3 spectra ($R^2$ = {fit230.loc['cavanagh_ds003478', 'r2_median']:.3f}), masked [7, 14] Hz OLS yielded more negative theta estimates than [2, 30] Hz `specparam` both inside the window-matched [2, 30] Hz interval (OLS d = {ft_w.loc['Study 3: Univ. Depression Screening', 'cohens_d_masked_ols_2to30']:+.3f} vs. {ft_w.loc['Study 3: Univ. Depression Screening', 'cohens_d_specparam_resid_2to30']:+.3f}; Δd = {b_s3_o230['delta_d']:+.3f}, p = {fmt_p(b_s3_o230['boot_p'])}) and over [1, 40] Hz (d = {ft_w.loc['Study 3: Univ. Depression Screening', 'cohens_d_masked_ols_1to40']:+.3f}; Δd = {b_s3_o['delta_d']:+.3f}, p = {fmt_p(b_s3_o['boot_p'])}; changing the `specparam` window alone yielded d = {ft_w.loc['Study 3: Univ. Depression Screening', 'cohens_d_specparam_resid_1to40']:+.3f}, Δd = {b_s3_w['delta_d']:+.3f}, p = {fmt_p(b_s3_w['boot_p'])}). Synthetic Monte Carlo demonstrations with known ground truth (150 trials; Fig. 2b, Supplementary Table S11) confirmed both bias directions by construction ({sim_s2_ols['theta_d_bias']:+.3f} d OLS bias in Scenario S2; {sim_s3_140['est_theta_d_mean']:+.3f} estimate vs. true {sim_s3_140['true_theta_d']:+.3f} under roll-off in Scenario S3, bias {sim_s3_140['theta_d_bias']:+.3f} d).

Raw EDF forensics across all 181 Figshare files in Study 2 (Mumtaz et al., 2017; Fig. 2c, Supplementary Table S26) uncovered two physical mechanisms driving diagnosis–batch confounding. After deduplication ($N = 56$ unique EC: 29 MDD vs. 27 HC, theta d = {s2_for.loc['Study 2a EC: Deduplicated Unique (29 MDD vs 27 HC, N=56)', 'theta_d']:+.3f}), unfiltered 0.5–80 Hz spectra—despite uniform `HP:0.5 Hz LP:80 Hz` header tags—showed that Jan-2013 controls ($n = 14$) combined elevated 6 Hz power (mean {s2_b.loc['HC_2013_01', 'logp_6hz']:.3f} B vs. {s2_b.loc['HC_2011', 'logp_6hz']:.3f} B in 2011 HCs and {s2_b.loc['MDD_2013_04_07', 'logp_6hz']:.3f} B in MDD) with 30–50 Hz noise (30→40 Hz rise {s2_b.loc['HC_2013_01', 'drop_30_to_40hz']:+.3f} B; 50 Hz spike +{s2_b.loc['HC_2013_01', 'line_50hz_excess']:.2f} B), separating Jan-2013 from 2011 healthy controls alone by d = +3.347 ($p < 10^{{-4}}$). Meanwhile, both Apr–Jul 2013 MDD ($n = 29$) and the four date-matched Apr–Jul 2013 HCs exhibited matching low- and high-frequency attenuation that is already present in the archived recordings (1→2 Hz: {s2_b.loc['MDD_2013_04_07', 'drop_2_to_1hz']:+.3f} vs. {s2_b.loc['HC_2013_04_07', 'drop_2_to_1hz']:+.3f} B; 30→40 Hz: {s2_b.loc['MDD_2013_04_07', 'drop_30_to_40hz']:+.3f} vs. {s2_b.loc['HC_2013_04_07', 'drop_30_to_40hz']:+.3f} B) absent from 2011 controls ({s2_b.loc['HC_2011', 'drop_30_to_40hz']:+.3f} B). Removing Jan-2013 controls rendered periodic theta differences undetectable in the remaining post-hoc Study 2 subset (d = {s2_for.loc['Study 2a EC: Deduplicated Excl. Jan-2013 HC Batch (29 MDD vs 13 HC, N=42)', 'theta_d']:+.3f}, 95% CI [−0.737, +0.572], p = {s2_for.loc['Study 2a EC: Deduplicated Excl. Jan-2013 HC Batch (29 MDD vs 13 HC, N=42)', 'theta_p']:.4f}, 29 MDD vs. 13 HC; vs. date-matched Apr–Jul 2013 HCs: d = +0.104), leaving batch-linked $\\chi$ differences (d = −1.48 to −1.61) to sustain RF AUC = {s2_for.loc['Study 2a EC: Deduplicated vs Apr-Jul 2013 Date-Matched HC (29 MDD vs 4 HC, N=33)', 'rf_10x5_mean']:.3f}–{s2_for.loc['Study 2a EC: Deduplicated vs 2011 HC Batch Only (29 MDD vs 9 HC, N=38)', 'rf_10x5_mean']:.3f} (secondary EO $N = 58$: delta d = {eb_m_eo_dl['cohens_d']:+.3f}, $\\chi$ p = {eb_m_eo_ch['p_value']:.4f}). Because no MDD case was recorded in 2011 or Jan-2013, the independent contribution of diagnosis cannot be reliably disentangled from acquisition-batch effects given only four date-matched controls; reuse of the open archive of Mumtaz et al. (2017) therefore requires metadata-stratified analysis rather than a pooled case–control contrast.

{t1}

{t2}

Across unconfounded cohorts (Table 1, Fig. 1a), [2.0, 30.0] Hz frontal periodic theta rose significantly in acute sleep deprivation (d_z = {ft_w.loc['Study 1: Acute Sleep Deprivation', 'cohens_d_specparam_resid_2to30']:+.3f}, p = {fmt_p(ft_w.loc['Study 1: Acute Sleep Deprivation', 'p_value_specparam_resid_2to30'])}; global d_z = {eb_sl['cohens_d']:+.3f}), dementia (AD d = {ft_w.loc["Study 5a: Alzheimer's Disease (AD)", 'cohens_d_specparam_resid_2to30']:+.3f}, alongside posterior alpha loss d = {ad_pa['cohens_d']:+.3f} and steeper slope d = {ad_gc['cohens_d']:+.3f}; FTD d = {ft_w.loc['Study 5b: Frontotemporal Dementia (FTD)', 'cohens_d_specparam_resid_2to30']:+.3f}; combined d = {ft_w.loc['Study 5c: Clinical Dementia (All)', 'cohens_d_specparam_resid_2to30']:+.3f}), and Iowa PD (d = {ft_w.loc['Study 7: Iowa Parkinson Cohort', 'cohens_d_specparam_resid_2to30']:+.3f}, p = {fmt_p(ft_w.loc['Study 7: Iowa Parkinson Cohort', 'p_value_specparam_resid_2to30'])}, with posterior IAPF slowing {iowa_iapf['diff_hz']:+.3f} Hz, p = {fmt_p(iowa_iapf['p_value'])}; Supplementary Table S24). Individual 95% CIs in smaller PD samples spanned zero (UCSD SubjMean d = +0.528 [−0.189, +1.244]; UNM PD-OFF EO d = +0.427 [−0.134, +0.988]), whereas student screening Study 3 showed lower periodic theta (d = −0.464, p = 0.0161) and slightly higher IAPF ({s3_iapf['diff_hz']:+.3f} Hz, p = {fmt_p(s3_iapf['p_value'])}). Across PD cohorts, posterior periodic alpha and IAPF showed marked between-site heterogeneity: UNM PD-OFF exhibited strong posterior alpha elevation (d = {unm_a_pa['cohens_d']:+.3f}, p = {fmt_p(unm_a_pa['p_value'])}), whereas Iowa (d = {iowa_pa['cohens_d']:+.3f}, p = {fmt_p(iowa_pa['p_value'])}) and UCSD (d = {ucsd_pa['cohens_d']:+.3f}, p = {fmt_p(ucsd_pa['p_value'])}) were near zero, while IAPF slowing reached significance only in Iowa PD. Effects held in F3–Fz–F4 clusters, age/epoch ANCOVAs (Supplementary Tables S17, S25), Study 7 physical 18-channel CAR (`CAR18_NoPz` theta d = {s7_pz.loc['CAR18_NoPz', 'frontal_theta_d']:+.3f} vs. reconstructed {s7_pz.loc['CAR19_RefReconPz', 'frontal_theta_d']:+.3f}; Supplementary Table S28), and Study 6 pure-EC rest (OFF d = {unm_sens_df.loc['UNM Pure EC (N=25 PD-OFF vs 24 CTL)', 'theta_d']:+.3f}; paired ON–OFF contrasts null, p ≥ 0.45; Supplementary Table S13). Random-effects pooling showed directionally consistent frontal theta elevation across neurodegenerative PD and dementia cohorts (k = 4: d_RE = {ndg_m['pooled_d']:+.3f}, DL p = {fmt_p(ndg_m['p_value'])}, HKSJ 95% CI [{ndg_m['hksj_ci_lower']:+.3f}, {ndg_m['hksj_ci_upper']:+.3f}], p_HKSJ = {fmt_p(ndg_m['p_hksj'])}, I² = {ndg_m['I2_percent']:.1f}%) and across eyes-open PD cohorts (k = 3: d_RE = {loo_dem_m['pooled_d']:+.3f}, HKSJ 95% CI [{loo_dem_m['hksj_ci_lower']:+.3f}, {loo_dem_m['hksj_ci_upper']:+.3f}], p_HKSJ = {fmt_p(loo_dem_m['p_hksj'])}, I² = {loo_dem_m['I2_percent']:.1f}%), while conservative HKSJ intervals widened across zero when replacing combined Study 5c with AD-only Study 5a (HKSJ 95% CI [−0.114, +1.767], p_HKSJ = 0.0681, I² = 54.6%) or omitting Study 7 (p_HKSJ = 0.1164; Supplementary Table S22).

![Fig. 1](Figure_1.png){{width=6.5in}}
**Fig. 1** Parameterized [2.0, 30.0] Hz spectral effect sizes across ten contrasts (564 unique participants) showing Cohen's d (95% CI) for **(a)** five-channel frontal periodic theta (4–8 Hz), **(b)** 19-channel low-frequency periodic residual (2–4 Hz), **(c)** five-channel posterior periodic alpha (8–13 Hz), and **(d)** 19-channel global aperiodic exponent χ (\\* q_50 < 0.05, \\*\\* q_50 < 0.01, \\*\\*\\* q_50 < 0.001, † q_10 < 0.05). Study 2 (29 MDD vs. 27 HC) reflects batch-confounded acquisition, whereas neurodegenerative cohorts show positive frontal periodic theta elevation

![Fig. 2](Figure_2.png){{width=6.5in}}
**Fig. 2** Spectral estimator confounding, synthetic mechanism demonstrations, and Study 2 EDF batch forensics showing **(a)** frontal periodic theta effect sizes across [7, 14] Hz masked OLS, [1, 40] Hz `specparam`, and [2, 30] Hz `specparam`, **(b)** calibrated synthetic demonstration results (150 trials/scenario) showing negative OLS theta bias (−0.32 d in S2) and [1, 40] Hz roll-off inverted theta polarity (+1.82 d vs. true −1.16 d; bias +2.98 d in S3), and **(c)** unfiltered EDF spectra (0.5–80 Hz computed, 0.5–65 Hz shown; mean ± SEM) exposing shared Apr–Jul 2013 roll-off in MDD (n = 29) and date-matched controls (n = 4) versus 2011 (n = 9) and 50 Hz-contaminated Jan-2013 controls (n = 14)

### 3.2 Graph, Convolutional, and Riemannian Classification
Across 675 primary OMST graphs ({omst['total_node_instances']:,} nodes; Supplementary Tables S1, S4), spanning trees averaged {omst['mean_trees']:.2f} ± {omst['sd_trees']:.2f} ({omst['mean_edges']:.2f} ± {omst['sd_edges']:.2f} edges, GCE = {omst['mean_gce']:.4f} ± {omst['sd_gce']:.4f}, with no case–control GCE differences q_50 ≥ 0.087). Under 10×5 participant-grouped CV in the primary shared-control-free $k = 7$ family (Table 3, Fig. 3a, Supplementary Tables S7, S10, S20), `GCN-OMST` averaged {vt7b.loc['GCN_Random_EdgeMatched', 'gcn_mean_auc']:.3f} ({rep_nn8['GCN_OMST'].mean():.3f} across inclusive $k = 8$; {rep_p9['GCN_OMST'].mean():.3f} across $k = 9$; {mac.loc['k=7 Excl. Study 2 Batch-Confounded', 'GCN_OMST']:.3f} excluding Study 2). Primary random-effects TOST pooling ($k = 7$) over per-contrast Nadeau & Bengio (2003) variance (Supplementary Table S10b Panels C–D) established $\\pm 0.02$ AUC equivalence between `GCN-OMST` and edge-matched random `GCN-Random`\\* ({vt7b.loc['GCN_Random_EdgeMatched', 'comp_mean_auc']:.3f}; weighted Δ_RE = {vt7b.loc['GCN_Random_EdgeMatched', 'mean_diff_auc']:+.4f}, 90% CI [{vt7b.loc['GCN_Random_EdgeMatched', 'ci90_lo']:+.4f}, {vt7b.loc['GCN_Random_EdgeMatched', 'ci90_hi']:+.4f}], Holm p = {vt7b.loc['GCN_Random_EdgeMatched', 'tost02_holm_gnn4']:.4f}, 7/7 contrasts $\\le \\pm 0.02$) and dense `GCN-Full` ({vt7b.loc['GCN_Full', 'comp_mean_auc']:.3f}; Δ_RE = {vt7b.loc['GCN_Full', 'mean_diff_auc']:+.4f}, 90% CI [{vt7b.loc['GCN_Full', 'ci90_lo']:+.4f}, {vt7b.loc['GCN_Full', 'ci90_hi']:+.4f}], Holm p = {vt7b.loc['GCN_Full', 'tost02_holm_gnn4']:.4f}, 7/7 $\\le \\pm 0.02$). Equivalence against random and dense graphs held identically in $k = 8$ (Holm p = {vt8.loc['GCN_Random_EdgeMatched', 'tost02_holm_gnn4']:.4f} and {vt8.loc['GCN_Full', 'tost02_holm_gnn4']:.4f}, 8/8 $\\le \\pm 0.02$) and in $k = 7$ subsets omitting Study 5a or Study 2 (Holm p $\\le$ {vt7_nos2.loc['GCN_Random_EdgeMatched', 'tost02_holm_gnn4']:.4f}). By contrast, `GCN-Weighted-PLI` ({vt7b.loc['GCN_Weighted_PLI', 'comp_mean_auc']:.3f} in $k = 7$; Δ_RE = {vt7b.loc['GCN_Weighted_PLI', 'mean_diff_auc']:+.4f}, 90% CI [{vt7b.loc['GCN_Weighted_PLI', 'ci90_lo']:+.4f}, {vt7b.loc['GCN_Weighted_PLI', 'ci90_hi']:+.4f}], 6/7 $\\le \\pm 0.02$) did not clear $\\pm 0.02$ equivalence in primary $k = 7$ (Holm p = {vt7b.loc['GCN_Weighted_PLI', 'tost02_holm_gnn4']:.4f}), clearing only in the inclusive $k = 8$ sensitivity set (Δ_RE = {vt8.loc['GCN_Weighted_PLI', 'mean_diff_auc']:+.4f}, Holm p = {vt8.loc['GCN_Weighted_PLI', 'tost02_holm_gnn4']:.4f}, 6/8 $\\le \\pm 0.02$; weighted $\\Delta_{{\\mathrm{{RE}}}}$ differs slightly from macro-mean differences because DerSimonian–Laird weights contrasts by inverse Nadeau–Bengio variance). Isolated-node `GCN-Identity` ({vt7b.loc['GCN_Identity', 'comp_mean_auc']:.3f} in $k = 7$) showed high cross-cohort heterogeneity ($I^2$ = {vt7b.loc['GCN_Identity', 'i2_percent']:.1f}% in $k = 7$, {vt8.loc['GCN_Identity', 'i2_percent']:.1f}% in $k = 8$; contrast $\\Delta$ spanning {vt8_id_c.loc['Study 5b: Dementia FTD vs Control', 'mean_diff_auc']:+.4f} in Study 5b to {vt8_id_c.loc['Study 3: Cavanagh University Depression', 'mean_diff_auc']:+.4f} in Study 3) and remained inconclusive at $\\pm 0.02$ (3/7 and 3/8 $\\le \\pm 0.02$; $k = 7$ Holm p = {vt7b.loc['GCN_Identity', 'tost02_holm_gnn4']:.4f}; $k = 8$ p = {vt8.loc['GCN_Identity', 'tost02_holm_gnn4']:.4f}), passing $\\pm 0.04$ only in $k = 8$ (Holm p = {vt8.loc['GCN_Identity', 'tost04_holm_gnn4']:.4f}; $k = 7$: {vt7b.loc['GCN_Identity', 'tost04_holm_gnn4']:.4f}).

Neither inner-tuned `GCN-OMST-Tuned` (k = 8 mean {vdeep['GCN_OMST_Tuned']:.3f}, +0.003 over fixed `GCN-OMST`) nor compact 1,770-parameter `ShallowSpecCNN` ({vdeep['ShallowSpecCNN']:.3f}) outperformed tuned 76-D classical models (`Linear SVM` {rep_nn8['Linear_SVM'].mean():.3f}, `Tuned LR` {rep_nn8['Tuned_LogisticRegression'].mean():.3f}, `Tuned Ridge` {rep_nn8['Tuned_Ridge'].mean():.3f}, fixed `Random Forest` {rep_nn8['RandomForest'].mean():.3f}; Supplementary Table S7c Panel B). Note that in Study 4 ($N = 46$, fold training size $n \\approx 37$), fixed `GBDT` (`HistGradientBoostingClassifier` default `min_samples_leaf=20`) could not split and output constant prior predictions (OOF AUC `0.475 ± 0.000`; Supplementary Table S10c), pulling its nominal $k = 8$ mean to `0.653` versus `0.679` across the seven cohorts with $N \\ge 50$. Strikingly, a zero-parameter scalar heuristic ($\\theta_{{\\mathrm{{frontal}}}} - \\alpha_{{\\mathrm{{posterior}}}}$; Supplementary Table S24B) achieved raw ROC-AUCs of {heur_df.loc['Study 5a: Dementia AD vs Control', 'auc_raw']:.3f} (Study 5a AD), {heur_df.loc['Study 5b: Dementia FTD vs Control', 'auc_raw']:.3f} (Study 5b FTD), and {heur_df.loc['Study 5c: Dementia All (AD+FTD) vs Control', 'auc_raw']:.3f} (Study 5c Dementia All), exceeding every GCN (`0.800–0.845`), `ShallowSpecCNN` (`0.813–0.866`), and 76-D classifier (`0.810–0.860`) on dementia contrasts (note that `Oriented AUC` values in Table S24B flip sign post-hoc on discordant cohorts such as Studies 2, 3, and 6 and serve solely as polarity-upper-bound references). Sample-size learning curves (25%–100% training fractions; Supplementary Table S7c Panel C) rose monotonically without saturating in Studies 3 (`GCN-OMST` {vlc.loc[('Study 3: Cavanagh University Depression', 0.25, 'GCN_OMST'), 'mean_auc']:.3f}→{vlc.loc[('Study 3: Cavanagh University Depression', 1.0, 'GCN_OMST'), 'mean_auc']:.3f}) and 7 ({vlc.loc[('Study 7: Iowa Parkinson (ds004584)', 0.25, 'GCN_OMST'), 'mean_auc']:.3f}→{vlc.loc[('Study 7: Iowa Parkinson (ds004584)', 1.0, 'GCN_OMST'), 'mean_auc']:.3f}; Study 1 {vlc.loc[('Study 1: Sleep Deprivation (ds004902)', 0.25, 'GCN_OMST'), 'mean_auc']:.3f}→{vlc.loc[('Study 1: Sleep Deprivation (ds004902)', 1.0, 'GCN_OMST'), 'mean_auc']:.3f}), indicating that cohort sample size remains limiting, yet `GCN-OMST` and `GCN-Random`\\* stayed tightly coupled at every training fraction ($|\\Delta| \\le 0.007$; Study 7 at 100%: {vlc.loc[('Study 7: Iowa Parkinson (ds004584)', 1.0, 'GCN_OMST'), 'mean_auc']:.3f} vs. {vlc.loc[('Study 7: Iowa Parkinson (ds004584)', 1.0, 'GCN_Random_EdgeMatched'), 'mean_auc']:.3f}; `ShallowSpecCNN` {vlc.loc[('Study 7: Iowa Parkinson (ds004584)', 1.0, 'ShallowSpecCNN'), 'mean_auc']:.3f} vs. `Random Forest` {vlc.loc[('Study 7: Iowa Parkinson (ds004584)', 1.0, 'RandomForest'), 'mean_auc']:.3f}). Participant-averaged AUCs closely matched session-level AUCs in repeated-visit PD cohorts (Study 4 `GCN-OMST`: {ps_df.loc[('Study 4: UCSD Parkinson All Sessions', 'GCN_OMST'), 'participant_mean_auc_10x5']:.3f} vs. {ps_df.loc[('Study 4: UCSD Parkinson All Sessions', 'GCN_OMST'), 'session_mean_auc_10x5']:.3f}; Study 6c `Linear SVM`: {ps_df.loc[('Study 6c: UNM PD All Sessions', 'Linear_SVM'), 'participant_mean_auc_10x5']:.3f} vs. {ps_df.loc[('Study 6c: UNM PD All Sessions', 'Linear_SVM'), 'session_mean_auc_10x5']:.3f}; Supplementary Table S10c). Classification in Study 7 was unaffected by `CAR18_NoPz` ({s7_pz.loc['CAR18_NoPz', 'gcn_omst_auc']:.3f} vs. {s7_pz.loc['CAR19_RefReconPz', 'gcn_omst_auc']:.3f}), and aligned 1,000-permutation tests (Supplementary Figure S6) confirmed above-chance decoding in Study 5c (p ≤ {perms['A']['p_perm_gcn']:.4f}) and Study 7 (p ≤ {perms['B']['p_perm_gcn']:.4f}), whereas `GCN-OMST` fell inside the null in Study 6a ({perms['C']['obs_gcn_auc']:.3f}, p = {perms['C']['p_perm_gcn']:.4f}).

{t3}

Geometric and leakage audits clarified these performance limits (Fig. 3b–c, Supplementary Tables S18, S21). Across 675 primary sessions, {int(pli_s['n_indefinite_raw'])}/{int(pli_s['n_sessions'])} ({pli_s['pct_indefinite_raw']:.2f}%) symmetrized $I_{{19}} + \\mathrm{{PLI}}$ matrices were indefinite (spanning `1.33%` in Study 6 and `2.17%` in Study 4 to `23.86%` in Study 5 and `39.29%` in Study 2, where the extreme $\\lambda_{{\\min}} = -7.3697$ occurred vs. $\\ge -1.6640$ elsewhere), preventing direct Riemannian embedding without projection. Both SPD-conditioned PLI ({riem_nn8.loc[('Riemannian_Gershgorin_SPD_190D', 'Ridge')]:.3f}–{riem_nn8.loc[('Riemannian_Higham_SPD_190D', 'LR')]:.3f}) and Euclidean 171-D PLI ({riem_nn8.loc[('Euclidean_UpperTri_171D', 'Ridge')]:.3f}–{riem_nn8.loc[('Euclidean_UpperTri_171D', 'LR')]:.3f}) exceeded 0.500 in several cohorts yet stayed approximately 0.11–0.13 AUC below true SPD $19 \\times 19$ spatial covariances. Under fixed-$I_{{19}}$ Log-Euclidean mapping, spatial covariances reached {riem_nn8.loc[('Riemannian_Spatial_Cov_190D', 'RF')]:.3f} (`RF`), {riem_nn8.loc[('Riemannian_Spatial_Cov_190D', 'Ridge')]:.3f} (`Ridge`), and {riem_nn8.loc[('Riemannian_Spatial_Cov_190D', 'LR')]:.3f} (`LR`; 0.710 `RF` excluding Study 2). Strict fold-wise AIRM Fréchet congruence whitening (`RF` = {vairm_m.loc[('Foldwise_AIRM_Frechet_Z', 'RF')]:.3f}, `Ridge` = {vairm_m.loc[('Foldwise_AIRM_Frechet_Z', 'Ridge')]:.3f}, `LR` = {vairm_m.loc[('Foldwise_AIRM_Frechet_Z', 'LR')]:.3f}) trailed Identity Log-Euclidean by 0.0058–0.0133 AUC across classifiers—spanning {d['v7_airm'][(d['v7_airm']['representation']=='Foldwise_AIRM_Frechet_Z') & (d['v7_airm']['classifier']=='RF') & (d['v7_airm']['cohort'].str.contains('Study 4'))]['auc_mean'].iloc[0]:.3f} in Study 4 to {d['v7_airm'][(d['v7_airm']['representation']=='Foldwise_AIRM_Frechet_Z') & (d['v7_airm']['classifier']=='RF') & (d['v7_airm']['cohort'].str.contains('Study 7'))]['auc_mean'].iloc[0]:.3f} in Study 7—and removed a +0.0043 `RF`-specific optimism present under leaky global AIRM whitening (`LR` and `Ridge` $|\\Delta| \\le 0.0005$; Supplementary Table S21C). Finally, 10×5 session mixing shifted validation AUC bidirectionally by label concordance (`Study 1 RF` {leak.loc[('Study 1: Sleep Deprivation', 'Leaky_Subject_Mixing', 'RandomForest'), 'mean_delta_vs_strict']:+.3f}, 95% CI [{leak.loc[('Study 1: Sleep Deprivation', 'Leaky_Subject_Mixing', 'RandomForest'), 'delta_ci_lo']:+.3f}, {leak.loc[('Study 1: Sleep Deprivation', 'Leaky_Subject_Mixing', 'RandomForest'), 'delta_ci_hi']:+.3f}]; `Study 4 PD RF` {leak.loc[('Study 4: UCSD Parkinson', 'Leaky_Subject_Mixing', 'RandomForest'), 'mean_delta_vs_strict']:+.3f} [{leak.loc[('Study 4: UCSD Parkinson', 'Leaky_Subject_Mixing', 'RandomForest'), 'delta_ci_lo']:+.3f}, {leak.loc[('Study 4: UCSD Parkinson', 'Leaky_Subject_Mixing', 'RandomForest'), 'delta_ci_hi']:+.3f}]).

![Fig. 3](Figure_3.png){{width=6.5in}}
**Fig. 3** Architectural equivalence, session-mixing leakage, and matrix definiteness across 19-channel EEG benchmarks showing **(a)** 10×5 participant-grouped ROC-AUC (mean ± SD) across the k = 8 inclusive non-nested set (equivalence inference itself is anchored on the shared-control-free k = 7 family in Results 3.2) including inner-tuned `GCN-OMST-Tuned`, compact `ShallowSpecCNN`, and fold-wise AIRM Fréchet `Spatial Cov RF` (`GCN-Random*` denotes the session edge-count-matched Erdős–Rényi random graph baseline), **(b)** 10×5 ΔAUC (95% CI) under session mixing relative to strict participant grouping, and **(c)** cohort percentages of indefinite symmetrized $I_{{19}} + \\mathrm{{PLI}}$ matrices ({int(pli_s['n_indefinite_raw'])}/{int(pli_s['n_sessions'])} = {pli_s['pct_indefinite_raw']:.2f}%)

### 3.3 Cross-Cohort Transfer and Clinical Severity Prediction
Consistent with multiplicative scaling arithmetic, [2.0, 30.0] Hz `specparam` preserved χ and periodic residuals across four orders of voltage magnitude ($\\gamma \\in [0.01, 100.0]$, 285 spectra, max $|\\Delta\\chi|$ = {gchk['max_abs_diff_chi'].max():.2e}; Supplementary Table S2, Figure S3). In uncalibrated 6-pair PD transfer (Supplementary Table S19), unparameterized log~10~ power kept LR rank AUC unchanged under uniform 5× gain ({cal_raw_lr_raw:.3f}) while suffering large probability drift (mean {amp_raw_5x['lr_mean_prob_drift'].mean():.3f}, max {amp_raw_5x['lr_max_prob_drift'].max():.3f}, Brier 0.337, `RF` AUC 0.634→0.482), and dropped to LR AUC {amp_raw_mix['lr_auc'].mean():.3f} under heterogeneous site-mixed `0.5×/5.0×` gain; by contrast, `specparam` (`LR` = {cal_raw_lr_sp:.3f}, `RF` = 0.670), relative band power (`LR` = {cal_raw_lr_rel:.3f}, `RF` = 0.647), and masked-OLS residuals (`LR` = 0.659, `RF` = 0.594) all showed exact zero gain drift across both regimes. Under `Target_HC_Normative` z-scoring, `relative_band_power` achieved the highest calibrated LR AUC ({cal_thc_lr_rel['lr_auc'].mean():.3f}, Brier {cal_thc_lr_rel['lr_brier'].mean():.3f}) ahead of `specparam` residuals ({cal_thc_lr_sp['lr_auc'].mean():.3f}, balanced accuracy {cal_raw_bacc_sp:.3f}→{cal_thc_lr_sp['lr_bacc'].mean():.3f}, Brier {cal_thc_lr_sp['lr_brier'].mean():.3f}). Under disjoint 20-split `Split-Target-HC` transfer (Table 4, Fig. 4a, Supplementary Tables S15–S16), Iowa PD → UNM PD-OFF (`LR` {pd_tx.loc[('Iowa_PD', 'UNM_PD_OFF'), 'Tuned_LR']:.3f}) and Iowa PD → UCSD PD (`LR` {pd_tx.loc[('Iowa_PD', 'UCSD_PD'), 'Tuned_LR']:.3f}) generalized moderately, elevated-theta cohorts cross-transferred (`RF` {td_tx.loc[[('Sleep_Debt', 'Iowa_PD'), ('Sleep_Debt', 'Dementia_All'), ('Iowa_PD', 'Dementia_All')], 'RandomForest'].min():.3f}–{td_tx.loc[[('Sleep_Debt', 'Iowa_PD'), ('Sleep_Debt', 'Dementia_All'), ('Iowa_PD', 'Dementia_All')], 'RandomForest'].max():.3f}), discordant transfers into Study 2 degraded or inverted (`Sleep Deprivation/Dementia → Study 2`: `GCN-OMST` 0.342–0.549, `Tuned LR` 0.304–0.370, `RF` 0.513–0.541), and reverse transfers out of Study 2 inverted below chance into Dementia (`GCN-OMST` 0.254, `GCN-Identity` 0.251, `Tuned LR` 0.261, `RF` 0.537). Notably, `Study 3 → Study 2` reached the highest table entry (`GCN-OMST` 0.867, `GCN-Identity` 0.887, `RF` 0.835; vs. `0.588–0.706` reverse), reflecting shared negative polarity ($d_\\theta = -0.464$ and $-1.188$) amplified when `Split-Target-HC` standardized Study 2 against a multi-batch healthy-control pool containing 14 Jan-2013 controls alongside only four date-matched controls (Study 2 EO sensitivity in Supplementary Table S12, EC–EO theta r = {mum_conc.loc['Frontal Periodic Theta (4–8 Hz Residual)', 'pearson_r']:+.3f}).

{t4}

![Fig. 4](Figure_4.png){{width=6.5in}}
**Fig. 4** Cross-disorder external generalization and clinical severity limits showing **(a)** `Split-Target-HC` cross-disorder `Random Forest` ROC-AUC (asterisks denote diagonal 10×5 within-cohort baselines), **(b)** dementia `Split-0` MMSE out-of-fold predictions (`Random Forest`: r = {dem_all_rf['split0_r']:.3f} all [N = 88] vs. r = {dem_pt_rf['split0_r']:.3f} [OOF R² = {dem_pt_rf['r2_mean']:.3f}] patients only [N = 59]; compare Table 5 Selected Models `SVR RBF` Split-0 r = {dem_all_svr['split0_r']:.3f} and `Ridge` Split-0 r = {dem_pt_ridge['split0_r']:.3f}), and **(c)** 10×5 out-of-fold severity correlations (mean ± SD) annotated with four-model max-statistic two-sided permutation p-values (p_max)

Out-of-fold severity regressions paired with four-model max-statistic permutations demonstrated severe control-ceiling inflation (Table 5, Fig. 4b–c, Supplementary Table S14). Across all 88 Study 5 participants (including HCs at ceiling MMSE = 30.0), `SVR RBF` achieved strong MMSE prediction (10×5 r = {dem_all_svr['pearson_r_mean']:+.3f}, Split-0 r = {dem_all_svr['split0_r']:+.3f}, max-stat 2-S p = {dem_all_svr['maxstat4_perm_p_2s']:.4f}, OOF R² = {dem_all_svr['r2_mean']:+.3f}), which collapsed inside the 59 AD/FTD patients: 10×5 mean OOF R² spanned {reg_pt_mmse['r2_mean'].min():.3f} to {reg_pt_mmse['r2_mean'].max():.3f} across all four regressors (`Ridge` r = {dem_pt_ridge['pearson_r_mean']:+.3f}, max-stat 2-S p = {dem_pt_ridge['maxstat4_perm_p_2s']:.4f}; `RF` r = {dem_pt_rf['pearson_r_mean']:+.3f}; all perm p ≥ 0.111). In Iowa PD ($N = 149$: MoCA `SVR` r = {iowa_all_svr['pearson_r_mean']:+.3f}, p = {iowa_all_svr['maxstat4_perm_p_2s']:.4f}), restricting to 100 patients retained only weak linear correlation (`SVR` 10×5 r = {iowa_pt_svr['pearson_r_mean']:+.3f}, 2-S max-stat p = {iowa_pt_svr['maxstat4_perm_p_2s']:.4f}, OOF R² = {iowa_pt_svr['r2_mean']:+.3f}; invariant under `CAR18_NoPz` r = {s7_pz.loc['CAR18_NoPz', 'moca_svr_r']:+.3f}), and `UPDRS-III` showed borderline `GBDT` signal (r = {iowa_updrs_gbdt['pearson_r_mean']:+.3f}, max-stat 1-S/2-S p = {iowa_updrs_gbdt['maxstat4_perm_p_1s']:.4f} / {iowa_updrs_gbdt['maxstat4_perm_p_2s']:.4f}, `RF` 2-S p = {iowa_updrs_rf['perm_p_split0_2s']:.4f}), with every patient-only model capped at OOF R² ≤ {reg[reg['cohort_key'].str.contains('Patients')]['r2_mean'].max():.3f} (10/12 negative). Holm correction across the three clinical endpoints retained the all-participant MoCA (p = 0.039) and MMSE (p = 0.040) associations but not the UPDRS-III one (p = 0.085), and moved patient-only MoCA from p = 0.041 to p = 0.123, so no patient-level severity association survives endpoint-wise correction.

{t5}

---

## 4. Discussion

### 4.1 Principal Findings
Organizing {acc['total_unique_participants']} unique primary-cohort participants ({acc['total_analyzed_sessions']} primary sessions; {acc['total_spectra'] // 19} total recordings) into one executable Python benchmark isolates three reproducibility bottlenecks that are usually conflated. Stage 1 shows that an interior [2.0, 30.0] Hz fit window protects group effect sizes from both archive-level roll-off attenuation and window-matched estimator divergence against masked OLS (Study 3: −0.464 vs. −0.669; Δd = −0.204, p = 0.0020), and that auditing the archived EDF files exposes an apparent diagnosis effect that cannot be disentangled from a recording-batch effect (Study 2: −1.188 to −0.082 once the January-2013 controls are removed). Stage 2 shows that, across harmonized 19-channel cohorts of 31 to 149 participants, graph topology carries no measurable advantage: in the shared-control-free primary family (k = 7), OMST, edge-matched random, and dense graphs are equivalent within ±0.02 AUC (whereas WPLI reaches ±0.02 equivalence only in inclusive k = 8), and neither an inner-tuned GCN (0.708) nor a 1,770-parameter spectral CNN (0.709) exceeds regularized linear (0.721), Log-Euclidean spatial covariance (0.724), or fold-wise AIRM (0.718) baselines. Stage 3 shows that cross-centre accuracy survives only where spectral phenotypes agree, and that group-level separation does not become patient-level severity prediction. The three stages share one inference principle: what first looks like a model effect is frequently an estimator, provenance, or validation-design effect.

### 4.2 Spectral Estimation and Data Provenance
Extending Donoghue et al. (2022) and Gerster et al. (2022), who characterized software filter skirts and synthetic shoulders, these results show that public EDF archives can carry recording-batch-specific spectral attenuation that leaves no trace in the header (identical `HP:0.5 Hz LP:80 Hz` stamps on both the attenuated Apr–Jul 2013 and the flat 2011 recordings), alongside January-2013 6 Hz and 50 Hz noise bursts (d = +3.347 between control batches alone). Naming those date strata does not diminish the open contribution of Mumtaz et al. (2017); it lets secondary analyses stratify Study 2 instead of reading acquisition-batch spectral slope, which on its own separates batches at AUC 0.80–0.88, as depression neurophysiology (Mahato & Paul, 2020; Saeedi et al., 2021). Two boundary conditions follow. Because only four controls share the MDD recording window, the diagnosis term and the batch term cannot be separated, so the defensible statement is confounding, not collinearity. And because the attenuation is visible only in the archived signal, its physical origin — amplifier stage, anti-alias filter, or export pipeline — stays unattributed. Study 3 (`ds003478`) is an undergraduate BDI-II screen rather than clinically ascertained MDD, so analogue and clinical cohorts should not be pooled (Knott et al., 2001; Olbrich & Arns, 2013; Newson & Thiagarajan, 2019). What shows directionally consistent positive polarity is neurodegenerative frontal periodic theta elevation across PD and dementia cohorts (k = 4: d_RE = {ndg_m['pooled_d']:+.3f}, DL p = {fmt_p(ndg_m['p_value'])}, HKSJ p = {fmt_p(ndg_m['p_hksj'])}; eyes-open PD k = 3: d_RE = {loo_dem_m['pooled_d']:+.3f}, HKSJ p = {fmt_p(loo_dem_m['p_hksj'])}), with the caveat that conservative HKSJ intervals remain sensitive to small-k cohort choice (p_HKSJ = 0.0681 with AD-only Study 5a). By contrast, posterior alpha power (strongly elevated in UNM PD [d = +1.044] yet near null in Iowa and UCSD PD [d = +0.011 to +0.154]) and posterior IAPF slowing (−0.742 Hz in Iowa PD versus non-significant shifts in UCSD/UNM and +0.370 Hz in Study 3) exhibit substantial cross-cohort heterogeneity (Stoffers et al., 2007; Cavanagh et al., 2018; Anjum et al., 2024).

### 4.3 Neurophysiological Interpretation
A convergent spectral direction is not evidence of a shared mechanism. Frontal theta rises under acute sleep deprivation, in PD, and in dementia, yet the physiology behind each rise differs: sleep loss shifts the balance between homeostatic pressure and alerting, PD reorganizes oscillatory coupling in a degenerating motor system, and dementia slowing accompanies broad loss of cortical processing efficiency. Reporting these as a convergent theta polarity, alongside heterogeneous posterior alpha and IAPF responses across cohorts, keeps the claim inside what the measurements support. The same restraint applies to the aperiodic exponent: it describes spectral shape on the same fit that yields periodic peaks, and it is not a direct assay of excitation-inhibition balance. The studies that relate exponent to E/I ratio (Voytek et al., 2015; Gao et al., 2017) supply interpretive background, not identification, and no independent E/I measurement exists in these archives. Sensor-level coupling carries a parallel caveat. Phase-lag index suppresses but does not remove volume conduction, common-reference leakage, and electrode-level noise, so sensor PLI is not source connectivity, and OMST is a data-driven cost threshold on a sensor graph rather than an anatomical network. Finally, gain invariance is a property shared by all scale-canceling features—including relative band power and masked-OLS residuals as well as `specparam`—not a classifier advantage: the aperiodic offset absorbs multiplicative voltage scaling analytically, whereas device noise, impedance, and reference choice are untouched by that arithmetic.

### 4.4 Graph Topology and Model Complexity
Why does complexity fail to translate into generalization here? Four constraints act together. Downsampling five native 32- or 64-channel arrays alongside two native 19-channel recordings to a harmonized 19-electrode 10–20 subset caps spatial resolution, so OMST edges summarize a coarse sensor graph whose topology cannot encode fine disease circuitry; an edge-matched random graph therefore carries comparable information. Cohorts of 31 to 149 participants bound what a high-capacity model can estimate, and while learning curves still rise at 100% training data in Studies 3 and 7—indicating sample-size limitation—`GCN-OMST` and `GCN-Random`\\* follow indistinguishable trajectories (`|Δ| ≤ 0.007`) at every training fraction, showing that the topological null holds across sample sizes inside this regime. Acquisition heterogeneity across seven archives contributes variance no architecture can absorb, and no target-domain labels were used for adaptation. Under these conditions regularized linear models, Riemannian spatial covariances, and even the zero-parameter θ−α slowing heuristic (`0.863–0.878` raw AUC on dementia contrasts) stay competitive with or exceed deep architectures (`GCN-OMST-Tuned` 0.708; `ShallowSpecCNN` 0.709) because their inductive bias matches a low-dimensional 19-channel problem. The negative result is explicitly scoped to this harmonized 19-channel sensor montage at modest sample sizes ($N = 31$–$149$): it says nothing about native 64–256-channel or source-space connectomes or archives above a thousand participants, and it does not establish that OMST is uninformative, only that its topology adds no accuracy beyond edge count here. The geometry audit sharpens this distinction: because PLI is a non-linear pairwise phase statistic rather than an inner-product kernel, $I_{{19}} + \\mathrm{{PLI}}$ indefiniteness (11.70% pooled, ranging from `1.33%` in Study 6 to `39.29%` in Study 2 where $\\lambda_{{\\min}} = -7.3697$) is mathematically expected and warns against unconditioned manifold use, while the 0.11–0.13 AUC gap between PLI (0.583–0.604) and spatial covariances (`0.724` Identity Log-Euclidean RF; `0.718` strict fold-wise AIRM RF after removing `+0.0043` RF-specific global leakage) reflects richer broadband amplitude and cross-channel covariance information rather than definiteness alone (Saeb et al., 2017; Brookshire et al., 2024).

### 4.5 Cross-Cohort Transfer and Clinical Prediction
Transfer results are calibration-assisted, not zero-shot. Standardization statistics came from target-domain controls, no target patient label entered training, and the numbers therefore bound what unsupervised re-centring can buy: Iowa to UCSD and Iowa to UNM PD reached about 0.74 to 0.75 AUC, discordant cross-disorder pairs involving batch-confounded Study 2 fell to `0.254–0.549` (`GCN-OMST`; `Tuned LR` `0.261–0.370`; `RF` `0.513–0.541`, with $<0.50$ reflecting reversed polarity), whereas `Study 3 → Study 2` reached `0.867` because pooled multi-batch target healthy-control z-scoring converted Study 2's large control-batch spread into artificial alignment along Study 3's negative polarity. Accuracy also tracked the size of the calibration half, which is why small-control variance is reported cell by cell (Rutherford et al., 2022). The severity results mark a firmer boundary. With controls included, MMSE is predictable at r = +0.431, but that correlation is carried by patients at ceiling and by controls pinned at 30.0; inside the 59 AD/FTD patients every regressor fails (OOF R² −0.110 to −0.047, permutation p ≥ 0.111), and patient-only Iowa PD endpoints explain at most 3.5% of variance with 10 of 12 models negative. Endpoint-wise Holm correction leaves no patient-level severity association standing (patient-only MoCA 0.123). Between-group separation and within-patient severity are different problems, and only the first is addressed by this benchmark. The three-endpoint family used for that correction was specified after the four-model max-statistic results were seen, so the corrected values above are exploratory rather than confirmatory.

### 4.6 Limitations and Future Directions
Five limitations bound the claims. Harmonizing five 32- or 64-channel arrays alongside two 19-channel recordings to 19 shared electrodes restricts spatial resolution and precludes source-space attribution; all cohorts are resting-state, so task-dependent dynamics are untested; devices, references, and durations differ, with roughly 41 s clean segments in Study 6; within-cohort sample sizes of 31 to 149 limit both model capacity and the precision of heterogeneity estimates at small k (von Hippel, 2015); and target-domain calibration, while label-free, is not zero-shot generalization. Two reporting gaps also remain, since Study 2 lacks individual participant ages and primary execution used release candidate `specparam v2.0.0rc7`, cross-verified across all 13,927 spectra against stable `fooof v1.1.1`. Prospective multi-site designs with preregistered splits, replication in high-density and source-space data, longitudinal severity modelling that respects the within-patient floor, and provenance metadata (recording date, filter chain, amplifier) released as a condition of archive reuse would each remove a boundary identified here.

---

## 5. Conclusions

Across {acc['total_unique_participants']} unique primary-cohort participants ({acc['total_analyzed_sessions']} primary sessions; {acc['total_spectra'] // 19} total recordings) from seven public archives harmonized to 19 channels, this three-stage neuroinformatics benchmark yields three conclusions. First, passband-interior [2.0, 30.0] Hz `specparam` fits protect against window-matched OLS divergence and roll-off distortion, while raw EDF forensics uncover hidden duplicates and batch-date roll-off confounding Study 2 alongside directionally positive neurodegenerative frontal theta elevation ($k = 4$, d_RE = +0.787; eyes-open PD $k = 3$, d_RE = +0.709). Second, in harmonized 19-channel cohorts ($N = 31$–$149$), `GCN-OMST` (`0.692` in primary $k = 7$) is statistically equivalent within ±0.02 AUC to edge-matched random and dense graphs (`k = 7` Holm p = 0.0072), whereas WPLI passes only in inclusive $k = 8$ (Holm p = 0.037 vs. 0.0738 in $k = 7$); furthermore, neither tuned `GCN-OMST` (0.708) nor `ShallowSpecCNN` (0.709) surpasses `Linear SVM` (0.721), Identity Log-Euclidean RF (0.724), or fold-wise AIRM spatial covariance RF (0.718). Third, expected $I_{{19}} + \\mathrm{{PLI}}$ indefiniteness (11.70%), bidirectional session-mixing leakage, and a ≤ 3.5% patient-only OOF R² severity ceiling define concrete reproducibility guardrails for quantitative EEG workflows.

---

## Information Sharing Statement

All seven datasets remain permanently accessible under their original repository DOIs and licenses: **Study 1** (`ds004902`, CC0: https://doi.org/10.18112/openneuro.ds004902.v1.1.0; Xiang et al., 2024); **Study 2** (`4244171`, CC BY 4.0: https://doi.org/10.6084/m9.figshare.4244171.v5; Mumtaz et al., 2017); **Study 3** (`ds003478`, CC0: https://doi.org/10.18112/openneuro.ds003478.v1.1.0; Cavanagh et al., 2019); **Study 4** (`ds002778`, CC0: https://doi.org/10.18112/openneuro.ds002778.v1.0.5; Rockhill et al., 2020); **Study 5** (`ds004504`, CC0: https://doi.org/10.18112/openneuro.ds004504.v1.0.6; Miltiadous et al., 2023); **Study 6** (`ds003490`, CC0: https://doi.org/10.18112/openneuro.ds003490.v1.1.0; Cavanagh et al., 2018); and **Study 7** (`ds004584`, CC0: https://doi.org/10.18112/openneuro.ds004584.v1.0.0; Singh et al., 2023). The complete analysis and manuscript-build code, citation metadata, pinned dependency set, derived session-feature table, participant-grouped fold partitions, and out-of-fold predictions are archived publicly at `{GITHUB_URL}` (release tag `{RELEASE_TAG}`; MIT Licence for code, CC BY 4.0 for derived tables, with per-source licence terms recorded inside the archive; a permanent archival software DOI will be linked from that release record), with full supplementary tables and figures embedded directly in `Online Resource 1`.

---

## Statements and Declarations

### Funding
This research received no specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

### Competing Interests
The author declares no financial or non-financial competing interests.

### Artificial Intelligence (AI) Disclosure
Generative AI and large-language-model coding assistants were used to help draft analysis pipeline code, format summary tables, and refine English manuscript phrasing during preparation. The author manually inspected all preprocessing logic, cryptographic file hashes, cross-validation boundaries, statistical outputs, and manuscript text against raw archives and deterministic outputs, and assumes full responsibility for all scientific claims.

### Ethics Approval and Consent to Participate
This computational resource study performed secondary analysis exclusively on de-identified, publicly accessible open-access EEG archives and involved no direct human-subjects recruitment or intervention. Ethical approval and written informed consent for original data collection were obtained by the respective primary investigators at Southwest University (`H20039`, `ds004902`), Universiti Sains Malaysia (`USM/JEPeM/1401015`, Figshare `4244171`), University of New Mexico IRB (`ds003478` and `ds003490`), UC San Diego HRPP (`ds002778`), AHEPA University Hospital (`142/12-04-2023`, `ds004504`), and University of Iowa IRB (`201707828`, `ds004584`).

### Consent for Publication
Not applicable (secondary computational analysis of de-identified public archives; no identifiable individual participant data or images are published).

### Author Contributions (CRediT)
Chushu Tan: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Writing – review & editing, Visualization, Project administration.

---

## References

{refs_md}
"""
    return md


# ==============================================================================
# Online Resource 1 (Supplementary Tables S1-S28 + Figs S1-S6)
# ==============================================================================
def build_supplementary_material(d: dict) -> str:
    omst, acc = d["master"]["omst_topology"], d["master"]["accounting"]
    s1_df, gain_chk, bio_exp, lofo, hparam = d["s1_omst"], d["gain_chk"], d["bio_exp"], d["lofo"], d["hparam"]
    cls0, sim_mc, boot_d, mum_eo = d["cls0"], d["sim_mc"], d["boot_d"], d["mum_eo"]
    mum_conc, mum_tx, med, reg, pd_tx, td_tx = d["mum_conc"], d["mum_tx"], d["med"], d["reg"], d["pd_tx"], d["td_tx"]
    anc, anc_dur, leak, gc, rep10 = d["ancova"], d["anc_dur"], d["leakage"], d["gain_cal"], d["rep10"]
    pli_a, pli_s, riem, meta_df, fit_df = d["pli_audit"], d["pli_sum"].iloc[0], d["riem"], d["meta"], d["fit"]
    iapf_df, heur_df, ep_df, unm_sens = d["iapf"], d["heur"], d["ep_audit"], d["unm_sens"]
    mum_dups, mum_for, s2_unf, grid2d, feq = d["mum_dups"], d["mum_forensic"], d["s2_unfilt"], d["grid2d"], d["fooof_eq"]
    s7_pz, part_sess, tost_v6, macro_v6 = d["s7_pz"], d["part_sess"], d["tost_v6"], d["macro_v6"]
    scov_fm, s2_181, fooof_full = d["scov_fm"], d["s2_181"], d["fooof_full"]
    v7_tost, v7_airm, v7_deep, v7_lc = d["v7_tost"], d["v7_airm"], d["v7_deep"], d["v7_lc"]

    parts = [f"""# Online Resource 1: Supplementary Material

**Article Title:** {EXACT_TITLE}  
**Journal:** *{JOURNAL_NAME}* ({PUBLISHER_NAME})  
**Author:** {AUTHOR_NAME}^1,2†^  
^1^ {AFFIL_1}  
^2^ {AFFIL_2}  
^†^ Correspondence: {CORRESPONDENCE}

---

## Contents

### Extended Supplementary Methods
- **Section S1.1:** Interior [2.0, 30.0] Hz Parameterized Spectral Decomposition (`specparam v2.0.0rc7`) and 2D Grid Sensitivity
- **Section S1.2:** Orthogonal Minimum Spanning Tree (OMST) Graph Extraction and Cost Efficiency
- **Section S1.3:** Analytical Scaling Arithmetic and Non-Multiplicative Site Boundaries
- **Section S1.4:** `NormativeGCN` Architecture and Training Protocol

### Supplementary Figures (`Fig. S1–S6`)
- **Fig. S1:** Single-Subject Interior [2.0, 30.0] Hz `specparam` vs. Masked-OLS Illustration
- **Fig. S2:** Canonical 19-Channel 10–20 OMST Connectome Topology (`N = 675` primary graphs)
- **Fig. S3:** Empirical Gain-Invariance Verification Across Four Orders of Magnitude (`n = 285` spectra)
- **Fig. S4:** Grand-Average Welch Power Spectra (1–40 Hz) and [2.0, 30.0] Hz Residuals Across 7 Cohorts
- **Fig. S5:** Seven-Cohort Participant Flow, QC Exclusions, and Study 2 SHA-256 Deduplication
- **Fig. S6:** Aligned 1,000-Permutation Retraining Distributions (`GridSearchCV Tuned LR` and `GCN-OMST`)

### Supplementary Tables (`Table S1–S28`)
- **Table S1:** Canonical 19-Channel Coordinates and Empirical OMST Metrics Across `675` Primary Graphs
- **Table S2:** Empirical Gain-Invariance Audit Across `285` Spectra (`[2.0, 30.0] Hz` Solver)
- **Table S3:** Cohort Designs, Demographics, Hardware Systems, and Clinical Scales
- **Table S4:** Complete 50-Test Multi-Cohort Biophysical Summary (`[2.0, 30.0] Hz` `specparam`)
- **Table S5:** Canonical 19-Channel 10–20 Label Harmonization Mapping
- **Table S6:** Single-Biomarker Baselines and Leave-One-Feature-Out `NormativeGCN` Ablations (Split-0)
- **Table S7, S7b, S7c:** `NormativeGCN`, `GCN-OMST-Tuned`, Compact `ShallowSpecCNN` (`1,770` Params), Classical Grids, and Sample-Size Learning Curves (`25%–100%`)
- **Table S8:** Preprocessing Specifications Across All Seven Datasets
- **Table S9:** Verified Computational Environment (`requirements_lock.txt`) and Open Repository (`v6.0.0`)
- **Table S10, S10b, S10c:** Extended Model Comparison, Per-Contrast `Nadeau & Bengio (2003)` + Random-Effects `TOST` (`DL`/`HKSJ`), and Participant- vs. Session-Level AUCs (Studies 4 & 6c)
- **Table S11:** Empirical-Variance-Calibrated Monte Carlo Simulation and Bootstrap Paired Δd Contrasts
- **Table S12:** Study 2 Secondary Eyes-Open Benchmark (`N = 58` unique EO) and State-Matched Transfer
- **Table S13:** Within-Subject Paired Dopaminergic Medication Comparisons (`UNM N = 25` & UCSD `N = 15`)
- **Table S14:** Complete 20-Row 10×5 & Split-0 Clinical Scale Regression Benchmark With Paired Max-Stat Permutations
- **Table S15 & S16:** Leak-Free 50/50 `Split-Target-HC` Cross-Site PD and Cross-Domain Transfer Matrices
- **Table S17:** Complete Age-Adjusted ANCOVA Across Four EEG Markers
- **Table S18:** 10×5 Repeated Validation Leakage Quantification Across Repeated-Session Cohorts
- **Table S19:** Cross-Site PD Calibration Ablation and Gain Stress-Testing
- **Table S20:** True 10×5 Repeated Participant-Grouped Cross-Validation Summary Across All `12` Contrasts × `13` Models
- **Table S21:** PLI Matrix Definiteness Audit (`675` Sessions), Spatial Covariance Riemannian Baselines, and Fold-Wise `AIRM` Fréchet-Mean Congruence Whitening Check
- **Table S22:** Random-Effects Meta-Analysis (`DL`, `HKSJ`, `K = 6` & `K = 5` Omit Study 2) and Leave-One-Out Suite
- **Table S23:** Per-Cohort `specparam v2.0.0rc7` Diagnostics (`[1.0, 40.0]` vs. `[2.0, 30.0] Hz`)
- **Table S24:** Posterior Individual Alpha Peak Frequency (`IAPF`) and 10×5 Heuristic Slowing Benchmarks
- **Table S25:** Clean Epoch Balance, Joint Age + Duration ANCOVA, and UNM Pure EO vs. Pure EC Sensitivity
- **Table S26:** Figshare `4244171` (Study 2) Duplicate Hashing, Batch Sensitivity, Unfiltered EDF Profiles, and Full `181`-File Accounting
- **Table S27:** Complete 25-Configuration 2D Grid (105 Cohort Evaluations across `[1.0–3.0] × [25.0–45.0] Hz`) and Full `13,927`-Spectrum Stable `fooof v1.1.1` Verification
- **Table S28:** Study 7 (`Iowa PD ds004584`, `N = 149`) `Pz` Online-Reference CAR vs. `18`-Channel Real CAR vs. Spherical-Spline `Pz` Sensitivity

---

## Section S1. Extended Supplementary Methods

### S1.1 Interior [2.0, 30.0] Hz Parameterized Spectral Decomposition (`specparam v2.0.0rc7`)
Welch PSDs (`4.0 s` epochs, `2.0 s` Hamming sub-windows, `50%` overlap, `0.50 Hz` step) were parameterized via `SpectralGroupModel` in `specparam v2.0.0rc7` (`aperiodic_mode='fixed'`, `peak_width_limits=[1.0, 12.0]` Hz, `max_n_peaks=6`, `min_peak_height=0.05` B, `peak_threshold=2.0` SD) over primary `[2.0, 30.0] Hz`, edge `[1.0, 40.0] Hz`, and a 25-configuration 2D sensitivity grid (`105` cohort evaluations across `[1.0–3.0] × [25.0–45.0] Hz`):

$$\\log_{{10}} \\mathrm{{PSD}}(f) = (b - \\chi \\log_{{10}} f) + \\sum_{{n=1}}^N a_n \\exp\\left(-\\frac{{(f - c_n)^2}}{{2 w_n^2}}\\right)$$

### S1.2 Data-Driven Connectomics via Orthogonal Minimum Spanning Trees (OMST)
Across 675 canonical primary graphs ({omst['total_node_instances']:,} nodes), iterative Kruskal OMST trees maximizing GCE averaged {omst['mean_trees']:.2f} ± {omst['sd_trees']:.2f} trees ({omst['pct_tree_1']:.2f}% M = 1, {omst['pct_tree_2']:.2f}% M ≥ 2), {omst['mean_edges']:.2f} ± {omst['sd_edges']:.2f} edges, GCE = {omst['mean_gce']:.4f} ± {omst['sd_gce']:.4f}, and 0.0% isolated nodes.

### S1.3 Elementary Gain Scaling and Non-Multiplicative Boundaries
Multiplying time-series voltage by scalar $k > 0$ adds $2\\log_{{10}}(k)$ uniformly across $\\log_{{10}}$ Welch power, absorbed analytically into offset $b' = b + 2\\log_{{10}}(k)$. Upstream roll-offs, line noise, references, and demographic batch shifts are non-multiplicative and require archive auditing and fold-nested standardization.

### S1.4 `NormativeGCN` Architecture
Pure-PyTorch `NormativeGCN` (`src/harmonizer_and_graph.py`) processes $N_{{\\mathrm{{ch}}}} \\times 4$ z-scored features and $N_{{\\mathrm{{ch}}}} \\times N_{{\\mathrm{{ch}}}}$ adjacency ($A + I$, evaluated both as binary `GCN_OMST` and PLI-weighted $A_{{\\mathrm{{bin}}}} \\odot \\mathrm{{PLI}}$), applying `4→32→32` symmetric-normalized graph convolutions (Dropout 0.25), concatenated mean+max pooling (64-D), and `64→32→2` MLP classification totaling 3,362 parameters (Adam `lr=0.005`, `wd=1e-4`, 50 fixed epochs).

---

## Supplementary Figures

![Fig. S1](fig_S1_specparam_example.png){{width=6.3in}}
**Fig. S1** Single-subject real spectrum (`Study 5` AD participant `sub-018`, `Ch Fz`) illustrating **(a)** [2.0, 30.0] Hz `specparam` versus [7, 14] Hz-masked OLS fit (χ_OLS = 1.287 vs. `specparam` χ = 1.074) and **(b)** flattened periodic residuals showing OLS attenuation in the 4–8 Hz theta band (R² = 0.954, MAE = 0.083 B)

![Fig. S2](fig_S2_omst_topology.png){{width=6.0in}}
**Fig. S2** Canonical 19-channel 10–20 OMST connectome topology across 675 primary graphs ({omst['mean_edges']:.2f} edges, 0.0% isolated nodes)

![Fig. S3](fig_S3_gain_invariance.png){{width=6.2in}}
**Fig. S3** Empirical scaling stability across 285 EEG spectra ($k \\in [0.01, 100.0]$) showing **(a)** exact $2\\log_{{10}}(k)$ aperiodic offset tracking and **(b)** < {gain_chk['max_abs_diff_chi'].max():.2e} parameter drift

![Fig. S4](fig_S4_cohort_spectra.png){{width=6.5in}}
**Fig. S4** Cohort-averaged Welch power spectra (`1–40 Hz`) and interior `[2.0, 30.0] Hz` periodic residuals across **(a)–(g)** all seven primary cohorts (Study 2 de-duplicated: `29 MDD vs. 27 HC EC`)

![Fig. S5](fig_S5_enrollment_flowchart.png){{width=6.4in}}
**Fig. S5** Seven-cohort participant accounting, pre-analysis QC exclusions, Study 2 `181`-EDF auditing (`6` nominal participants lacked an EC recording on disk, `2` EC and `2` EO duplicate recordings removed `737 → 733`, `53` EC–EO overlap = `61` unique Study 2 / `569` total unique individuals, `H S15 EO` ID-prefixed skip, and `61` excluded TASK files), Study 6 pure-EO isolation, and Study 7 `18`-channel sensitivity flow

![Fig. S6](fig_S6_permutation_tests.png){{width=6.5in}}
**Fig. S6** Aligned 1,000-permutation retraining null distributions across **(a)–(d)** four within-cohort benchmarks and **(e)–(f)** two `Split-Target-HC` transfer pairs using identical `GridSearchCV Tuned LR` and participant-cluster splits

---

## Supplementary Tables

### Table S1. Canonical 19-Channel Coordinates and Empirical OMST Metrics Across All `675` Primary Graphs
| Channel | Region | X | Y | T1 Deg | T2 Deg | Comb Deg | Empirical Mean Degree | Betweenness Centrality | Clustering Coeff |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"""]

    for _, r in s1_df.iterrows():
        parts.append(f"| {r['channel']} | {r['region']} | {r['proj_x']:+.2f} | {r['proj_y']:+.2f} | {int(r['tree1_deg'])} | {int(r['tree2_deg'])} | {int(r['combined_deg'])} | {r['emp_deg_mean']:.2f} ± {r['emp_deg_sd']:.2f} | {r['betw_mean']:.3f} ± {r['betw_sd']:.3f} | {r['clus_mean']:.3f} ± {r['clus_sd']:.3f} |")
    parts.append(f"| Total / Mean | 19 Channels | — | — | 18 edges | 18 edges | 36 edges | {omst['mean_edges']:.2f} ± {omst['sd_edges']:.2f} edges | — | — |")

    parts.append("""
### Table S2. Empirical Scaling Verification of Interior [2.0, 30.0] Hz `specparam` Across 285 Spectra
| Gain Factor (k) | Spectra (n) | Expected Offset 2 log10(k) (B) | Measured Offset Shift Mean (B) | Max Abs(Δχ) Across 285 Spectra | Max Abs(Δθ_resid) (B) |
| :---: | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in gain_chk.iterrows():
        parts.append(f"| {r['gain_k']:.2f} | {int(r['n_spectra'])} | {r['expected_offset_shift']:+.5f} | {r['measured_offset_shift_mean']:+.5f} | {r['max_abs_diff_chi']:.2e} | {r['max_abs_diff_theta_resid']:.2e} |")

    parts.append("""
### Table S3. Multi-Cohort Study Designs, Demographics, Hardware Systems, and Clinical Scales
| Study ID | Dataset & Setting | Analyzed N (Pts / Sess) | Group Breakdown | Age Years (Mean ± SD) | Female (%) | Native Hardware | Sampling Rate | Protocol / Assessments |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- | :---: | :--- |
| Study 1 | Sleep Deprivation (`ds004902`) | 71 / 142 | SD (71) vs. NS (71) [Paired] | 20.0 ± 1.4 | 47.9% | BrainVision actiCHamp (64 Ch) | 500 → 250 Hz | 36 h monitored wakefulness crossover (EO) |
| Study 2 | Outpatient MDD (`Figshare 4244171`) | 56 / 56 (+58 EO uniq.; 53 overlap; 61 unique indiv.) | 29 MDD vs. 27 HC EC (31 vs. 27 EO) | MDD 40.3 ± 12.9; HC 38.2 ± 15.6 (cohort summary) | 37.9% | 19-ch clinical linked-ear (`-LE`) system | 256 → 250 Hz | DSM-IV MDD; 6 nominal lacked EC on disk; 2 SHA-256 dup pairs (-2 EC, -2 EO; `737→733`) + 3 batch regimes |
| Study 3 | Univ. Depression (`ds003478`) | 119 / 119 | BDI ≥ 14 (44) vs. ≤ 7 (75) | 19.4 ± 2.0 (N=118) | 60.5% | BioSemi ActiveTwo (64 Ch) | 500 → 250 Hz | EO screening; SCID (11 curr, 11 past MDD, 8 non-MDD, 14 unint.) |
| Study 4 | UCSD PD (`ds002778`) | 31 / 46 | PD (15 ON + 15 OFF) vs. HC (16) | PD 63.2 ± 8.1; HC 63.5 ± 9.6 | 54.8% | BioSemi ActiveTwo (32 Ch) | 512 → 250 Hz | EO fixation; counterbalanced ON vs. ≥ 12 h OFF |
| Study 5 | AHEPA Dementia (`ds004504`) | 88 / 88 | AD (36), FTD (23), HC (29) | AD 72.8 ± 7.9; FTD 68.2 ± 7.3; HC 70.1 ± 6.8 | 55.7% | Nihon Kohden (19 Ch) | 500 → 250 Hz | EC; MMSE (AD 17.8 ± 4.5, FTD 22.2 ± 4.8, HC 30.0) |
| Study 6 | UNM PD (`ds003490`) | 50 / 75 | PD (25 ON + 25 OFF EO) vs. HC (25 EO) | PD 67.4 ± 8.7; HC 69.1 ± 8.2 | 42.0% | BrainVision (64 Ch) | 500 → 250 Hz | Pure 60s EO rest (+74 pure EC sens); ≥ 15 h washout |
| Study 7 | Iowa PD (`ds004584`) | 149 / 149 | PD (100 ON) vs. HC (49) | PD 68.5 ± 8.1; HC 70.9 ± 7.6 | 42.3% | BrainVision (64 Ch, Pz ref) | 500 → 250 Hz | EO (PD ON med); MoCA (25.1 ± 3.6) & UPDRS-III (12.5 ± 7.1) |

### Table S4. Complete 50-Test Multi-Cohort Biophysical Summary (`[2.0, 30.0] Hz` `specparam`)
| Cohort | Marker | N (Case/Ref) | t-Stat | Exact df | Raw p | Pooled FDR q_50 | Per-Marker q_10 | Cohen's d [95% CI] | Sig |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in bio_exp.iterrows():
        parts.append(f"| {r['cohort']} | {r['marker']} | {int(r['n_case'])}/{int(r['n_ctrl'])} | {r['t_statistic']:+.3f} | {r['df_satterthwaite']:.1f} | {fmt_p(r['p_value'])} | {fmt_p(r['fdr_q_50'])} | {fmt_p(r['fdr_q_10'])} | {r['cohens_d']:+.3f} [{r['ci_lower']:+.3f}, {r['ci_upper']:+.3f}] | {fmt_sig(r['fdr_q_50'])} |")

    parts.append("""
### Table S5. Canonical 19-Channel 10–20 Label Harmonization Mapping Across Seven Datasets
| Canonical 10–20 | Region | Study 1 (64 Ch) | Study 2 (19 Ch) | Study 3 (64 Ch) | Study 4 (32 Ch) | Study 5 (19 Ch) | Study 6 (64 Ch) | Study 7 (64 Ch) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fp1 / Fp2 | Frontopolar | Direct | `EEG Fp*-LE` | Direct | Direct | `EEG Fp*` | Direct | Direct |
| F7/F3/Fz/F4/F8 | Frontal | Direct | `EEG F*-LE` | Direct | Direct | `EEG F*` | Direct | Direct |
| T7 / T8 | Mid-Temporal | Direct | `T3 / T4` mapped | Direct | Direct | `T3 / T4` mapped | Direct | Direct |
| C3 / Cz / C4 | Central | Direct | `EEG C*-LE` | Direct | Direct | `EEG C*` | Direct | Direct |
| P7 / P8 | Post-Temporal | Direct | `T5 / T6` mapped | Direct | Direct | `T5 / T6` mapped | Direct | Direct |
| P3 / P4 / O1 / O2 | Parietal / Occipital | Direct | `-LE` suffix | Direct | Direct | `EEG` prefix | Direct | Direct |
| Pz | Parietal Midline | Direct | `EEG Pz-LE` | Direct | Direct | `EEG Pz` | Direct | Online-ref CAR reconstr. |

### Table S6. Single-Biomarker Baselines and Leave-One-Feature-Out `NormativeGCN` Ablations (Split-0)
| Cohort Contrast | Single θ | Single δ | Single α | Single χ | Single GCE | GCN Full | Ablate θ | Ablate δ | Ablate α | Ablate χ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in lofo.iterrows():
        parts.append(f"| {r['cohort']} | {r['Single_Theta_auc']:.3f} | {r['Single_Delta_auc']:.3f} | {r['Single_Alpha_auc']:.3f} | {r['Single_Chi_auc']:.3f} | {r['Single_GCE_auc']:.3f} | {r['GCN_Full4_auc']:.3f} | {r['GCN_Ablate_Theta_auc']:.3f} | {r['GCN_Ablate_Delta_auc']:.3f} | {r['GCN_Ablate_Alpha_auc']:.3f} | {r['GCN_Ablate_Chi_auc']:.3f} |")

    parts.append("""
### Table S7. `NormativeGCN` Architecture and Optimization Specifications
| Component | Exact Specification | Parameter Breakdown |
| :--- | :--- | :--- |
| Engine & Module | PyTorch 2.8.0 (`NormativeGCN`) | `src/harmonizer_and_graph.py` |
| Input Tensor | `N_ch` nodes × 4 z-scored features | Fold-nested control standardization |
| GCN Layers | 2× `PurePyTorchGCNLayer` (`4→32→32`, ReLU, Dropout 0.25) | 160 + 1,056 = 1,216 params (`GCN-OMST` & `GCN-WPLI`) |
| Global Readout | Concatenated Mean + Max Pool across nodes | 64-D representation |
| MLP Head | `Linear(64→32) → ReLU → Dropout(0.25) → Linear(32→2)` | 2,080 + 66 = 2,146 params |
| Optimization Scope | 3,362 trainable parameters; Fixed 50 Adam epochs (`lr=0.005`, `wd=1e-4`) | Evaluated on final epoch without early stopping or inner tuning |

### Table S7b. Classical and Univariate Baseline Configurations (4 Inner-Tuned Linear/Kernel vs. 2 Fixed Tree Models)
| Model Identifier | Input Space | Inner Tuning / Settings | Estimator |
| :--- | :--- | :--- | :--- |
| `Tuned_LogisticRegression` | Flattened 76-D | Nested 3-fold CV L2 `C in {0.001..10.0}` | `LogisticRegression` |
| `Tuned_Ridge` | Flattened 76-D | Nested 3-fold CV `alpha in {0.01..100.0}` | `RidgeClassifier` |
| `Linear_SVM` / `RBF_SVM` | Flattened 76-D | Nested 3-fold CV `C`, `gamma`; `sigmoid(decision_function)` scoring | `SVC(probability=False)` |
| `RandomForest` | Flattened 76-D | Fixed hyperparameters: 100 trees, `max_depth=5` (no inner tuning) | `RandomForestClassifier` |
| `GBDT` | Flattened 76-D | Fixed hyperparameters: 100 iterations, `max_depth=4`, `min_samples_leaf=20` (no inner tuning; degenerate constant `0.475` split in Study 4 where `n_train ≈ 37 < 40`, `k = 7` excl. Study 4 mean `0.679`) | `HistGradientBoostingClassifier` |
| `Single_Theta` / `Single_Chi` | 1-D θ / χ | Default L2 (`C=1.0`) | `LogisticRegression` |

### Table S7c. Hyperparameter Sensitivity, Inner-Tuned `GCN-OMST-Tuned`, Compact `ShallowSpecCNN`, and Sample-Size Learning Curves
#### Panel A. Fixed-vs-Varied `NormativeGCN` Hyperparameter Sweep Across Five Cohorts (Split-0)
| Hyperparameter Configuration | Study 2 MDD | Study 3 Dep. | Study 4 UCSD | Study 6a UNM | Study 7 Iowa | 5-Cohort Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |""")
    hp_piv = hparam.pivot(index="config_label", columns="cohort", values="auc")
    hp_cols = list(hp_piv.columns)
    for cfg in hparam["config_label"].drop_duplicates():
        row_vals = [float(hp_piv.loc[cfg, c]) for c in hp_cols]
        parts.append(f"| {cfg} | " + " | ".join(f"{v:.3f}" for v in row_vals) + f" | {np.mean(row_vals):.3f} |")

    parts.append("")
    parts.append("#### Panel B. True 10×5 `k = 8` Extensions: Inner-Tuned `GCN-OMST-Tuned`, Compact `ShallowSpecCNN` (`1,770` Params), and Fold-Wise `AIRM` RF")
    parts.append("| Non-Nested Contrast | `GCN-OMST` | `GCN-OMST-Tuned` | `GCN-Rand*` | `ShallowSpecCNN` | `Linear SVM` | `RandomForest` | `Foldwise AIRM RF` |")
    parts.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    vdp = v7_deep.pivot(index="cohort", columns="model", values="mean_auc")
    vdp_mods = ["GCN_OMST", "GCN_OMST_Tuned", "GCN_Random_EdgeMatched", "ShallowSpecCNN", "Linear_SVM", "RandomForest", "Foldwise_AIRM_RF"]
    for cname in v7_deep["cohort"].drop_duplicates():
        vals = [float(vdp.loc[cname, m]) for m in vdp_mods]
        parts.append(f"| {cname} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    parts.append(f"| **Mean (`k = 8` Non-Nested)** | " + " | ".join(f"**{float(vdp[m].mean()):.3f}**" for m in vdp_mods) + " |")
    parts.append("")
    parts.append("*Note (Panel B):* `GCN-OMST` uses the fixed 3,362-parameter specification (`lr=0.005`, `hidden_dim=16`, `dropout=0.25`, 50 epochs); `GCN-OMST-Tuned` performs inner 3-fold CV over `lr in {0.002, 0.005, 0.01}`, `hidden_dim in {16, 32}`, and `dropout in {0.1, 0.25}` (`Section 2.4`); `ShallowSpecCNN` uses 1,770 trainable parameters (`lr=0.003`); `Foldwise AIRM RF` computes Riemannian Fréchet mean whitening strictly within training folds (`k=8` mean `0.718` vs. `Log-Euclidean RF` `0.724`).")

    parts.append("")
    parts.append("#### Panel C. Sample-Size Learning Curves (`5×5` Participant-Grouped CV Across `25%–100%` Training-Fold Fractions; ±SD Across 5 Repeats)")
    parts.append("| Cohort (Total N) | Train Fraction (Mean `n_tr`) | `GCN-OMST` (±SD) | `GCN-Rand*` (±SD) | `ShallowSpecCNN` (±SD) | `Linear SVM` (±SD) | `RandomForest` (±SD) |")
    parts.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    lcp = v7_lc.pivot(index=["cohort", "n_total_samples", "train_fraction", "mean_n_train"], columns="model", values="mean_auc")
    lcs = v7_lc.pivot(index=["cohort", "n_total_samples", "train_fraction", "mean_n_train"], columns="model", values="sd_auc")
    for (cname, n_tot, frac, n_tr), row in lcp.iterrows():
        srow = lcs.loc[(cname, n_tot, frac, n_tr)]
        cells = [f"{float(row[m]):.3f} (±{float(srow[m]):.3f})" for m in ["GCN_OMST", "GCN_Random_EdgeMatched", "ShallowSpecCNN", "Linear_SVM", "RandomForest"]]
        parts.append(f"| {cname} (`N={int(n_tot)}`) | {int(round(frac * 100))}% (`{n_tr:.0f}`) | " + " | ".join(cells) + " |")

    parts.append("""
### Table S8. Preprocessing Specifications and Thresholds Across All Seven Datasets
| Dataset | Condition | Analyzed Sessions | Threshold | Sampling / Filter | Mean Clean Epochs ± SD [Range] | Retained Duration (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |""")
    cond_map_s8 = {
        "Study 1: Sleep Deprivation (ds004902)": "Eyes-Open Rest",
        "Study 2a: Outpatient MDD EC (4244171)": "Eyes-Closed Rest",
        "Study 2b: Outpatient MDD EO (4244171)": "Eyes-Open Rest",
        "Study 3: Univ. Depression (ds003478)": "Eyes-Open Rest",
        "Study 4: UCSD PD ON/OFF (ds002778)": "Eyes-Open Fixation",
        "Study 5: AHEPA Dementia (ds004504)": "Eyes-Closed Rest",
        "Study 6: UNM PD Pure EO (ds003490)": "Pure Eyes-Open Rest",
        "Study 7: Iowa PD (ds004584)": "Eyes-Open Rest",
    }
    for _, r in ep_df.iterrows():
        thr = "200 μV" if "Iowa" in r["cohort"] else "150 μV"
        cond_lbl = cond_map_s8.get(r["cohort"], "EO/EC Rest")
        parts.append(f"| {r['cohort']} | {cond_lbl} | {int(r['n_sessions'])} | {thr} | 250 Hz, 1–40 Hz FIR | {r['all_mean']:.1f} ± {r['all_sd']:.1f} [{int(r['all_min'])}–{int(r['all_max'])}] | {4.0 * r['all_mean']:.1f} ± {4.0 * r['all_sd']:.1f} s |")

    parts.append(f"""
### Table S9. Verified Computational Environment, Versioning, and Layered Open Licensing (`v6.0.0`)
| Package / Artifact | Version / Path | License / Role |
| :--- | :---: | :--- |
| Python / PyTorch | 3.13.7 / 2.8.0 | Core execution, `NormativeGCN`, & `ShallowSpecCNN` (`MIT` scripts) |
| MNE-Python / `specparam` | 1.12.1 / 2.0.0rc7 | Preprocessing & spectral fits (`https://github.com/fooof-tools/fooof`, docs `https://fooof-tools.github.io/fooof/`; verified across all 13,927 spectra vs. `fooof 1.1.1`) |
| `scikit-learn` / `scipy` / `statsmodels` | 1.7.2 / 1.16.2 / 0.14.6 | Nested CV, Nadeau–Bengio variance, Wilcoxon, `TOST`, ANCOVA, Holm/BH corrections |
| Source Code (`src/`, `scripts/`) | GitHub `{GITHUB_URL}` (`{RELEASE_TAG}`, incl. `scripts/52_run_v7_reviewer_remediations.py`) | **MIT License** (`requirements_lock.txt` pinned) |
| Derived Benchmark Archive (`release_artifacts/`) | `derived_session_features_733.csv`, `cv_fold_indices_split0.csv`, `oof_predictions_split0.csv` | **CC BY 4.0** (unique `record_uid` + `session` keys; embedded `Online Resource 1` tables) |

### Table S10. Split-0 and 10×5 Within-Cohort Benchmark Across All 13 Models
| Cohort Contrast | Model | N | 10×5 Mean AUC (±SD) | Split-0 ROC-AUC [95% CI] | Balanced Acc | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |""")
    n_map_s10 = {**dict(zip(lofo["cohort"], lofo["n_samples"])), "Study 2b: Mumtaz MDD (Eyes Open)": 58}
    for _, r in cls0.iterrows():
        parts.append(f"| {r['cohort']} | `{r['model']}` | {int(n_map_s10[r['cohort']])} | {r['mean_auc_10x5']:.3f} (±{r['sd_auc_10x5']:.3f}) | {r['auc']:.3f} [{r['ci_lower']:.3f}, {r['ci_upper']:.3f}] | {100.0 * r['balanced_accuracy']:.1f}% | {100.0 * r['accuracy']:.1f}% |")

    parts.append("""
### Table S10b. Shared-Control Dependency, Per-Contrast `Nadeau & Bengio` + Random-Effects `TOST`, and Excl-Study-2 Macro-AUCs
#### Panel A. Uncorrected Across-Contrast Paired `TOST` Reference (v6 Benchmark Comparison)
| Evaluation Scope | Comparator Model | Diff [90% Equivalence CI] | TOST ±0.02 p | Holm p (GNN 4) | TOST ±0.03 p | Holm ±0.03 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in tost_v6[tost_v6["is_gnn_family"]].iterrows():
        parts.append(
            f"| {r['scope']} (k={int(r['k_benchmarks'])}) | `{r['comparator_model']}` | "
            f"{r['mean_diff_auc']:+.4f} [{r['ci90_diff_lo']:+.4f}, {r['ci90_diff_hi']:+.4f}] | "
            f"{r['tost_p_002']:.4f} | {r['tost02_holm_gnn4']:.4f} | {r['tost_p_003']:.4f} | {r['tost03_holm_gnn4']:.4f} |"
        )
    parts.append("")
    parts.append("#### Panel B. Cross-Benchmark Macro-AUC Sensitivity Across Benchmark Scopes (`k=8`, `Participant-Level`, `Excl. Study 2`, `Drop 5b/5a`)")
    parts.append("| Benchmark Scope | k | `GCN_OMST` | `GCN_WPLI` | `GCN_Rand` | `GCN_Full` | `Tuned_LR` | `Linear_SVM` | `RandomForest` | `SpatialCov_RF` |")
    parts.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in macro_v6.iterrows():
        parts.append(f"| {r['scope']} | {int(r['k_contrasts'])} | {r['GCN_OMST']:.3f} | {r['GCN_Weighted_PLI']:.3f} | {r['GCN_Random_EdgeMatched']:.3f} | {r['GCN_Full']:.3f} | {r['Tuned_LogisticRegression']:.3f} | {r['Linear_SVM']:.3f} | {r['RandomForest']:.3f} | {r['SpatialCov_RF']:.3f} |")

    parts.append("")
    parts.append("#### Panel C. Primary `Nadeau & Bengio (2003)` Variance + `DerSimonian & Laird (1986)` Random-Effects `TOST` Pooling (`GCN_OMST` vs. Topology Comparators)")
    parts.append("| Scope | Comparator Model | RE ΔAUC [90% CI] | SE_RE | I² | Holm ±0.02 p | Holm ±0.04 p | Abs(Δ) ≤ 0.02 (≤ 0.04) |")
    parts.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    vtp = v7_tost[(v7_tost["record_type"] == "Random_Effects_Pool") & (v7_tost["is_gnn_family"] == True)]
    for _, r in vtp.iterrows():
        parts.append(
            f"| {r['scope']} (k={int(r['k_contrasts'])}) | `{r['comparator_model']}` | "
            f"{r['mean_diff_auc']:+.4f} [{r['ci90_lo']:+.4f}, {r['ci90_hi']:+.4f}] | "
            f"{r['se_re_dl']:.4f} | {r['i2_percent']:.1f}% | "
            f"{r['tost02_holm_gnn4']:.4f} | {r['tost04_holm_gnn4']:.4f} | "
            f"{int(r['n_contrasts_abs_le_002'])}/{int(r['k_contrasts'])} ({int(r['n_contrasts_abs_le_004'])}/{int(r['k_contrasts'])}) |"
        )
    parts.append("")
    parts.append("#### Panel D. Per-Contrast `Nadeau & Bengio (2003)` Breakdown for `GCN_OMST` vs. Isolated-Node `GCN_Identity` (`I² = 79.6%`)")
    parts.append("| Contrast | Δ (`OMST − Identity`) | SE_NB | 90% CI | TOST ±0.02 p | TOST ±0.04 p |")
    parts.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    vtc_id = v7_tost[(v7_tost["record_type"] == "Per_Contrast") & (v7_tost["comparator_model"] == "GCN_Identity")]
    for _, r in vtc_id.iterrows():
        parts.append(
            f"| {r['cohort']} | {r['mean_diff_auc']:+.4f} | {r['se_nb']:.4f} | "
            f"[{r['ci90_lo']:+.4f}, {r['ci90_hi']:+.4f}] | {r['tost_p_002']:.4f} | {r['tost_p_004']:.4f} |"
        )

    parts.append("""
### Table S10c. True 10×5 Session-Level vs. Participant-Averaged ROC-AUC in Repeated-Session PD Cohorts (Studies 4 & 6c)
| Cohort | Model | Sess / Pts | Session AUC (±SD) | Participant AUC (±SD) | Δ (Part − Sess) | Split-0 Participant AUC [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in part_sess.iterrows():
        parts.append(f"| {r['cohort']} | `{r['model']}` | {int(r['n_sessions'])} / {int(r['n_participants'])} | {r['session_mean_auc_10x5']:.3f} (±{r['session_sd_auc_10x5']:.3f}) | {r['participant_mean_auc_10x5']:.3f} (±{r['participant_sd_auc_10x5']:.3f}) | {r['delta_part_minus_sess']:+.4f} | {r['participant_split0_auc']:.3f} [{r['participant_split0_ci_lo']:.3f}, {r['participant_split0_ci_hi']:.3f}] |")

    parts.append("""
### Table S11. Calibrated Monte Carlo Leakage Simulation (`n = 150 Trials`, `N = 29 vs. 27`) and Bootstrap Paired Δd Contrasts
#### Panel A. Known-Ground-Truth Monte Carlo Simulation Bias Across Spectral Estimators
| Scenario | Estimator | True θ d | Est θ d (±SD) | θ d Bias | Est χ d | χ d Bias | Raw χ Bias | Median R² |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in sim_mc.iterrows():
        r2s = f"{r['median_r2']:.3f}" if pd.notnull(r["median_r2"]) else "—"
        parts.append(f"| {r['scenario']} | `{r['estimator']}` | {r['true_theta_d']:+.3f} | {r['est_theta_d_mean']:+.3f} (±{r['est_theta_d_sd']:.2f}) | {r['theta_d_bias']:+.3f} | {r['est_chi_d_mean']:+.3f} | {r['chi_d_bias']:+.3f} | {r['chi_raw_bias']:+.3f} | {r2s} |")
    parts.append("")
    parts.append("#### Panel B. Empirical Stratified 1,000-Bootstrap Δd Contrasts (Frontal Periodic Theta)")
    parts.append("| Cohort Contrast | Comparison (Alt vs. SP 2–30) | Alt d | SP 2–30 d | Paired Δd [95% Boot CI] | Boot p |")
    parts.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for _, r in boot_d[boot_d["marker"] == "frontal_theta_5ch"].iterrows():
        parts.append(f"| {r['cohort']} | `{r['comparison']}` | {r['d_alt']:+.3f} | {r['d_sp_2_30']:+.3f} | {r['delta_d']:+.3f} [{r['ci_lower']:+.3f}, {r['ci_upper']:+.3f}] | {fmt_p(r['boot_p'])} |")

    parts.append("""
### Table S12. Study 2 Secondary Recording-State Sensitivity (Unique Eyes-Open `N = 58`) and State-Matched Transfer
#### Panel A. Eyes-Open Secondary Benchmark (Study 2b EO: 10×5 Means and Split-0 95% CIs)
| Model | 10×5 Mean AUC (±SD) | Split-0 ROC-AUC [95% CI] | Balanced Acc | Accuracy |
| :--- | :---: | :---: | :---: | :---: |""")
    for _, r in mum_eo.iterrows():
        parts.append(f"| `{r['model']}` | {r['mean_auc_10x5']:.3f} (±{r['sd_auc_10x5']:.3f}) | {r['auc']:.3f} [{r['ci_lower']:.3f}, {r['ci_upper']:.3f}] | {100.0 * r['balanced_accuracy']:.1f}% | {100.0 * r['accuracy']:.1f}% |")
    parts.append("")
    parts.append("#### Panel B. Intra-Individual EC–EO Concordance (`N = 53` Unique Shared Pairs; `55` Pre-Deduplication) & `Split-Target-HC` State Transfer (Mean ± SD)")
    parts.append("| Analysis / Pair | Metric | `GCN-OMST` (±SD) | `Tuned LR` (±SD) |")
    parts.append("| :--- | :---: | :---: | :---: |")
    for _, r in mum_conc.iterrows():
        parts.append(f"| Intra-Individual EC–EO (`N = {int(r['n_shared'])}`) | {r['marker']} | r = {r['pearson_r']:+.3f} (p={fmt_p(r['p_value'])}) | — |")
    for _, r in mum_tx.iterrows():
        parts.append(f"| {r['source_cohort']} → {r['target_cohort']} | `Split-Target-HC` Transfer | {r['gcn_auc']:.3f} (±{r['gcn_sd']:.3f}) | {r['lr_auc']:.3f} (±{r['lr_sd']:.3f}) |")

    parts.append("""
### Table S13. Within-Subject Paired Dopaminergic Medication Comparisons (UNM Pure EO `N = 25` & UCSD `N = 15`)
| Cohort & Protocol | Marker | Mean OFF | Mean ON | Diff (ON - OFF) | Paired dz [95% CI] | Paired p | Wilcoxon p |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in med.iterrows():
        parts.append(f"| {r['cohort']} | {r['marker']} | {r['mean_off']:+.4f} | {r['mean_on']:+.4f} | {r['mean_diff']:+.4f} | {r['paired_dz']:+.3f} [{r['ci_lower']:+.3f}, {r['ci_upper']:+.3f}] | {fmt_p(r['paired_p'])} | {fmt_p(r['wilcoxon_p'])} |")

    parts.append("""
### Table S14. Complete 20-Row Clinical Scale Regression Benchmark (Single-Model & Paired 4-Model / 12-Model Max-Stat Permutations)
| Cohort & Scope | Scale | N | Regressor | 10×5 r (±SD) | Mean R² | Split-0 r | Split-0 2-S Perm p | Max-Stat 4M p (1-S / 2-S) | Family 12M p (2-S) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in reg.iterrows():
        f12 = fmt_p(r["maxstat12_pt_perm_p_2s"]) if pd.notnull(r["maxstat12_pt_perm_p_2s"]) else "—"
        parts.append(
            f"| {r['cohort']} | {r['scale']} | {int(r['n_samples'])} | `{r['model']}` | {r['pearson_r_mean']:+.3f} (±{r['pearson_r_sd']:.3f}) | "
            f"{r['r2_mean']:+.3f} | {r['split0_r']:+.3f} | {fmt_p(r['perm_p_split0_2s'])} | "
            f"{fmt_p(r['maxstat4_perm_p_1s'])} / {fmt_p(r['maxstat4_perm_p_2s'])} | {f12} |"
        )

    parts.append("""
### Table S15. Tri-Center PD `Split-Target-HC` External Transfer Matrix (20 Splits, w/ Oracle Full-HC Comparison)
| Source | Target | Model | Split-HC Mean AUC (±SD) | [p05, p95] Range | Bal Acc | Oracle Full-HC AUC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |""")
    for _, r in pd_tx.iterrows():
        parts.append(f"| {r['source_cohort']} | {r['target_cohort']} | `{r['model']}` | {r['auc']:.3f} (±{r['split_hc_sd']:.3f}) | [{r['split_hc_p05']:.3f}, {r['split_hc_p95']:.3f}] | {100.0 * r['balanced_accuracy']:.1f}% | {r['oracle_full_hc_auc']:.3f} |")

    parts.append("""
### Table S16. Cross-Disorder and Affective `Split-Target-HC` Transfer Matrix
| Transfer Type | Source → Target | Model | Split-HC Mean AUC (±SD) | [p05, p95] Range | Bal Acc | Oracle Full-HC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |""")
    for _, r in td_tx[td_tx["transfer_type"] != "Within_Disorder_PD_Cross_Site"].iterrows():
        parts.append(f"| {r['transfer_type']} | {r['source_cohort']} → {r['target_cohort']} | `{r['model']}` | {r['auc']:.3f} (±{r['split_hc_sd']:.3f}) | [{r['split_hc_p05']:.3f}, {r['split_hc_p95']:.3f}] | {100.0 * r['balanced_accuracy']:.1f}% | {r['oracle_full_hc_auc']:.3f} |")

    parts.append("""
### Table S17. Age-Adjusted ANCOVA Across All Cohorts with Individual Age Metadata
| Cohort Contrast | Marker | Group Coef (SE) | Group t | Group p | Age Coef | Age p | Model R² |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in anc.iterrows():
        parts.append(f"| {r['cohort']} | {r['marker']} | {r['group_coef']:+.4f} ({r['group_se']:.4f}) | {r['group_t']:+.3f} | {fmt_p(r['group_p'])} | {r['age_coef']:+.4f} | {fmt_p(r['age_p'])} | {r['r2']:.3f} |")

    parts.append("""
### Table S18. 10×5 Repeated Validation Leakage Quantification Across Repeated-Session Cohorts
| Cohort (Design) | Evaluation Regime | Model | Fold Overlap | 10×5 AUC (±SD) | Mean ΔAUC [95% CI] |
| :--- | :--- | :--- | :---: | :---: | :---: |""")
    for _, r in leak.iterrows():
        parts.append(f"| {r['cohort']} ({r['design_type']}) | {r['regime']} | `{r['model']}` | {r['subject_overlap_pct']:.1f}% | {r['mean_auc']:.3f} (±{r['sd_auc']:.3f}) | {r['mean_delta_vs_strict']:+.3f} [{r['delta_ci_lo']:+.3f}, {r['delta_ci_hi']:+.3f}] |")

    parts.append("""
### Table S19. Six-Pair Cross-Site PD Calibration & Gain Stress-Test Summary
| Experiment | Calibration | Feature Type | Gain k | LR AUC (BalAcc / Brier) | RF AUC | Mean / Max Abs(ΔFeat) | Mean / Max Abs(Δp) (LR) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |""")
    gsum = gc.groupby(["experiment", "calibration", "feature_type", "gain_k"], as_index=False).agg(lr_auc=("lr_auc", "mean"), lr_bacc=("lr_bacc", "mean"), lr_brier=("lr_brier", "mean"), rf_auc=("rf_auc", "mean"), mean_feat=("mean_feat_drift", "mean"), max_feat=("max_feat_drift", "max"), mean_p=("lr_mean_prob_drift", "mean"), max_p=("lr_max_prob_drift", "max"))
    for _, r in gsum.iterrows():
        parts.append(f"| {r['experiment']} | {r['calibration']} | `{r['feature_type']}` | {r['gain_k']} | {r['lr_auc']:.3f} ({r['lr_bacc']:.3f} / {r['lr_brier']:.3f}) | {r['rf_auc']:.3f} | {r['mean_feat']:.3f} / {r['max_feat']:.3f} | {r['mean_p']:.3f} / {r['max_p']:.3f} |")

    parts.append("""
### Table S20. True 10×5 Repeated Participant-Grouped Cross-Validation Summary (All `12` Contrasts × `13` Models)
| Cohort Contrast | Model | Seed-42 AUC | 10×5 Mean AUC (±SD) | Min–Max Range | Mean Δ vs. GCN-OMST |
| :--- | :--- | :---: | :---: | :---: | :---: |""")
    for _, r in rep10.iterrows():
        parts.append(f"| {r['cohort']} | `{r['model']}` | {r['seed42_auc']:.3f} | {r['mean_auc']:.3f} (±{r['std_auc']:.3f}) | [{r['min_auc']:.3f}, {r['max_auc']:.3f}] | {r['mean_delta_vs_omst']:+.3f} |")

    parts.append("""
### Table S21. PLI Manifold Suitability Audit (`675` Sessions), Spatial Covariance Riemannian Baselines, and Fold-Wise AIRM Fréchet-Mean Congruence Whitening Check
#### Panel A. Eigenvalue Spectrum of 19 × 19 Symmetrized PLI Matrices ($I_{19} + \\mathrm{PLI}$)
| Cohort | Sessions (N) | Min λ_min | Median λ_min | Indefinite (λ_min ≤ 0) | % Indefinite | After +10^-4^ *I* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in pd.concat([pli_a, d["pli_sum"]], ignore_index=True).iterrows():
        parts.append(f"| {r['cohort']} | {int(r['n_sessions'])} | {r['min_eigenvalue']:+.4f} | {r['median_min_eigenvalue']:+.4f} | {int(r['n_indefinite_raw'])}/{int(r['n_sessions'])} | {r['pct_indefinite_raw']:.2f}% | {int(r['n_indefinite_after_1e4_shift'])} still ≤ 0 |")
    parts.append("")
    parts.append("#### Panel B. 10×5 Euclidean PLI (171-D), SPD-Conditioned PLI Tangent, and 19 × 19 Sample Spatial Covariance Tangent (`Riemannian_Spatial_Cov_190D`)")
    parts.append("| Cohort | Classifier | Euclidean PLI 171-D | Diag-Loaded PLI SPD | Eigen-Clipped PLI SPD | `Riemannian_Spatial_Cov_190D` (±SD) |")
    parts.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    rp_m = riem.pivot(index=["cohort", "classifier"], columns="representation", values="auc")
    rp_s = riem.pivot(index=["cohort", "classifier"], columns="representation", values="sd_auc")
    for (cname, clf), r in rp_m.iterrows():
        rs = rp_s.loc[(cname, clf)]
        parts.append(f"| {cname} | `{clf}` | {r['Euclidean_UpperTri_171D']:.3f} (±{rs['Euclidean_UpperTri_171D']:.3f}) | {r['Riemannian_Gershgorin_SPD_190D']:.3f} (±{rs['Riemannian_Gershgorin_SPD_190D']:.3f}) | {r['Riemannian_Higham_SPD_190D']:.3f} (±{rs['Riemannian_Higham_SPD_190D']:.3f}) | {r['Riemannian_Spatial_Cov_190D']:.3f} (±{rs['Riemannian_Spatial_Cov_190D']:.3f}) |")
    parts.append("")
    parts.append("#### Panel C. Fold-Wise AIRM Fréchet-Mean Congruence Whitening vs. Identity Log-Euclidean Mapping (k = 8 Non-Nested Mean AUC)")
    parts.append("| Covariance Representation | LR Mean (Δ vs Id_Z) | Ridge Mean (Δ vs Id_Z) | RF Mean (Δ vs Id_Z) | Methodological Note |")
    parts.append("| :--- | :---: | :---: | :---: | :--- |")
    ag = v7_airm.groupby(["representation", "classifier"])[["auc_mean", "delta_vs_id_z"]].mean()
    rep_meta = [
        ("Identity_LogEuclidean_Z", "Fixed $I_{19}$ tangent reference (Log-Euclidean, translation-invariant to linear centering)"),
        ("Foldwise_AIRM_Frechet_Z", "Strict fold-wise AIRM congruence whitening $P_{\\mathrm{tr}}^{-1/2} C P_{\\mathrm{tr}}^{-1/2}$ + z-score"),
        ("Foldwise_AIRM_Frechet_Raw", "Strict fold-wise AIRM congruence whitening without feature z-scoring"),
        ("Leaky_Global_AIRM_Raw", "Intentionally leaky global AIRM whitening (exposes +0.0043 RF optimism bias)"),
    ]
    for rkey, rnote in rep_meta:
        lr_m, lr_d = ag.loc[(rkey, "LR"), "auc_mean"], ag.loc[(rkey, "LR"), "delta_vs_id_z"]
        rd_m, rd_d = ag.loc[(rkey, "Ridge"), "auc_mean"], ag.loc[(rkey, "Ridge"), "delta_vs_id_z"]
        rf_m, rf_d = ag.loc[(rkey, "RF"), "auc_mean"], ag.loc[(rkey, "RF"), "delta_vs_id_z"]
        parts.append(f"| `{rkey}` | {lr_m:.4f} ({lr_d:+.4f}) | {rd_m:.4f} ({rd_d:+.4f}) | {rf_m:.4f} ({rf_d:+.4f}) | {rnote} |")

    parts.append("""
### Table S22. Random-Effects Meta-Analysis (`DL`, `HKSJ`, `K = 6` & `K = 5` Omitting Study 2) and Leave-One-Out Suite
| Method | Scope | Subgroup | k | Pooled d_RE | DL 95% CI | HKSJ 95% CI | DL p | HKSJ p | I² | Q_between (p) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in meta_df.iterrows():
        parts.append(f"| `{r['method']}` | {r['analysis_set']} | {r['subgroup']} | {int(r['k_studies'])} | {r['pooled_d']:+.3f} | [{r['ci_lower']:+.3f}, {r['ci_upper']:+.3f}] | [{r['hksj_ci_lower']:+.3f}, {r['hksj_ci_upper']:+.3f}] | {fmt_p(r['p_value'])} | {fmt_p(r['p_hksj'])} | {r['I2_percent']:.1f}% | {r['Q_between']:.2f} ({fmt_p(r['p_between'])}) |")

    parts.append("""
### Table S23. Per-Cohort `specparam v2.0.0rc7` Diagnostics Across Fit Windows (`[1.0, 40.0]` vs. `[2.0, 30.0] Hz`)
| Fit Window | Cohort Key | Sessions | Spectra | Failed | % R² < 0.80 | R² p05 / Median / Mean | MAE Med / Mean | Mean Peaks | Mean χ_OLS vs. χ_sp |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in fit_df.iterrows():
        parts.append(f"| {r['fit_window_hz']} Hz | `{r['cohort_key']}` | {int(r['n_sessions'])} | {int(r['n_spectra'])} | {int(r['n_failed'])} | {r['pct_r2_lt_080']:.2f}% | {r['r2_p05']:.3f} / {r['r2_median']:.3f} / {r['r2_mean']:.3f} | {r['mae_median']:.4f} / {r['mae_mean']:.4f} | {r['mean_n_peaks']:.2f} | {r['mean_chi_ols']:.3f} vs. {r['mean_chi_specparam']:.3f} |")

    parts.append("""
### Table S24. Posterior Individual Alpha Peak Frequency (`IAPF`) and 10×5 Heuristic Slowing Benchmarks
#### Panel A. Group Differences in Posterior `IAPF` (`7.0–13.5 Hz`)
| Cohort Contrast | Valid N (Case / Ref) | Mean IAPF Case (Hz) | Mean IAPF Ctrl (Hz) | Diff (Hz) | Cohen's d | p-Value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in iapf_df.iterrows():
        parts.append(f"| {r['cohort']} | {int(r['n_valid_case'])}/{int(r['n_valid_ctrl'])} | {r['mean_iapf_case_hz']:.3f} (±{r['sd_iapf_case_hz']:.2f}) | {r['mean_iapf_ctrl_hz']:.3f} (±{r['sd_iapf_ctrl_hz']:.2f}) | {r['diff_hz']:+.3f} | {r['cohens_d']:+.3f} | {fmt_p(r['p_value'])} |")
    parts.append("")
    parts.append("#### Panel B. 10×5 Heuristic Frontal (Theta − Alpha) Slowing vs. Canonical `Single_Theta`")
    parts.append("| Cohort Contrast | N | Heuristic Raw AUC | Oriented AUC | Balanced Acc | `Single_Theta` Oriented AUC |")
    parts.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for _, r in heur_df.iterrows():
        parts.append(f"| {r['cohort']} | {int(r['n_samples'])} | {r['auc_raw']:.3f} | {r['auc_oriented']:.3f} | {100.0 * r['balanced_accuracy']:.1f}% | {r['single_theta_auc_oriented']:.3f} |")

    parts.append("""
### Table S25. Epoch-Duration Balance, Joint Age + Duration ANCOVA, and UNM Pure Rest Sensitivity
#### Panel A. Clean 4 s Epoch Balance and Combined Chronological Age + Clean-Epoch ANCOVA (Frontal Periodic Theta)
| Cohort | Valid N | Age-Only t (p) | Age Coef p | Age + Epoch Group t (p) | Epoch Duration p | Case vs. Ctrl Epoch p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |""")
    ep_map = {
        "Study 3: Univ. Depression (N=118)": "Study 3: Univ. Depression (ds003478)",
        "Study 4a: UCSD PD-OFF (N=31)": "Study 4: UCSD PD ON/OFF (ds002778)",
        "Study 4b: UCSD PD-ON (N=31)": "Study 4: UCSD PD ON/OFF (ds002778)",
        "Study 5c: Dementia All (N=88)": "Study 5: AHEPA Dementia (ds004504)",
        "Study 6a: UNM PD-OFF (N=50)": "Study 6: UNM PD Pure EO (ds003490)",
        "Study 6b: UNM PD-ON (N=50)": "Study 6: UNM PD Pure EO (ds003490)",
        "Study 7: Iowa PD (N=149)": "Study 7: Iowa PD (ds004584)",
        "Study 2a: Outpatient MDD EC (N=56)": "Study 2a: Outpatient MDD EC (4244171)",
    }
    ep_idx = ep_df.set_index("cohort")
    s1_ep_p = float(ep_idx.loc["Study 1: Sleep Deprivation (ds004902)", "case_vs_ctrl_p"])
    parts.append(f"| Study 1: Sleep Deprivation (N=71 pairs / 142 sess; EO paired) | 142 | — (Within-subject crossover) | — | — | — | {fmt_p(s1_ep_p)} |")
    for _, r in anc_dur.iterrows():
        ep_p = ep_idx.loc[ep_map[r["cohort"]], "case_vs_ctrl_p"]
        a_t = f"{r['age_only_grp_t']:+.3f} ({fmt_p(r['age_only_grp_p'])})" if pd.notnull(r["age_only_grp_t"]) else "— (No indiv. age)"
        a_p = fmt_p(r["age_p"]) if pd.notnull(r["age_p"]) else "—"
        parts.append(f"| {r['cohort']} | {int(r['n'])} | {a_t} | {a_p} | {r['age_plus_epoch_grp_t']:+.3f} ({fmt_p(r['age_plus_epoch_grp_p'])}) | {fmt_p(r['epoch_p'])} | {fmt_p(ep_p)} |")
    parts.append("")
    parts.append("#### Panel B. Study 6 (UNM `ds003490`) Contiguous Pure Eyes-Open (`N = 75`) vs. Pure Eyes-Closed (`N = 74`) Rest")
    parts.append("| Recording Block | Frontal θ d (p) | Posterior α d (p) | Global χ d (p) |")
    parts.append("| :--- | :---: | :---: | :---: |")
    for _, r in unm_sens.iterrows():
        parts.append(f"| {r['condition']} | {r['theta_d']:+.3f} ({fmt_p(r['theta_p'])}) | {r['alpha_d']:+.3f} ({fmt_p(r['alpha_p'])}) | {r['chi_d']:+.3f} ({fmt_p(r['chi_p'])}) |")

    parts.append("""
### Table S26. Figshare `4244171` (Study 2) Duplicate Hashing, Batch Sensitivity, Unfiltered EDF Profiles, and Full `181`-File Accounting
#### Panel A. Exact Byte-Identical SHA-256 Duplicate File Groups Detected in Public Release
| SHA-256 Prefix | Identical Files (n) | Filenames in Figshare Release |
| :---: | :---: | :--- |""")
    for _, r in mum_dups.iterrows():
        parts.append(f"| `{r['sha256_prefix']}` | {int(r['n_files'])} | `{r['filenames']}` |")
    parts.append("")
    parts.append("#### Panel B. Deduplicated and Batch-Stratified Biophysics (w/ 95% CIs) & 10×5 Classification Sensitivity (`N = 29 Unique MDD, 27 Unique HC EC`)")
    parts.append("| Subset / Batch Sensitivity | Total N (Case/Ctrl) | Frontal θ d [95% CI] (p) | Global χ d [95% CI] (p) | 10×5 Tuned LR (±SD) | 10×5 RF (±SD) |")
    parts.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for _, r in mum_for.iterrows():
        lrs = f"{r['lr_10x5_mean']:.3f} (±{r['lr_10x5_sd']:.3f})" if pd.notnull(r["lr_10x5_mean"]) else "—"
        rfs = f"{r['rf_10x5_mean']:.3f} (±{r['rf_10x5_sd']:.3f})" if pd.notnull(r["rf_10x5_mean"]) else "—"
        parts.append(f"| {r['subset']} | {int(r['n_total'])} ({int(r['n_case'])}/{int(r['n_ctrl'])}) | {r['theta_d']:+.3f} [{r['theta_ci_lo']:+.3f}, {r['theta_ci_hi']:+.3f}] ({fmt_p(r['theta_p'])}) | {r['chi_d']:+.3f} [{r['chi_ci_lo']:+.3f}, {r['chi_ci_hi']:+.3f}] ({fmt_p(r['chi_p'])}) | {lrs} | {rfs} |")
    parts.append("")
    parts.append("#### Panel C. Raw Unfiltered EDF 0.5–80 Hz Welch log10 PSD Profiles by Acquisition Batch (Identical Nominal `HP:0.5 Hz LP:80 Hz` Headers)")
    parts.append("| Acquisition Batch (Unique EC) | n | log10(1 Hz) | log10(2 Hz) | log10(6 Hz) | log10(30 Hz) | log10(40 Hz) | log10(50 Hz) | 1−2 Hz Drop | 40−30 Hz Roll-Off | 50 Hz Spike |")
    parts.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    s2u_g = s2_unf[~s2_unf["is_duplicate_sha256"]].groupby("batch", sort=False).agg(n=("subject_id", "count"), logp_1hz=("logp_1hz", "mean"), logp_2hz=("logp_2hz", "mean"), logp_6hz=("logp_6hz", "mean"), logp_30hz=("logp_30hz", "mean"), logp_40hz=("logp_40hz", "mean"), logp_50hz=("logp_50hz", "mean"), d21=("drop_2_to_1hz", "mean"), d34=("drop_30_to_40hz", "mean"), l50=("line_50hz_excess", "mean"))
    for bname, r in s2u_g.iterrows():
        parts.append(f"| `{bname}` | {int(r['n'])} | {r['logp_1hz']:.3f} | {r['logp_2hz']:.3f} | {r['logp_6hz']:.3f} | {r['logp_30hz']:.3f} | {r['logp_40hz']:.3f} | {r['logp_50hz']:.3f} | {r['d21']:+.3f} | {r['d34']:+.3f} | {r['l50']:+.3f} |")
    parts.append("")
    parts.append("#### Panel D. Complete `181`-File Figshare `4244171` Accounting (`EC`, `EO`, `TASK`)")
    parts.append("| Recording Block | Disposition Across On-Disk EDF Archive | File Count (n) |")
    parts.append("| :---: | :--- | :---: |")
    for (st_blk, disp), cnt in s2_181.groupby(["state_block", "disposition"]).size().items():
        parts.append(f"| `{st_blk}` | {disp} | {int(cnt)} |")
    parts.append(f"| **Total** | **All public EDF files in Figshare `4244171` release** | **{len(s2_181)}** |")

    parts.append("""
### Table S27. Complete 25-Configuration 2D Grid (105 Cohort Evaluations) and Full-Archive `13,927`-Spectrum Stable `fooof v1.1.1` Verification
#### Panel A. Representative 2D Fit-Window Grid Across Cohorts and Unfiltered Study 2 EDFs (`0/105` Failed Sets)
| Cohort & PSD Source | f_min (Hz) | f_max (Hz) | Spectra | Failed | Median R² | Median MAE | Frontal θ d (p) | Global χ d (p) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |""")
    sub_g = grid2d[grid2d["f_min_hz"].isin([1.0, 2.0, 3.0]) & grid2d["f_max_hz"].isin([25.0, 30.0, 35.0, 40.0, 45.0])]
    for _, r in sub_g.iterrows():
        parts.append(f"| {r['cohort']} | {r['f_min_hz']:.1f} | {r['f_max_hz']:.1f} | {int(r['n_spectra'])} | {int(r['n_failed'])} | {r['r2_median']:.3f} | {r['mae_median']:.4f} | {r['theta_d']:+.3f} ({fmt_p(r['theta_p'])}) | {r['chi_d']:+.3f} ({fmt_p(r['chi_p'])}) |")
    parts.append("")
    parts.append("#### Panel B. Exhaustive Full-Archive Equivalence Between Stable `fooof v1.1.1` and `specparam v2.0.0rc7` (`13,927` Unique Spectra; `[2.0, 30.0] Hz`)")
    parts.append("| Scope | Sessions | Spectra | `fooof` Null Fits | Pearson r (χ) | Mean Abs(Δχ) | Pearson r (θ Resid) | Mean Abs(Δθ) (B) |")
    parts.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in fooof_full.iterrows():
        parts.append(f"| `{r['scope']}` | {int(r['n_sessions'])} | {int(r['n_spectra'])} | {int(r['fooof_n_null_total'])} | {r['pearson_r_chi']:.4f} | {r['mean_abs_diff_chi']:.4f} | {r['pearson_r_theta']:.4f} | {r['mean_abs_diff_theta']:.5f} |")

    parts.append("""
### Table S28. Study 7 (`Iowa PD ds004584`, `N = 149`) Online-Reference `Pz` CAR vs. `18`-Channel Physical CAR vs. Spherical-Spline `Pz` Sensitivity
| Reference / CAR Regime | Channels | Frontal θ d (p) | Posterior IAPF d (p) | `GCN-OMST` 10×5 AUC | `Tuned LR` AUC | `Linear SVM` AUC | `Random Forest` AUC | Patient MoCA SVR r | Patient UPDRS GBDT r |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in s7_pz.iterrows():
        parts.append(
            f"| `{r['regime']}` | {int(r['n_channels'])} | {r['frontal_theta_d']:+.3f} ({fmt_p(r['frontal_theta_p'])}) | "
            f"{r['iapf_d']:+.3f} ({fmt_p(r['iapf_p'])}) | {r['gcn_omst_auc']:.3f} (±{r['gcn_omst_sd']:.3f}) | "
            f"{r['tuned_lr_auc']:.3f} | {r['linear_svm_auc']:.3f} | {r['rf_auc']:.3f} | "
            f"{r['moca_svr_r']:+.3f} (R²={r['moca_svr_r2']:+.3f}) | {r['updrs_gbdt_r']:+.3f} (R²={r['updrs_gbdt_r2']:+.3f}) |"
        )
    parts.append(
        "*Note.* Study 7 ships BIDS sidecar metadata (`sub-001_task-Rest_eeg.json`) declaring 63 channels with an online `Pz` reference; the 72-D `CAR18_NoPz` features and 18 × 18 OMST graphs were rebuilt from raw files to test whether the three architectures depend on the reconstruction convention rather than on a physically recorded `Pz` electrode."
    )
    return "\n".join(parts)


# ==============================================================================
# Supporting Documents & Machine-Readable Workbook
# ==============================================================================
def build_title_page() -> str:
    """Strict Springer Title Page without duplicated Abstract, Keywords, or Declarations."""
    return f"""# Title Page

**Full Title:** {EXACT_TITLE}

**Short Running Title:** {SHORT_TITLE}

**Article Type:** {ARTICLE_TYPE}

**Target Journal:** *{JOURNAL_NAME}* ({PUBLISHER_NAME})

**Author:** {AUTHOR_NAME}^1,2†^

**Affiliations:**  
^1^ {AFFIL_1}  
^2^ {AFFIL_2}

**Corresponding Author (†):**  
{AUTHOR_NAME}  
{CORRESPONDENCE}

---

*Note for Editorial Office:* Abstract, Keywords, Information Sharing Statement, and Statements and Declarations appear in the Main Manuscript (`04_Main_Manuscript_Neuroinformatics.docx`) without duplication.
"""


def build_cover_letter(d: dict) -> str:
    acc = d["master"]["accounting"]
    rep = d["rep10"]
    nn8 = [c for c in rep["cohort"].unique() if not any(k in c for k in ("2b", "5c", "6b", "6c"))]
    piv8 = rep[rep["cohort"].isin(nn8)].pivot(index="cohort", columns="model", values="mean_auc")
    vt8 = d["v7_tost"][(d["v7_tost"]["record_type"] == "Random_Effects_Pool") & (d["v7_tost"]["scope"] == "k=8 Non-Nested")].set_index("comparator_model")
    vt7b = d["v7_tost"][(d["v7_tost"]["record_type"] == "Random_Effects_Pool") & (d["v7_tost"]["scope"] == "k=7 Drop 5b (AD Only)")].set_index("comparator_model")
    vdeep = d["v7_deep"].groupby("model")["mean_auc"].mean()
    vairm = d["v7_airm"][(d["v7_airm"]["representation"] == "Foldwise_AIRM_Frechet_Z") & (d["v7_airm"]["classifier"] == "RF")]["auc_mean"].mean()
    pli_s = d["pli_sum"].iloc[0]
    ndg = d["meta"][(d["meta"]["method"] == "specparam_2to30_resid") & (d["meta"]["analysis_set"] == "Primary_K6_SubjMean_PD_OFF") & (d["meta"]["subgroup"] == "PD_Dementia_Cohorts")].iloc[0]
    loo_dem = d["meta"][(d["meta"]["method"] == "specparam_2to30_resid") & (d["meta"]["analysis_set"] == "LOO_Omit_Dementia") & (d["meta"]["subgroup"] == "PD_Dementia_Cohorts")].iloc[0]
    dem_pt = d["reg"][(d["reg"]["cohort_key"] == "Dementia_MMSE_Patients_Only_N59") & (d["reg"]["model"] == "Ridge_Regression")].iloc[0]
    iowa_pt = d["reg"][(d["reg"]["cohort_key"] == "Iowa_PD_MoCA_Patients_Only_N100") & (d["reg"]["model"] == "SVR_RBF")].iloc[0]
    fit2 = d["fit"][d["fit"]["fit_window_hz"] == "2.0-30.0"].set_index("cohort_key")
    fit1 = d["fit"][d["fit"]["fit_window_hz"] == "1.0-40.0"].set_index("cohort_key")
    ff = d["fooof_full"][d["fooof_full"]["scope"] == "All_733Sessions_13927Spectra"].iloc[0]

    return f"""# Cover Letter

**Date:** {SUBMISSION_DATE}

**To:**  
{EDITOR_NAME}  
{EDITOR_TITLE}  
{EDITOR_AFFIL}

**Subject:** {ARTICLE_TYPE} Submission to *{JOURNAL_NAME}*

Dear Prof. Van Horn,

Please consider the {ARTICLE_TYPE} entitled **"{EXACT_TITLE}"** for publication in *{JOURNAL_NAME}*.

This manuscript introduces an open Python benchmarking and dataset-auditing suite spanning seven public resting-state EEG archives harmonized to a 19-channel 10–20 subset ({acc['total_unique_participants']} unique primary participants, {acc['total_analyzed_sessions']} primary sessions, {acc['total_with_mumtaz_eo']} total recordings, 569 total unique individuals, {acc['total_spectra']:,} channel spectra) organized as a unified three-stage verification workflow:

1. **Stage 1 — Spectral Fit-Window Stability (25 Grid Configurations), Reference Sensitivity, and EDF Batch Forensics:** Interior [2.0, 30.0] Hz `specparam` (cross-checked against `fooof v1.1.1`, r = {ff['pearson_r_chi']:.4f}) prevented upstream roll-off collapse in Study 2 (R² {fit1.loc['mumtaz_ec', 'r2_median']:.3f} → {fit2.loc['mumtaz_ec', 'r2_median']:.3f}) and stabilized Study 3 OLS theta differences relative to [2, 30] Hz `specparam` (Δd = −0.204, p = 0.002). Raw 181-EDF hashing and unfiltered 0.5–80 Hz spectra revealed byte-identical duplicates (`737 → 733`), Jan-2013 6 Hz and 50 Hz control noise (d_theta = +3.347 vs. 2011 HC), and header-invisible Apr–Jul 2013 attenuation leaving diagnosis confounded with acquisition date (d = −1.188 vs. −0.082, p = 0.752 excluding Jan-2013 HCs), whereas neurodegenerative PD and dementia frontal periodic theta elevation replicated (k = 4, d_RE = {ndg['pooled_d']:+.3f}, p_HKSJ = {ndg['p_hksj']:.4f}; state-homogeneous eyes-open PD k = 3, d_RE = {loo_dem['pooled_d']:+.3f}), invariant under 18- vs. 19-channel `Pz`-referenced CAR in Study 7.
2. **Stage 2 — Nadeau & Bengio Random-Effects TOST, `ShallowSpecCNN`, Tuned `GCN-OMST`, and Fold-Wise AIRM Audits:** Because Studies 5a and 5b share one control set, the shared-control-free k = 7 family carries the primary equivalence claim: there fixed `GCN-OMST` (k = 7 mean 0.692; k = 8 mean {piv8['GCN_OMST'].mean():.3f}) matched session edge-count-matched Erdős–Rényi `GCN-Random`\\* (0.694; Holm p = {vt7b.loc['GCN_Random_EdgeMatched', 'tost02_holm_gnn4']:.4f}) and dense `GCN-Full` (0.695; Holm p = {vt7b.loc['GCN_Full', 'tost02_holm_gnn4']:.4f}) within ±0.02 AUC, whereas `GCN-Weighted-PLI` (0.685) was inconclusive in k = 7 (Holm p = {vt7b.loc['GCN_Weighted_PLI', 'tost02_holm_gnn4']:.4f}) and reached ±0.02 equivalence only in the inclusive eight-contrast sensitivity (k = 8 mean {piv8['GCN_Weighted_PLI'].mean():.3f}, Holm p = {vt8.loc['GCN_Weighted_PLI', 'tost02_holm_gnn4']:.4f}), and isolated-node `GCN-Identity` (0.672 / {piv8['GCN_Identity'].mean():.3f}) remained inconclusive at ±0.02 (k = 7 Holm p = {vt7b.loc['GCN_Identity', 'tost02_holm_gnn4']:.4f}; k = 8 ±0.04 Holm p = {vt8.loc['GCN_Identity', 'tost04_holm_gnn4']:.4f}). Inner-tuned `GCN-OMST-Tuned` ({vdeep['GCN_OMST_Tuned']:.3f}) and compact `ShallowSpecCNN` ({vdeep['ShallowSpecCNN']:.3f}) never outperformed `Linear SVM` ({piv8['Linear_SVM'].mean():.3f}) or Log-Euclidean (`0.724`) and fold-wise AIRM Fréchet-whitened `Spatial Cov RF` ({vairm:.3f}), while {int(pli_s['n_indefinite_raw'])}/{int(pli_s['n_sessions'])} ({pli_s['pct_indefinite_raw']:.2f}%) symmetrized $I_{{19}} + \\mathrm{{PLI}}$ matrices were indefinite for direct manifold embedding.
3. **Stage 3 — External Transfer Boundaries and Max-Stat Clinical Permutations:** Under disjoint `Split-Target-HC` transfer and 4-model max-statistic 1,000-permutation tests, removing ceiling controls left dementia MMSE prediction no longer detectable (N = 59: Ridge r = {dem_pt['pearson_r_mean']:+.3f}, max-stat 2-S perm p = {dem_pt['maxstat4_perm_p_2s']:.4f}, OOF R² = −0.110 to −0.047), and all 12 patient-only severity models stayed ≤ 3.5% OOF R² (10/12 negative; Iowa PD MoCA SVR r = {iowa_pt['pearson_r_mean']:+.3f}).

All figures (Fig. 1–4 in the Main Manuscript and Fig. S1–S6 in `Online Resource 1`) are embedded directly within their respective `.docx` and `.pdf` submission files alongside self-contained Table S1–S28 results.

**Dataset Overlap Disclosure:** For full transparency, subsets of two of the seven public archives examined here are analyzed in distinct single-domain companion manuscripts by the author (one submitted to *Journal of Alzheimer's Disease* examining clinical decision-curve utility and electrode-reference sensitivity on Figshare `4244171` vs. Alzheimer's/depression baselines, and one studying acute sleep-deprivation neurophysiology on OpenNeuro `ds004902`). The present submission is wholly distinct in scope, methodology, and open benchmark contribution and neither overlaps verbatim nor duplicates any figures, tables, or central claims elsewhere.

All code (MIT license) and derived CC BY 4.0 artifacts are released publicly at `{GITHUB_URL}` (`{RELEASE_TAG}`), alongside permanent OpenNeuro and Figshare DOIs cited in the Information Sharing Statement.

Sincerely yours,

**{AUTHOR_NAME}**  
{AFFIL_1}  
{AFFIL_2}  
{CORRESPONDENCE}
"""


def build_highlights(d: dict) -> str:
    rep = d["rep10"]
    nn8 = [c for c in rep["cohort"].unique() if not any(k in c for k in ("2b", "5c", "6b", "6c"))]
    piv = rep[rep["cohort"].isin(nn8)].pivot(index="cohort", columns="model", values="mean_auc")
    vt8 = d["v7_tost"][(d["v7_tost"]["record_type"] == "Random_Effects_Pool") & (d["v7_tost"]["scope"] == "k=8 Non-Nested")].set_index("comparator_model")
    vt7b = d["v7_tost"][(d["v7_tost"]["record_type"] == "Random_Effects_Pool") & (d["v7_tost"]["scope"] == "k=7 Drop 5b (AD Only)")].set_index("comparator_model")
    vdeep = d["v7_deep"].groupby("model")["mean_auc"].mean()
    vairm = d["v7_airm"][(d["v7_airm"]["representation"] == "Foldwise_AIRM_Frechet_Z") & (d["v7_airm"]["classifier"] == "RF")]["auc_mean"].mean()
    pli_s = d["pli_sum"].iloc[0]
    ff = d["fooof_full"][d["fooof_full"]["scope"] == "All_733Sessions_13927Spectra"].iloc[0]
    return f"""# Research Highlights

*Journal Target:* *{JOURNAL_NAME}* ({PUBLISHER_NAME})  
*Article Type:* {ARTICLE_TYPE}  
*Manuscript Title:* {EXACT_TITLE}

1. Open 7-cohort three-stage Python EEG benchmark (564 unique participants; 13,927 spectra verified vs. `fooof v1.1.1`, r = {ff['pearson_r_chi']:.4f}).
2. Unfiltered 181-EDF forensics show Jan-2013 6 Hz / 50 Hz artifacts and Apr–Jul 2013 roll-off confound Study 2 diagnosis (d = −0.082 excluding Jan-2013 HCs).
3. Under Nadeau–Bengio random-effects TOST, `GCN-OMST` ({piv['GCN_OMST'].mean():.3f}) matches random ({piv['GCN_Random_EdgeMatched'].mean():.3f}) and dense graphs within ±0.02 AUC even without the shared-control contrast (k = 7, Holm p ≤ {vt7b.loc['GCN_Random_EdgeMatched', 'tost02_holm_gnn4']:.4f}), and PLI graphs only in the inclusive eight-contrast set (k = 8, p = {vt8.loc['GCN_Weighted_PLI', 'tost02_holm_gnn4']:.4f}).
4. Tuned `GCN-OMST` ({vdeep['GCN_OMST_Tuned']:.3f}) and `ShallowSpecCNN` ({vdeep['ShallowSpecCNN']:.3f}) do not surpass `Linear SVM` ({piv['Linear_SVM'].mean():.3f}), Log-Euclidean RF (0.724), or fold-wise AIRM RF ({vairm:.3f}).
5. {pli_s['pct_indefinite_raw']:.2f}% of $I_{{19}} + \\mathrm{{PLI}}$ matrices are indefinite; patient-only clinical regressions hit ≤ 3.5% OOF R² (MMSE −0.110 to −0.047).
"""


def build_declarations() -> str:
    return f"""# Statements, Ethical Approval, Data/Code Availability, and CRediT Declarations

**Manuscript Title:** *{EXACT_TITLE}*  
**Article Type:** {ARTICLE_TYPE} | **Target Journal:** *{JOURNAL_NAME}* ({PUBLISHER_NAME})  
**Author:** {AUTHOR_NAME}^1,2†^ (`{CORRESPONDENCE}`)

1. **Ethics Approval & Consent:** Secondary analysis exclusively on de-identified public archives (Southwest Univ. `H20039`, `USM/JEPeM/1401015`, UNM IRB `ds003478`/`ds003490`, UCSD HRPP `ds002778`, AHEPA `142/12-04-2023`, Univ. Iowa IRB `201707828`). Consent for publication: Not applicable.
2. **Competing Interests & Funding:** The author declares no competing interests and received no specific grant funding.
3. **Data & Code Licensing Separation:** Executable Python source code (`{GITHUB_URL}`, release tag `{RELEASE_TAG}`) is licensed under **MIT**; derived tabular benchmark CSVs (`release_artifacts/`) are licensed under **CC BY 4.0** (`release_artifacts/DATA_LICENSES.md`) with full tables/figures embedded directly in `Online Resource 1`; upstream EEG archives remain permanently cited under their repository DOIs (`ds004902.v1.1.0`, `figshare.4244171.v5`, `ds003478.v1.1.0`, `ds002778.v1.0.5`, `ds004504.v1.0.6`, `ds003490.v1.1.0`, `ds004584.v1.0.0`).
4. **CRediT:** **Chushu Tan:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data Curation, Writing – Original Draft, Writing – Review & Editing, Visualization, Project administration.
5. **AI-Assisted Workflow Disclosure (Full details also documented in Methods Section 2.7):** AI-assisted coding and editorial language tools (Antigravity / Gemini LLM assistants) were used to draft pipeline scripts, structure summary tables, and refine English phrasing. The author manually verified all code, preprocessing assumptions, and numerical outputs directly against raw files and pipeline CSVs.
"""


def build_suggested_reviewers() -> str:
    return f"""# Suggested Reviewers

**Manuscript Title:** *{EXACT_TITLE}*  
**Target Journal:** *{JOURNAL_NAME}*

| Reviewer | Affiliation | Expertise Relevant to Manuscript | Email |
| :--- | :--- | :--- | :--- |
| Prof. Bradley Voytek, Ph.D. | Department of Cognitive Science, University of California San Diego, USA | Creator of `specparam`/FOOOF periodic–aperiodic parameterization | `bvoytek@ucsd.edu` |
| Prof. Stavros I. Dimitriadis, Ph.D. | School of Psychology / Neuroinformatics, Cardiff University, UK | Developer of OMST topological graph filtering in connectomics | `DimitriadisS@cardiff.ac.uk` |
| Prof. Alexandre Gramfort, Ph.D. | Meta AI / Inria Saclay, France | Riemannian tangent-space EEG decoding and MNE-Python tooling | `alexandre.gramfort@inria.fr` |
| Prof. Arnaud Delorme, Ph.D. | Swartz Center for Computational Neuroscience, UC San Diego / CNRS | Large-scale multi-cohort EEG BIDS preprocessing and benchmarking | `adelorme@ucsd.edu` |

*Conflict Check:* The author has no past or present collaborations, co-authorships, funding ties, or institutional conflicts with any suggested reviewer.
"""


def build_submission_checklist(main_md: str) -> str:
    abs_wc = len(main_md.split("## Abstract\n\n")[1].split("\n\n**Keywords:**")[0].split())
    return f"""# Springer *Neuroinformatics* Submission Checklist & Guide (v7 Reviewer-Ready)

**Journal:** *{JOURNAL_NAME}* (Springer Nature, Editorial Manager)  
**Target Editor:** {EDITOR_NAME} | **Article Type:** {ARTICLE_TYPE} | **Date:** {SUBMISSION_DATE}

| File in `submission_Neuroinformatics/` | Editorial Manager Slot | Notes |
| :--- | :--- | :--- |
| `01_Cover_Letter_Neuroinformatics.docx` | Cover Letter | Three-stage Original Article summary & dataset overlap disclosure |
| `02_Research_Highlights_Neuroinformatics.docx` | Author Highlights | 5 concise verified takeaways |
| `03_Title_Page_Neuroinformatics.docx` | Title Page | Title, Running Title, `Original Article`, Author, Affiliations, ORCID/Email only |
| `04_Main_Manuscript_Neuroinformatics.docx` (+ `.pdf`) | Manuscript | `Abstract` ({abs_wc} words, zero undefined abbreviations), **4 embedded main figures (`Fig. 1–4`)**, Tables 1–5, AI in Methods Sec 2.7, 65 APA refs |
| `05_Online_Resource_1_Neuroinformatics.pdf` (+ `.docx`) | Online Resource 1 (ESM) | Supplementary Methods S1.1–S1.4, **6 embedded figures (`Fig. S1–S6`)**, `Table S1–S28` (self-contained) |
| `06_Declarations_CRediT_COI_Ethics.docx` | Declarations Attachment | Ethics, COI, Licensing (`MIT` Code / `CC BY 4.0` Derivatives), permanent 7 DOIs + GitHub `{RELEASE_TAG}`, AI disclosure |
| `07_Suggested_Reviewers.docx` | Suggested Reviewers | Voytek, Dimitriadis, Gramfort, Delorme |

*Note:* All figures are embedded directly inside `04_Main_Manuscript_Neuroinformatics.(docx/pdf)` and `05_Online_Resource_1_Neuroinformatics.(docx/pdf)`, with separate figure directories and auxiliary spreadsheet attachments consolidated prior to submission.
"""


def run_strict_audits(main_md: str, supp_md: str, extra_texts: list[str], doc_paths: list[Path]):
    print("\n🔍 Running strict Neuroinformatics v7 verification audits...")
    for p in doc_paths:
        with zipfile.ZipFile(p, "r") as z:
            xc = 0
            for name in z.namelist():
                if name.endswith((".xml", ".rels")):
                    ET.fromstring(z.read(name))
                    xc += 1
        d_obj = docx.Document(p)
        assert d_obj.core_properties.author == "" and d_obj.core_properties.last_modified_by == ""
        print(f"   ✓ {p.name}: {xc} XML parts valid, blank metadata ({len(d_obj.paragraphs)} paras, {len(d_obj.tables)} tables)")

    for docx_target, expected_imgs in [
        (MAIN_DOCX, 4),
        (SUBMISSION_DIR / "04_Main_Manuscript_Neuroinformatics.docx", 4),
        (SUPP_DOCX, 6),
        (SUBMISSION_DIR / "05_Online_Resource_1_Neuroinformatics.docx", 6),
    ]:
        with zipfile.ZipFile(docx_target, "r") as z:
            media_files = [n for n in z.namelist() if n.startswith("word/media/")]
            assert len(media_files) == expected_imgs, f"{docx_target.name} has {len(media_files)} embedded images != {expected_imgs}!"
    print("   ✓ Embedded figures verified: 4 in Main Manuscript DOCX and 6 in Online Resource 1 DOCX!")
    assert not (SUBMISSION_DIR / "Figures").exists(), "Separate submission_Neuroinformatics/Figures directory must not exist!"
    assert not (SUBMISSION_DIR / "05b_Online_Resource_2_Benchmark_Tables.xlsx").exists(), "Stale Online Resource 2 .xlsx still present!"

    with zipfile.ZipFile(MAIN_DOCX, "r") as z:
        assert "lnNumType" in z.read("word/document.xml").decode("utf-8")
        doc_xml = z.read("word/document.xml").decode("utf-8")
        assert 'w:val="subscript"' in doc_xml, "No real subscripts found in document.xml!"
        assert 'w:val="superscript"' in doc_xml, "No real superscripts found in document.xml!"
        omml_cnt = doc_xml.count("<m:oMath")
        assert omml_cnt >= 10, f"Expected >=10 OMML equations in MAIN_DOCX, got {omml_cnt}!"
        ftr_xml = z.read("word/footer1.xml").decode("utf-8")
        assert ftr_xml.count("fldCharType=\"begin\"") == 1 and "Footer" not in ftr_xml, f"Unexpected footer XML: {ftr_xml}"
        root = ET.fromstring(z.read("word/document.xml"))
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        for idx, tbl in enumerate(root.findall(".//w:tbl", ns)):
            gcols = [int(c.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}w")) for c in tbl.findall("./w:tblGrid/w:gridCol", ns)]
            assert gcols[0] >= 2000, f"Table {idx+1} col 0 too narrow ({gcols[0]} dxa)!"
            assert sum(gcols) == 9020, f"Table {idx+1} total width {sum(gcols)} dxa != 9020 dxa!"
        print(f"   ✓ OOXML footer (clean single PAGE field), table widths (9020 dxa), OMML equations ({omml_cnt}), and real sub/sup ({doc_xml.count('w:val=\"subscript\"')}/{doc_xml.count('w:val=\"superscript\"')}) verified!")

    # Zero-unconverted-markup audit across EVERY generated DOCX (paragraph-by-paragraph)
    ns_w = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    for dp in doc_paths:
        with zipfile.ZipFile(dp, "r") as z:
            droot = ET.fromstring(z.read("word/document.xml"))
            for p_idx, p_el in enumerate(droot.findall(".//w:p", ns_w), 1):
                ptxt = "".join(t.text or "" for t in p_el.findall(".//w:t", ns_w))
                if not ptxt:
                    continue
                for bad_ch in ("~", "^", "$$", "\u21e5"):
                    assert bad_ch not in ptxt, f"Unconverted '{bad_ch}' in {dp.name} para {p_idx}: {ptxt!r}"
                cleaned = re.sub(r"\bGCN-Rand(?:om)?\*", "", ptxt)
                cleaned = re.sub(r"\bEEG (?:Fp|F|C)\*", "", cleaned)
                cleaned = re.sub(r"(?:^|[\s(])\*{1,3}(?=\s|$)", "", cleaned)
                assert "*" not in cleaned, f"Dangling asterisk in {dp.name} para {p_idx}: {ptxt!r}"
    # Guard against accidental Setext Heading 2 (long paragraph followed by '---')
    for dp in [MAIN_DOCX, SUPP_DOCX]:
        d_chk = docx.Document(dp)
        for p_idx, p in enumerate(d_chk.paragraphs, 1):
            if p.style and p.style.name == "Heading 2":
                assert len(p.text.strip()) <= 120, f"Suspiciously long Heading 2 in {dp.name} para {p_idx}: {p.text[:80]!r}"
    assert "positive semi-definiteness" in main_md, "Missing unambiguous 'positive semi-definiteness' in main_md!"
    assert not re.search(r"semi-definit\w*\s*\(PSD\)", main_md, flags=re.IGNORECASE), "Ambiguous '(PSD)' adjacent to semi-definiteness!"
    print("   ✓ Zero unconverted '~', '^', '$$', '\\u21e5', dangling '*', or ambiguous '(PSD)' across all 9 DOCX files!")

    # Abstract abbreviation & word-count audit
    abs_text = main_md.split("## Abstract\n\n")[1].split("\n\n**Keywords:**")[0]
    abs_wc = len(abs_text.split())
    assert 150 <= abs_wc <= 250
    allowed_abs_tokens = {"EEG", "EDF", "GCN", "GCNs", "OMST", "OLS", "ROC", "AUC", "TOST", "OOF", "PLI", "SPD", "RF", "SVM", "II", "BDI", "PD", "AIRM"}
    upper_toks = set(re.findall(r"\b[A-Z]{2,}\b", abs_text))
    undefined = []
    for tok in sorted(upper_toks):
        if tok in {"EEG", "EDF", "TOST", "ROC", "AUC", "GCN", "OMST", "GCNs", "PLI", "SPD", "PD", "AIRM"}:
            assert (f"({tok})" in abs_text or f"`{tok}" in abs_text or (tok == "OMST" and "GCN-OMST" in abs_text) or (tok == "PLI" and "GCN-Weighted-PLI" in abs_text)), f"Unintroduced {tok}"
        elif tok not in allowed_abs_tokens:
            undefined.append(tok)
    assert not undefined, f"Undefined uppercase acronyms in Abstract: {undefined}"
    print(f"   ✓ Abstract audit passed ({abs_wc} words; zero undefined acronyms)")

    # Springer Fig. N caption audit
    for i in range(1, 5):
        cap_m = re.search(rf"^\*\*Fig\. {i}\*\*\s+([^\n]+)", main_md, flags=re.M)
        assert cap_m, f"Missing bold '**Fig. {i}** ' caption!"
        cap_line = cap_m.group(1).strip()
        assert not cap_line.endswith("."), f"Fig. {i} caption ends with a period!"
        assert "(a)" in cap_line and "(b)" in cap_line, f"Fig. {i} missing lowercase (a)/(b) panel markers!"

    # Author-Year references bijection
    body_text = main_md.split("## References")[0]
    refs_section = main_md.split("## References")[1]
    assert len([l for l in refs_section.strip().splitlines() if l.strip()]) == len(REFS_ALPHA)
    for key, _ in REFS_ALPHA:
        sn, yr = [x.strip() for x in key.rsplit(",", 1)]
        p1, p2 = re.escape(key), rf"{re.escape(sn)}\s*\({re.escape(yr)}\)"
        p3 = rf"{re.escape(sn.replace('&', 'and'))}\s*\({re.escape(yr)}\)"
        assert re.search(p1, body_text) or re.search(p2, body_text) or re.search(p3, body_text), f"Uncited {key}"
    print(f"   ✓ Author-Year References: {len(REFS_ALPHA)}/{len(REFS_ALPHA)} verified!")

    # Markdown table pipe-count integrity audit
    for m_lbl, m_txt in [("Main Manuscript", main_md), ("Online Resource 1", supp_md)]:
        m_lines = m_txt.splitlines()
        idx_l = 0
        while idx_l < len(m_lines):
            if m_lines[idx_l].startswith("|") and idx_l + 1 < len(m_lines) and ":---" in m_lines[idx_l + 1]:
                exp_c = len(m_lines[idx_l + 1].strip("|").split("|"))
                hdr_c = len(m_lines[idx_l].strip("|").split("|"))
                assert hdr_c == exp_c, f"{m_lbl} table header col mismatch line {idx_l+1}: {hdr_c} != {exp_c}"
                j_l = idx_l + 2
                while j_l < len(m_lines) and m_lines[j_l].startswith("|"):
                    row_c = len(m_lines[j_l].strip("|").split("|"))
                    assert row_c == exp_c, f"{m_lbl} table row mismatch line {j_l+1}: {row_c} != {exp_c}"
                    j_l += 1
                idx_l = j_l
            else:
                idx_l += 1
    print("   ✓ Markdown table pipe-column alignment verified across all main & supplementary tables!")

    # Guard against stale scientific claims, placeholders, & phrasing
    combined = "\n".join([main_md, supp_md] + extra_texts)
    assert not re.findall(r"\b(we|our|ours|ourselves|us)\b", main_md + "\n" + supp_md, flags=re.IGNORECASE)
    for bad in [
        "theta slowing", "hardware prefiltering", "pre-filtering", "prefiltering",
        "Original Research / Resource", "12246", "102249", "18008428969", "45 CFR 46",
        "[Zenodo", "Online Resource 2", "degree-preserving random-rewired",
    ]:
        assert bad.lower() not in combined.lower(), f"Found guarded/placeholder term '{bad}'!"
    print("   ✓ Terminology, zero-placeholder, embedded-figure, & single-author audits passed cleanly!")


def main():
    print("=" * 80)
    print("Building Paper 2 (Springer Neuroinformatics v7) Consolidated Package")
    print("=" * 80)
    MANUSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    if (SUBMISSION_DIR / "Figures").exists():
        shutil.rmtree(SUBMISSION_DIR / "Figures")
    for stale_fn in [
        "05_Supplementary_Material_Neuroinformatics.docx",
        "05_Supplementary_Material_Neuroinformatics.md",
        "05b_Online_Resource_2_Benchmark_Tables.xlsx",
    ]:
        sp_old = SUBMISSION_DIR / stale_fn
        if sp_old.exists():
            sp_old.unlink()

    d = load_all_benchmark_data()
    main_md = build_main_manuscript(d)
    assert_no_file_identifiers(main_md)
    supp_md = build_supplementary_material(d)

    MAIN_MD.write_text(main_md, encoding="utf-8")
    SUPP_MD.write_text(supp_md, encoding="utf-8")
    md_to_docx(MAIN_MD, MAIN_DOCX, is_main=True)
    md_to_docx(SUPP_MD, SUPP_DOCX, is_main=False)
    md_to_pdf_via_chrome(MAIN_MD, MAIN_PDF, is_main=True)
    md_to_pdf_via_chrome(SUPP_MD, SUPP_PDF, is_main=False)
    print(f"✓ Generated {MAIN_DOCX.name}, {MAIN_PDF.name}, {SUPP_DOCX.name}, & {SUPP_PDF.name}")

    files_to_build = [
        ("01_Cover_Letter_Neuroinformatics", build_cover_letter(d), False),
        ("02_Research_Highlights_Neuroinformatics", build_highlights(d), False),
        ("03_Title_Page_Neuroinformatics", build_title_page(), False),
        ("04_Main_Manuscript_Neuroinformatics", main_md, True),
        ("05_Online_Resource_1_Neuroinformatics", supp_md, False),
        ("06_Declarations_CRediT_COI_Ethics", build_declarations(), False),
        ("07_Suggested_Reviewers", build_suggested_reviewers(), False),
    ]
    generated_docx = [MAIN_DOCX, SUPP_DOCX]
    extra_texts = []
    for stem, content, is_main_flag in files_to_build:
        mdp = SUBMISSION_DIR / f"{stem}.md"
        docxp = SUBMISSION_DIR / f"{stem}.docx"
        mdp.write_text(content, encoding="utf-8")
        md_to_docx(mdp, docxp, is_main=is_main_flag)
        generated_docx.append(docxp)
        if not is_main_flag:
            extra_texts.append(content)
        print(f"✓ Generated {stem} (.md, .docx)")

    shutil.copy2(MAIN_PDF, SUBMISSION_DIR / "04_Main_Manuscript_Neuroinformatics.pdf")
    shutil.copy2(SUPP_PDF, SUBMISSION_DIR / "05_Online_Resource_1_Neuroinformatics.pdf")

    for lock_f in list(SUBMISSION_DIR.glob("~$*")):
        try:
            lock_f.unlink()
        except Exception:
            pass

    chk_txt = build_submission_checklist(main_md)
    chk_p = SUBMISSION_DIR / "08_Submission_Checklist_Neuroinformatics.md"
    chk_p.write_text(chk_txt, encoding="utf-8")
    extra_texts.append(chk_txt)
    run_strict_audits(main_md, supp_md, extra_texts, generated_docx)

    if ARTIFACT_DIR.exists():
        mirror_map = [
            (MAIN_MD, ARTIFACT_DIR / "PAPER_2_NEUROINFORMATICS_v6.md"),
            (MAIN_DOCX, ARTIFACT_DIR / "PAPER_2_NEUROINFORMATICS_v6.docx"),
            (MAIN_PDF, ARTIFACT_DIR / "PAPER_2_NEUROINFORMATICS_v6.pdf"),
            (SUPP_MD, ARTIFACT_DIR / "Online_Resource_1_v6.md"),
            (SUPP_DOCX, ARTIFACT_DIR / "Online_Resource_1_v6.docx"),
            (SUPP_PDF, ARTIFACT_DIR / "Online_Resource_1_v6.pdf"),
            (SUBMISSION_DIR / "01_Cover_Letter_Neuroinformatics.docx", ARTIFACT_DIR / "Cover_Letter_Neuroinformatics_v6.docx"),
            (SUBMISSION_DIR / "02_Research_Highlights_Neuroinformatics.docx", ARTIFACT_DIR / "Highlights_Neuroinformatics_v6.docx"),
            (SUBMISSION_DIR / "03_Title_Page_Neuroinformatics.docx", ARTIFACT_DIR / "Title_Page_Neuroinformatics_v6.docx"),
            (REPORTS_DIR / "Figure_1.png", ARTIFACT_DIR / "Paper2_v6_Figure_1.png"),
            (REPORTS_DIR / "Figure_2.png", ARTIFACT_DIR / "Paper2_v6_Figure_2.png"),
            (REPORTS_DIR / "Figure_3.png", ARTIFACT_DIR / "Paper2_v6_Figure_3.png"),
            (REPORTS_DIR / "Figure_4.png", ARTIFACT_DIR / "Paper2_v6_Figure_4.png"),
        ]
        for s_p, d_p in mirror_map:
            shutil.copy2(s_p, d_p)
        print(f"✓ Mirrored {len(mirror_map)} core v7 deliverables to Artifact Directory.")

    print("=" * 80)
    print("ALL PAPER 2 NEUROINFORMATICS v7 DELIVERABLES BUILT AND AUDITED CLEANLY.")
    print("=" * 80)


if __name__ == "__main__":
    main()
