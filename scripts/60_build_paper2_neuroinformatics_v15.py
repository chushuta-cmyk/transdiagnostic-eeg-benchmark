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
from docx.enum.style import WD_STYLE_TYPE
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
SUBMISSION_DATE = "November 30, 2026"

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
    elif col_count == 9:
        c0 = 2020
    else:
        c0 = 2100
    rem = total_dxa - c0
    cw = rem // (col_count - 1)
    widths = [c0] + [cw] * (col_count - 1)
    widths[0] += total_dxa - sum(widths)
    return widths


def _set_cell_borders(tcPr, top=None, bottom=None):
    for existing in tcPr.findall(qn("w:tcBorders")):
        tcPr.remove(existing)
    t_xml = f'<w:top w:val="single" w:sz="{top}" w:space="0" w:color="000000"/>' if top else '<w:top w:val="none"/>'
    b_xml = f'<w:bottom w:val="single" w:sz="{bottom}" w:space="0" w:color="000000"/>' if bottom else '<w:bottom w:val="none"/>'
    tcPr.append(parse_xml(
        f'<w:tcBorders xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'{t_xml}<w:left w:val="none"/>{b_xml}<w:right w:val="none"/></w:tcBorders>'
    ))


def apply_three_line_table_styling(tbl):
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    for tag in ("w:tblBorders", "w:tblLayout", "w:tblW", "w:tblCellMar"):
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
    is_wide = col_count >= 8
    is_multipanel = len(tbl.rows) > 2 and any(r.cells[0].text.strip().startswith("Panel 3b") for r in tbl.rows)
    if is_wide:
        tblPr.append(parse_xml(
            '<w:tblCellMar xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:left w:w="45" w:type="dxa"/><w:right w:w="45" w:type="dxa"/></w:tblCellMar>'
        ))

    tblGrid = tbl._tbl.tblGrid
    if tblGrid is not None:
        for gc in list(tblGrid):
            tblGrid.remove(gc)
        for w_dxa in widths:
            tblGrid.append(parse_xml(f'<w:gridCol xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:w="{w_dxa}"/>'))

    hdr_pt, data_pt = (Pt(7.4), Pt(7.5)) if col_count >= 9 else ((Pt(8.2), Pt(7.8)) if is_wide else (Pt(9.0), Pt(8.6)))
    line_sp, sp_pad = (1.05, Pt(1.5)) if is_wide else (1.12, Pt(2.0))

    banner_indices, subhdr_indices = set(), set()
    for r_idx, row in enumerate(tbl.rows):
        trPr = row._tr.get_or_add_trPr()
        if trPr.find(qn("w:cantSplit")) is None:
            trPr.append(parse_xml(r'<w:cantSplit xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>'))
        txt0 = row.cells[0].text.strip()
        if is_multipanel and (txt0.startswith("Panel 3a") or txt0.startswith("Panel 3b")):
            banner_indices.add(r_idx)
        elif is_multipanel and txt0 == "Contrast":
            subhdr_indices.add(r_idx)
        elif (not is_multipanel) and r_idx == 0:
            subhdr_indices.add(r_idx)
            if trPr.find(qn("w:tblHeader")) is None:
                trPr.append(parse_xml(r'<w:tblHeader xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>'))
        for c_idx, cell in enumerate(row.cells):
            tcPr = cell._tc.get_or_add_tcPr()
            for existing in tcPr.findall(qn("w:tcW")):
                tcPr.remove(existing)
            w_val = widths[c_idx] if c_idx < len(widths) else widths[-1]
            tcPr.append(parse_xml(f'<w:tcW xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:w="{w_val}" w:type="dxa"/>'))

    for r_idx, row in enumerate(tbl.rows):
        if r_idx in banner_indices:
            top_sz = "8" if row.cells[0].text.strip().startswith("Panel 3b") else None
            for cell in row.cells:
                _set_cell_borders(cell._tc.get_or_add_tcPr(), top=top_sz, bottom=None)
            merged = row.cells[0].merge(row.cells[-1])
            for extra_p in list(merged.paragraphs)[1:]:
                extra_p._element.getparent().remove(extra_p._element)
            m_tcPr = merged._tc.get_or_add_tcPr()
            for existing in m_tcPr.findall(qn("w:tcW")):
                m_tcPr.remove(existing)
            m_tcPr.append(parse_xml('<w:tcW xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:w="9020" w:type="dxa"/>'))
            _set_cell_borders(m_tcPr, top=top_sz, bottom=None)
            for cp in merged.paragraphs:
                pPr = cp._p.get_or_add_pPr()
                if pPr.find(qn("w:noLnn")) is None:
                    pPr.append(parse_xml(r'<w:noLnn xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>'))
                cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
                cp.paragraph_format.keep_with_next = True
                cp.paragraph_format.line_spacing = line_sp
                cp.paragraph_format.space_before = Pt(3) if top_sz else sp_pad
                cp.paragraph_format.space_after = sp_pad
                for r in cp.runs:
                    r.font.name = "Times New Roman"
                    r.font.size = Pt(8.4)
                    r.font.bold = True
                    r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
        elif r_idx in subhdr_indices:
            for cell in row.cells:
                _set_cell_borders(cell._tc.get_or_add_tcPr(), top=None, bottom="6")
                for cp in cell.paragraphs:
                    pPr = cp._p.get_or_add_pPr()
                    if pPr.find(qn("w:noLnn")) is None:
                        pPr.append(parse_xml(r'<w:noLnn xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>'))
                    cp.paragraph_format.keep_with_next = True
                    cp.paragraph_format.line_spacing = line_sp
                    cp.paragraph_format.space_before = sp_pad
                    cp.paragraph_format.space_after = sp_pad
                    for r in cp.runs:
                        r.font.name = "Times New Roman"
                        r.font.size = hdr_pt
                        r.font.bold = True
                        r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
        else:
            for cell in row.cells:
                _set_cell_borders(cell._tc.get_or_add_tcPr(), top=None, bottom=None)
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

    if is_main:
        for st_name, st_pt, st_rgb in [
            ("Table Caption", Pt(10.0), RGBColor(0x1E, 0x29, 0x3B)),
            ("Table Note", Pt(9.0), RGBColor(0x33, 0x41, 0x55)),
            ("Figure Caption", Pt(9.5), RGBColor(0x1E, 0x29, 0x3B)),
        ]:
            if st_name not in [st.name for st in doc.styles]:
                st_obj = doc.styles.add_style(st_name, WD_STYLE_TYPE.PARAGRAPH)
                st_obj.base_style = doc.styles["Normal"]
            else:
                st_obj = doc.styles[st_name]
            st_obj.font.name = "Times New Roman"
            st_obj.font.size = st_pt
            st_obj.font.color.rgb = st_rgb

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
        elif is_main and re.match(r"^Table [1-5]\.", txt):
            p.style = doc.styles["Table Caption"]
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(12); p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.20
            for r in p.runs:
                r.font.name = "Times New Roman"; r.font.size = Pt(10.0); r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        elif is_main and re.match(r"^Note\.", txt):
            p.style = doc.styles["Table Note"]
            p.paragraph_format.space_before = Pt(3); p.paragraph_format.space_after = Pt(10)
            p.paragraph_format.line_spacing = 1.12
            for r in p.runs:
                r.font.name = "Times New Roman"; r.font.size = Pt(9.0); r.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
        elif is_main and re.match(r"^Fig\. [1-4]\b", txt):
            p.style = doc.styles["Figure Caption"]
            p.paragraph_format.space_before = Pt(3); p.paragraph_format.space_after = Pt(10)
            p.paragraph_format.line_spacing = 1.18
            for r in p.runs:
                r.font.name = "Times New Roman"; r.font.size = Pt(9.5); r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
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
      .tbl-caption {{ font-size: 9.5pt; line-height: 1.25; color: #1e293b; margin: 12px 0 4px 0; page-break-after: avoid; }}
      .tbl-note {{ font-size: 8.5pt; line-height: 1.25; color: #334155; margin: 3px 0 12px 0; }}
      .fig-caption {{ font-size: 9.0pt; line-height: 1.28; color: #1e293b; margin: 3px 0 12px 0; }}
      math[display="block"] {{ margin: 10px auto; font-size: 10.5pt; }}
      img {{ max-width: 100%; height: auto; display: block; margin: 6px auto; page-break-inside: avoid; }}
      table {{ width: 100%; border-collapse: collapse; margin: 6px 0 12px 0; font-size: 7.4pt; page-break-inside: auto; }}
      thead {{ display: table-header-group; }}
      tr {{ page-break-inside: avoid; }}
      th, td {{ border: none; padding: 3px 4px; text-align: center; vertical-align: middle; }}
      th:first-child, td:first-child {{ text-align: left; }}
      thead tr {{ border-top: 1.5px solid #000; border-bottom: 0.8px solid #000; font-weight: bold; }}
      tbody tr:last-child {{ border-bottom: 1.5px solid #000; }}
      table.multipanel {{ border-top: 1.5px solid #000; font-size: 7.0pt; }}
      table.multipanel th, table.multipanel td {{ padding: 2.5px 2px; }}
      tr.panel-row td {{ text-align: left !important; font-weight: bold; padding-top: 5px; padding-bottom: 2px; page-break-after: avoid; }}
      tr.panel-sep td {{ border-top: 1.0px solid #000 !important; padding-top: 6px; }}
      tr.subhdr-row td {{ font-weight: bold; border-bottom: 0.8px solid #000 !important; page-break-after: avoid; }}
      code {{ font-family: "Times New Roman", Times, serif; font-style: italic; font-size: inherit; color: inherit; }}
      hr {{ border: 0; border-top: 1px solid #cbd5e1; margin: 12px 0; }}
    </style>
    """
    raw_html = html_tmp.read_text(encoding="utf-8")
    if is_main:
        assert "<math " in raw_html, "Expected MathML <math> elements in Main HTML!"
        raw_html = re.sub(r"<p><strong>(Table [1-5]\.)</strong>", r'<p class="tbl-caption"><strong>\1</strong>', raw_html)
        raw_html = re.sub(r"<p><em>Note\.</em>", r'<p class="tbl-note"><em>Note.</em>', raw_html)
        raw_html = re.sub(
            r"<p>(<img\b[^>]*>)\s*<strong>(Fig\. [1-4])</strong>",
            r'<p>\1</p>\n<p class="fig-caption"><strong>\2</strong>',
            raw_html,
        )
        def _format_multipanel(m: re.Match) -> str:
            blk = m.group(0)
            if "Panel 3a." not in blk or "Panel 3b." not in blk:
                return blk
            blk = re.sub(r"^<table[^>]*>", '<table class="multipanel">', blk, count=1)
            blk = re.sub(
                r"<thead>\s*<tr[^>]*>.*?Panel 3a\..*?</tr>\s*</thead>\s*<tbody>",
                '<tbody>\n<tr class="panel-row"><td colspan="9"><strong>Panel 3a. Graph and Neural Models</strong></td></tr>',
                blk, flags=re.S, count=1,
            )
            blk = re.sub(
                r"<tr[^>]*>\s*<td[^>]*><strong>Panel 3b\.[^<]*</strong></td>(?:\s*<td[^>]*></td>)*\s*</tr>",
                '<tr class="panel-row panel-sep"><td colspan="9"><strong>Panel 3b. 76-D Classical and Univariate Baselines</strong></td></tr>',
                blk, flags=re.S, count=1,
            )
            blk = re.sub(
                r"<tr([^>]*)>(\s*<td[^>]*><strong>Contrast</strong>)",
                r'<tr\1 class="subhdr-row">\2',
                blk,
            )
            return blk
        raw_html = re.sub(r"<table\b[^>]*>.*?</table>", _format_multipanel, raw_html, flags=re.S)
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
        "**Table 1.** Parameterized [2.0, 30.0] Hz Spectral Effects and Fit Quality Across Ten Contrasts",
        "",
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
    lines.append("")
    lines.append(
        "*Note.* Fit error (MAE) is in Bels (log10[μV^2^/Hz]); †Study 2 excludes duplicate pairs, and Study 4 averages patient sessions (Supplementary Tables S22 and S26)."
    )
    return "\n".join(lines)


def build_table_2(d: dict) -> str:
    w, boot = d["bio_wide"], d["boot_d"]
    ft_df = w[w["marker"] == "frontal_theta_5ch"].set_index("cohort")
    chi_df = w[w["marker"] == "global_chi"].set_index("cohort")
    b_win = boot[(boot["marker"] == "frontal_theta_5ch") & (boot["comparison"] == "SP_1_40_minus_SP_2_30")].set_index("cohort")
    lines = [
        "**Table 2.** Spectral Estimators and Fit Windows on Frontal Theta and Aperiodic Exponent",
        "",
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
    lines.append("")
    lines.append(
        "*Note.* Δd shows paired 1,000-bootstrap shifts (d[1–40] minus d[2–30]); full grids and [2.0, 30.0] Hz OLS appear in Supplementary Tables S11 and S27A."
    )
    return "\n".join(lines)


def build_table_3(d: dict) -> str:
    """Unified 9-column Table 3 combining Panel 3a (Graph & Neural) and Panel 3b (Classical & Univariate)."""
    rep = d["rep10"]
    piv = rep.pivot(index="cohort", columns="model", values="mean_auc")
    mac = d["macro_v6"].set_index("scope")
    ps = d["part_sess"].set_index(["cohort", "model"])
    vdp = d["v7_deep"].pivot(index="cohort", columns="model", values="mean_auc")

    p9_cohorts = [
        ("Study 2: Mumtaz MDD (Eyes Closed)", "Study 2: MDD EC (N=56)"),
        ("Study 3: Cavanagh University Depression", "Study 3: Univ. Dep. (N=119)"),
        ("Study 4: UCSD Parkinson All Sessions", "Study 4: UCSD PD Sess. (n=31, N=46)"),
        ("Study 5a: Dementia AD vs Control", "Study 5a: Dementia AD (N=65)"),
        ("Study 5b: Dementia FTD vs Control", "Study 5b: Dementia FTD (N=52)"),
        ("Study 5c: Dementia All (AD+FTD) vs Control", "Study 5c: Dementia All (N=88)"),
        ("Study 6a: UNM PD-OFF vs Control", "Study 6a: UNM PD-OFF EO (N=50)"),
        ("Study 7: Iowa Parkinson (ds004584)", "Study 7: Iowa PD (N=149)"),
        ("Study 1: Sleep Deprivation (ds004902)", "Study 1: Sleep Depr. (n=71, N=142)"),
    ]
    nn8_keys = [c for c, _ in p9_cohorts if "5c" not in c]
    scope_ext_cohorts = {
        "k=8 Non-Nested (Session-Level Study 4)": nn8_keys,
        "k=7 Excl. Study 2 Batch-Confounded": [c for c in nn8_keys if not c.startswith("Study 2:")],
        "k=7 Drop 5b Shared-HC (AD Only)": [c for c in nn8_keys if "5b" not in c],
    }

    gnn_cols = [("GCN_OMST", "GCN-OMST"), ("GCN_Weighted_PLI", "GCN-WPLI"), ("GCN_Identity", "GCN-Id"), ("GCN_Random_EdgeMatched", "GCN-Rand\\*"), ("GCN_Full", "GCN-Full")]
    cls_cols = [("Tuned_LogisticRegression", "Tuned LR"), ("Tuned_Ridge", "Ridge"), ("Linear_SVM", "Lin-SVM"), ("RBF_SVM", "RBF-SVM"), ("RandomForest", "RF"), ("GBDT", "GBDT"), ("Single_Theta", "Single θ"), ("Single_Chi", "Single χ")]

    lines = [
        "**Table 3.** Repeated 10×5 Participant-Grouped ROC-AUC Across Graph Topologies, Neural Extensions, and Baselines",
        "",
        "| **Panel 3a. Graph and Neural Models** | | | | | | | | |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        "| **Contrast** | **GCN-OMST** | **GCN-WPLI** | **GCN-Id** | **GCN-Rand\\*** | **GCN-Full** | **OMST-Tuned** | **SpecCNN** | **Best Base.** |",
    ]

    def _fmt_p3a_row(slabel: str, g_vals: list[float], ext_vals: list[float | None], best_b: float) -> str:
        present = g_vals + [v for v in ext_vals if v is not None]
        mx = max(present)
        cells = []
        for v in g_vals + ext_vals:
            if v is None:
                cells.append("—")
            elif abs(v - mx) < 1e-9:
                cells.append(f"**{v:.3f}**")
            else:
                cells.append(f"{v:.3f}")
        cells.append(f"{best_b:.3f}")
        return f"| {slabel} | " + " | ".join(cells) + " |"

    for cname, slabel in p9_cohorts:
        g_vals = [float(piv.loc[cname, m]) for m, _ in gnn_cols]
        ext_vals = [float(vdp.loc[cname, "GCN_OMST_Tuned"]), float(vdp.loc[cname, "ShallowSpecCNN"])] if cname in vdp.index else [None, None]
        c_max = max(float(piv.loc[cname, m]) for m, _ in cls_cols)
        lines.append(_fmt_p3a_row(slabel, g_vals, ext_vals, c_max))

    s4_p_vals = [float(ps.loc[("Study 4: UCSD Parkinson All Sessions", m), "participant_mean_auc_10x5"]) for m, _ in gnn_cols]
    s4_p_cls = max(float(ps.loc[("Study 4: UCSD Parkinson All Sessions", m), "participant_mean_auc_10x5"]) for m, _ in cls_cols)
    lines.append(_fmt_p3a_row("Study 4 Participant-Level (n = 31)", s4_p_vals, [None, None], s4_p_cls))

    summary_cfgs = [
        ("k=8 Non-Nested (Session-Level Study 4)", "Mean k = 8 Non-Composite (Session Study 4)"),
        ("k=8 Non-Nested (Participant-Level Study 4)", "Sensitivity k = 8 Non-Composite (Part-Level Study 4)"),
        ("k=7 Excl. Study 2 Batch-Confounded", "Mean k = 7 Sensitivity (Excl. Study 2)"),
        ("k=7 Drop 5b Shared-HC (AD Only)", "Mean k = 7 Primary (Drop Shared-HC 5b)"),
        ("k=9 Primary (Incl. 5c)", "Mean k = 9 All Contrasts (Incl. Composite 5c)"),
    ]
    for s_key, s_lbl in summary_cfgs:
        r = mac.loc[s_key]
        gv = [float(r[m]) for m, _ in gnn_cols]
        if s_key in scope_ext_cohorts:
            sub_k = scope_ext_cohorts[s_key]
            ext_vals = [float(vdp.loc[sub_k, "GCN_OMST_Tuned"].mean()), float(vdp.loc[sub_k, "ShallowSpecCNN"].mean())]
        else:
            ext_vals = [None, None]
        cm = max(float(r[m]) for m, _ in cls_cols)
        lines.append(_fmt_p3a_row(s_lbl, gv, ext_vals, cm))

    lines.append("| **Panel 3b. 76-D Classical and Univariate Baselines** | | | | | | | | |")
    lines.append("| **Contrast** | " + " | ".join(f"**{lbl}**" for _, lbl in cls_cols) + " |")
    for cname, slabel in p9_cohorts:
        vals = [float(piv.loc[cname, m]) for m, _ in cls_cols]
        mx = max(vals)
        row_cells = []
        for (m, _), v in zip(cls_cols, vals):
            s = f"**{v:.3f}**" if abs(v - mx) < 1e-9 else (f"{v:.3f}†" if (m == "GBDT" and "Study 4" in cname) else f"{v:.3f}")
            row_cells.append(s)
        lines.append(f"| {slabel} | " + " | ".join(row_cells) + " |")
    s4_c_vals = [float(ps.loc[("Study 4: UCSD Parkinson All Sessions", m), "participant_mean_auc_10x5"]) for m, _ in cls_cols]
    s4_cells = [f"**{v:.3f}**" if abs(v - max(s4_c_vals)) < 1e-9 else (f"{v:.3f}†" if m == "GBDT" else f"{v:.3f}") for (m, _), v in zip(cls_cols, s4_c_vals)]
    lines.append(f"| Study 4 Participant-Level (n = 31) | " + " | ".join(s4_cells) + " |")
    for s_key, s_lbl in summary_cfgs:
        r = mac.loc[s_key]
        cv = [float(r[m]) for m, _ in cls_cols]
        lines.append(f"| {s_lbl} | " + " | ".join(f"**{v:.3f}**" if abs(v - max(cv)) < 1e-9 else f"{v:.3f}" for v in cv) + " |")

    lines.append("")
    lines.append(
        "*Note.* Values are 10×5 mean ROC-AUC; Best Base. is Panel 3b row maximum, `GCN-Rand`\\* matches edges, k=7 Primary/Sensitivity omit 5b/Study 2, †Study 4 GBDT=0.475 (0.627 leaf=5; Tables S7b, S10b, S20, S21)."
    )
    return "\n".join(lines)


def build_table_4(d: dict) -> str:
    """Clean single-panel Table 4 for disjoint Split-Target-HC transfer (Panel 4b reported in Supplementary Table S19)."""
    pd_tx, td_tx = d["pd_tx"], d["td_tx"]
    def mean_sd_str(row):
        return f"{row['auc']:.3f} (±{row['split_hc_sd']:.3f})"

    lines = [
        "**Table 4.** Calibration-Assisted Cross-Cohort Transfer Without Retraining: Disjoint 50/50 Split-Target-HC (20-Split Mean ROC-AUC)",
        "",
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
        ("Iowa_PD", "Dementia_All", "Iowa PD (149) → Dementia All (88)", "Elevated Theta (PD→Dem.)"),
        ("Dementia_All", "Iowa_PD", "Dementia All (88) → Iowa PD (149)", "Elevated Theta (Dem.→PD)"),
        ("Sleep_Debt", "Dementia_All", "Sleep Deprivation (142) → Dementia All (88)", "Elevated Theta (Acute→Dem.)"),
        ("Dementia_All", "Sleep_Debt", "Dementia All (88) → Sleep Deprivation (142)", "Elevated Theta (Dem.→Acute)"),
        ("Sleep_Debt", "Iowa_PD", "Sleep Deprivation (142) → Iowa PD (149)", "Elevated Theta (Acute→PD)"),
        ("Iowa_PD", "Sleep_Debt", "Iowa PD (149) → Sleep Deprivation (142)", "Elevated Theta (PD→Acute)"),
        ("Dementia_All", "Mumtaz_MDD", "Dementia All (88) → Outpatient MDD EC (56)", "Cross-Disorder (Discordant)"),
        ("Mumtaz_MDD", "Dementia_All", "Outpatient MDD EC (56) → Dementia All (88)", "Cross-Disorder (Reverse)"),
        ("Sleep_Debt", "Mumtaz_MDD", "Sleep Deprivation (142) → Outpatient MDD EC (56)", "Cross-Disorder (Discordant)"),
        ("Mumtaz_MDD", "Sleep_Debt", "Outpatient MDD EC (56) → Sleep Deprivation (142)", "Cross-Disorder (Reverse)"),
        ("Iowa_PD", "Mumtaz_MDD", "Iowa PD (149) → Outpatient MDD EC (56)", "Cross-Disorder (Discordant)"),
        ("Mumtaz_MDD", "Iowa_PD", "Outpatient MDD EC (56) → Iowa PD (149)", "Cross-Disorder (Reverse)"),
    ]:
        r_g = td_raw.loc[(src, tgt)]
        vals = [float(td_piv.loc[(src, tgt), m]) for m in ("GCN_OMST", "GCN_Identity", "Tuned_LR", "RandomForest", "GBDT")]
        mx = max(vals)
        lines.append(f"| {lbl} | {rtype} | " + " | ".join(f"**{mean_sd_str(r_g) if i == 0 else f'{v:.3f}'}**" if abs(v - mx) < 1e-9 else (mean_sd_str(r_g) if i == 0 else f"{v:.3f}") for i, v in enumerate(vals)) + " |")

    lines.append("")
    lines.append("*Note.* Values are 20-split mean ROC-AUC using 50/50 target-control standardization without retraining (distributions and gain tests in Supplementary Tables S15–S16 and S19).")
    return "\n".join(lines)


def build_table_5(d: dict) -> str:
    reg = d["reg"]
    lines = [
        "**Table 5.** Out-of-Fold Clinical Severity Regressions With Paired Four-Model Max-Statistic Permutations",
        "",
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
        "*Note.* Selected Model gives highest 10×5 mean r across four regressors, using 1,000 aligned max-statistic permutations (full table in Supplementary Table S14)."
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
        f"Quantitative electroencephalography (EEG) biomarkers and deep learning models often report high single-site accuracy but fail to generalize across clinical centers. "
        f"Because spectral estimation, data provenance, model architecture, and validation design are rarely audited together, the causes remain unclear. "
        f"I present an open Python benchmark across seven public resting-state EEG datasets harmonized to a shared 19-channel montage ({acc['total_unique_participants']} participants; {acc['total_analyzed_sessions']} sessions) covering sleep deprivation, depression, Parkinson's disease, and dementia. "
        f"First, fitting spectra only inside the passband interior (2.0 to 30.0 Hz) reduced filter-edge distortion and masked-regression bias. "
        f"Raw file audits also uncovered duplicate recordings and acquisition-date batch confounding in a widely reused outpatient depression dataset. "
        f"Once confounded controls were excluded, its apparent theta effect disappeared (d = −0.08). "
        f"Across Parkinson's disease and dementia cohorts, frontal periodic theta kept a positive direction (subgroup Cohen's d = {ndg_m['pooled_d']:+.2f}). "
        f"Second, under participant-grouped cross-validation in modest clinical samples (N = 31 to 149), graph convolutional networks (GCNs) built on pruned connectivity graphs showed pooled equivalence, within ±0.02 area under the receiver operating characteristic curve (AUC), to random and dense graphs. "
        f"Neither tuned GCNs nor compact convolutional networks beat linear or Riemannian covariance baselines on average. "
        f"Third, {pli_s['pct_indefinite_raw']:.1f}% of symmetrized phase-lag connectivity matrices were indefinite, and session-level leakage biased validation accuracy in both directions. "
        f"Calibration-assisted site transfer depended on spectral alignment. "
        f"Removing ceiling controls collapsed severity prediction in dementia and attenuated Parkinson's associations below corrected significance (out-of-fold R² ≤ 3.5%). "
        f"The benchmark provides guardrails separating generalization from estimator, provenance, and validation artifacts."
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

At the modeling level, routine clinical 19-channel 10–20 EEG studies typically involve modest samples (here N = 31 to 149; Varoquaux, 2018; Roy et al., 2019; Gemein et al., 2020; Brookshire et al., 2024). To extract structure from such recordings, researchers combine phase-based connectivity with data-driven graph pruning, following the graph-theoretical view of brain networks (Bullmore & Sporns, 2009; Rubinov & Sporns, 2010). The phase-lag index (PLI) suppresses volume conduction (Stam et al., 2007; Vinck et al., 2011). Orthogonal Minimum Spanning Trees (OMST) then prune a sensor graph to a sparse backbone by maximizing Global Cost Efficiency (GCE; Dimitriadis et al., 2017a; Dimitriadis et al., 2017b). Riemannian classifiers take a different route and operate on symmetric positive-definite (SPD) spatial covariance matrices (Barachant et al., 2013; Congedo et al., 2017). Graph Convolutional Networks (GCNs; Kipf & Welling, 2017) and compact convolutional neural networks (CNNs; Lawhern et al., 2018; Schirrmeister et al., 2017) promise structured inductive bias. These tools were designed for richer data than a few dozen participants and 19 electrodes, so three questions remain untested. Do unconditioned symmetrized PLI matrices satisfy the positive semi-definiteness that SPD manifolds require? Do `GCN-OMST` or compact CNNs improve on random graphs, isolated nodes, linear baselines, or Affine-Invariant Riemannian Metric (AIRM) covariances once cross-validation correlation is modeled properly (Nadeau & Bengio, 2003)? And how does session-level leakage distort validation across repeated visits (Saeb et al., 2017; Little et al., 2017; Brookshire et al., 2024)?

At the translational level, accuracy within one cohort rarely shows whether normative calibration transfers across sites without retraining (Wolfers et al., 2018; Rutherford et al., 2022). It also cannot show whether severity correlations survive once healthy controls are removed. To examine all three stages within a single reproducible framework, I assembled an open Python benchmark across seven public EEG datasets harmonized to a shared 19-channel 10–20 subset ({acc['total_unique_participants']} unique primary participants; {acc['total_analyzed_sessions']} primary sessions; {acc['total_spectra'] // 19} recordings; {acc['total_spectra']:,} channel spectra), implemented with `MNE-Python` (Gramfort et al., 2013) and `specparam` (Donoghue et al., 2020). This workflow tests how spectral fit boundaries, referencing, and raw file provenance alter physiological conclusions, evaluates whether sensor graphs or deep networks outperform simpler baselines once cross-validation correlation is modeled, and probes calibration-assisted site transfer and within-patient severity limits.

---

## 2. Materials and Methods

### 2.1 Public Cohorts and Data Curation
Seven public resting-state EEG archives from OpenNeuro and Figshare were curated under EEGLAB, Brain Imaging Data Structure (BIDS), and MNE conventions (Delorme & Makeig, 2004; Gramfort et al., 2013; full metadata in Online Resource 1, Supplementary Table S3). Together, these archives span acute sleep pressure, undergraduate screening versus outpatient depression, and neurodegenerative Parkinson's disease and dementia while crossing native 19-channel versus downsampled 32- or 64-channel arrays, eyes-open versus eyes-closed rest, and single- versus repeated-visit designs. Studies 2 and 5 were recorded natively on 19 channels, whereas Studies 1, 3, 4, 6, and 7 were harmonized to the shared 19-channel 10–20 subset. From 574 enrolled participants across the primary cohorts, eight were excluded prior to modeling because six Study 2 enrollees lacked an eyes-closed EDF file in the public deposit and two Study 3 participants scored in the excluded intermediate symptom band on the Beck Depression Inventory-II (BDI-II 10 to 13). Raw-file SHA-256 hashing removed exact duplicates (Section 3.1), leaving {acc['total_unique_participants']} unique primary participants, {acc['total_analyzed_sessions']} primary sessions, and {acc['total_spectra'] // 19} recordings including secondary eyes-open files from Study 2 (Supplementary Figure S5).

Three cohorts examined acute arousal or affective symptoms. In Study 1 (sleep deprivation, `ds004902`; Xiang et al., 2024), 71 young adults were recorded eyes-open after normal sleep and after 36 h of total sleep deprivation (142 paired sessions). In Study 2 (outpatient MDD, Figshare `4244171`; Mumtaz et al., 2017), task and duplicate exports were removed from 181 public EDF files to isolate a primary eyes-closed cohort (Study 2a: 29 patients, 27 healthy controls [HC]) and a secondary eyes-open cohort (Study 2b: 31 patients, 27 HC), noting that individual ages are not included in the public release. Across Study 2, 53 participants overlapped between conditions and five appeared only eyes-open, yielding 61 unique Study 2 individuals and 569 total unique individuals across primary and secondary cohorts. In Study 3 (university depression screening, `ds003478`; Cavanagh et al., 2019), 119 undergraduates recorded eyes-open contrasted high symptoms (BDI-II ≥ 14; n = 44) against low symptoms (BDI-II ≤ 7; n = 75).

Four cohorts examined neurodegenerative dementia and Parkinson's disease, enabling tests of medication state, shared-control dependence, and clinical severity. In Study 5 (AHEPA dementia, `ds004504`; Miltiadous et al., 2023), 88 eyes-closed recordings paired with Mini-Mental State Examination (MMSE) scores contrasted Alzheimer's disease (Study 5a, n = 36), frontotemporal dementia (Study 5b, n = 23), and both combined (Study 5c, n = 59) against a shared set of 29 HC. In Study 4 (UCSD Parkinson's disease, `ds002778`; George et al., 2013; Rockhill et al., 2020), 15 patients recorded OFF (≥ 12 h withdrawal) and ON medication plus 16 HC yielded 46 eyes-open sessions; group spectral tests average medication states within patient, whereas classification evaluates both session-level and participant-averaged accuracy. In Study 6 (UNM Parkinson's washout, `ds003490`; Cavanagh et al., 2018), 25 patients recorded OFF (≥ 15 h withdrawal; Study 6a) and ON medication (Study 6b; combined 6c) plus 25 HC contributed 75 sessions, restricted here to the initial 60 s of eyes-open rest prior to oddball stimuli. Finally, Study 7 (Iowa Parkinson's cohort, `ds004584`; Singh et al., 2023; Anjum et al., 2024) provided 149 eyes-open recordings (100 patients ON medication, 49 HC) with Montreal Cognitive Assessment (MoCA) and Unified Parkinson's Disease Rating Scale part III (UPDRS-III) scores.

### 2.2 Signal Preprocessing and Spectral Parameterization
All recordings were re-referenced to a common average across the 19 shared channels (Supplementary Table S5). Signals were band-pass filtered from 1.0 to 40.0 Hz with a zero-phase Hamming-window finite impulse response (FIR) filter (1.0 Hz lower and 10.0 Hz upper transition bandwidths; 3.3 s filter length corresponding to 825 to 1,691 taps at native sampling rates) and resampled to 250 Hz. Continuous data were cut into 4.0 s epochs. Epochs exceeding 150 μV peak to peak were rejected, with a 200 μV limit in Study 7 (Supplementary Table S8). Power spectral densities (PSDs) and fitting errors are reported in Bels (B, log~10~[μV^2^/Hz]).

Channel PSDs were computed with Welch's method (2.0 s Hamming windows, 50% overlap, 0.50 Hz resolution). Each spectrum was decomposed into aperiodic and periodic components with `SpectralGroupModel` in `specparam` (formerly FOOOF; version 2.0.0rc7; Donoghue et al., 2020, 2022) using a fixed aperiodic mode. Full settings are given in Supplementary Section S1.1 and Figure S1. To avoid filter roll-off near the 1.0 and 40.0 Hz passband edges, primary models were fitted only inside the interior window of 2.0 to 30.0 Hz:

$$\\log_{{10}} P(f) = (b - \\chi \\log_{{10}} f) + \\sum_{{k=1}}^{{K}} G_k(f), \\quad f \\in [2.0, 30.0]\\text{{ Hz}} \\qquad (1)$$

Here, b is the broadband offset, χ is the aperiodic exponent, and each $G_k(f)$ is a Gaussian peak modeling rhythmic power. After subtracting the aperiodic fit, flattened periodic residuals were averaged within delta/theta (2.0–4.0 Hz), theta (4.0–8.0 Hz), and alpha (8.0–13.0 Hz) bands. Summaries covered five frontal electrodes (Fp1, Fp2, F3, Fz, F4), a dorsal frontal cluster (F3, Fz, F4), five posterior electrodes (P3, Pz, P4, O1, O2), and all 19 channels. Posterior individual alpha peak frequency (IAPF, 7.0–13.5 Hz) was also extracted. Positive 4–8 Hz residuals indicate frontal periodic theta elevation, and a lower IAPF indicates alpha slowing.

### 2.3 Sensor Graphs, Spatial Covariance, and Predictive Models
Pairwise PLI matrices were computed from 4.0 to 13.0 Hz (Stam et al., 2007; Vinck et al., 2011). Each matrix was converted to edge costs, $c_{{ij}} = (1 - \\mathrm{{PLI}}_{{ij}}) + 10^{{-4}}$, and pruned with OMST to maximize GCE (Dimitriadis et al., 2017a; Dimitriadis et al., 2017b; Supplementary Section S1.2). PLI is a pairwise phase statistic and not an inner-product kernel. Symmetrized $I_{{19}} + \\mathrm{{PLI}}$ matrices are therefore not guaranteed to be positive semi-definite, so their eigenvalues were audited (Section 2.5).

In parallel, regularized $19 \\times 19$ spatial covariance matrices $\\Sigma = (1/T)XX^\\top + 10^{{-5}}(\\mathrm{{tr}}\\,\\Sigma / 19)I_{{19}}$ were computed from clean 1.0–40.0 Hz epochs and projected onto the 190-dimensional tangent space (Barachant et al., 2013; Congedo et al., 2017). Primary Riemannian features used Log-Euclidean mapping at the fixed identity matrix. A stricter baseline whitened each covariance with an AIRM Fréchet mean estimated solely inside each outer training fold.

Classification used 10 repeats of stratified 5-fold cross-validation grouped by participant (50 outer folds, zero participant overlap). Inside every training fold, features were standardized relative to training healthy controls, $z_{{ij}} = (x_{{ij}} - \\mu_{{\\mathrm{{HC,train}}}}) / \\sigma_{{\\mathrm{{HC,train}}}}$ (Rutherford et al., 2022). Across 12 contrasts, I trained a compact 3,362-parameter `NormativeGCN` on five graphs: `GCN-OMST`, `GCN-Weighted-PLI`, edge-less `GCN-Identity`, `GCN-Random`\\* (an Erdős–Rényi graph matched to each session's edge count), and dense `GCN-Full`.

Tabular comparisons used 76 channel spectral features (19 channels × 4 parameters: periodic residuals in 2–4 Hz, 4–8 Hz, and 8–13 Hz plus χ). Four linear and kernel classifiers were tuned by inner 3-fold cross-validation (logistic regression [LR], ridge, linear support vector machine [SVM], and radial basis function [RBF] SVM), whereas two tree ensembles used fixed default settings (random forest [RF] and gradient-boosted decision trees [GBDT]). In Study 4 (n = 31, N = 46; training fold size ≈ 37), the default GBDT leaf threshold (min_samples_leaf = 20) prevented splitting and produced constant predictions (AUC = 0.475; lowering the threshold to 5 yielded 0.627 without altering model rankings; Supplementary Table S7b). Two single-feature baselines used frontal theta or χ alone. To rule out under-tuning and feature compression, two neural extensions were added for the eight non-composite contrasts (omitting pooled Study 5c): an inner-tuned `GCN-OMST-Tuned` and a 1,770-parameter spectral-spatial CNN (`ShallowSpecCNN`) reading standardized $19 \\times 57$ log-PSD tensors (Lawhern et al., 2018; Schirrmeister et al., 2017). Architectures, single-feature and leave-one-feature-out ablations, hyperparameter grids, and full 12-contrast cross-validation tables appear in Supplementary Tables S6, S7, S7b, S7c, S10, and S20.

### 2.4 Statistical Equivalence, External Transfer, and Clinical Regression
To test group spectral shifts and cross-cohort consistency, Stage 1 differences used Welch or paired t-tests with Benjamini–Hochberg false-discovery control ($q_{{10}}$, $q_{{50}}$). DerSimonian–Laird random-effects meta-analysis with Hartung–Knapp adjustment pooled frontal theta effects across all six non-composite case-control cohorts (K = 6) and the five unconfounded cohorts omitting Study 2 (K = 5), followed by an exploratory subgroup analysis across neurodegenerative Parkinson's disease and dementia cohorts (k = 4 overall; k = 3 for eyes-open Parkinson's cohorts; DerSimonian & Laird, 1986; Hartung & Knapp, 2001). Note that I² heterogeneity estimates are imprecise at small k and must be read cautiously (von Hippel, 2015; Supplementary Table S22).

To test whether graph topology improves decoding over random or dense graphs in Stage 2, repeated cross-validation AUC comparisons accounted for shared training folds. Per-contrast differences used the Nadeau & Bengio (2003) corrected variance combining within-repeat fold correlation with between-repeat variance (df = 9; equations in Supplementary Section S1.4). Equivalence within ±0.02 AUC, and ±0.04 as a secondary bound, was evaluated using two one-sided tests (TOST; Schuirmann, 1987; Lakens, 2017). The ±0.02 AUC margin was chosen as a smallest effect size of interest representing less than one misclassified participant pair per test fold in cohorts of N = 31 to 149 (and below typical fold standard deviations of 0.03 to 0.08). Contrast differences were pooled via random-effects meta-analysis with Holm correction across the four graph comparisons (Holm, 1979; Supplementary Table S10b), testing the pooled mean difference rather than equivalence in every cohort. Because Stage 2 evaluates relative graph topology on identical fold-standardized features rather than Study 2 diagnostic validity, Study 2 was retained in the primary seven-contrast family omitting shared-control Study 5b (k = 7). Separate sensitivity checks repeated pooled TOST across the inclusive eight-contrast set (k = 8), after excluding Study 2 (k = 7 Excl. Study 2), and after dropping both Study 5b and Study 2 (k = 6; Supplementary Table S10b). Paired t and Wilcoxon tests also compared tuned `GCN-OMST` and `ShallowSpecCNN` against `Linear SVM` and Riemannian random forests across the eight non-composite contrasts.

To evaluate cross-center transfer without retraining in Stage 3, twenty directed pairs drawn from independent archives with zero participant overlap (six Parkinson's center pairs, two affective pairs, and all twelve cross-disorder pairs among sleep deprivation, outpatient depression, Parkinson's disease, and dementia) underwent 20 random 50/50 splits of target controls (Supplementary Tables S15, S16, S19). In each split, standardization statistics came from one half of target controls and were evaluated on the other half plus all target patients, with zero target labels entering training. Because target-control moments re-center features, this protocol evaluates calibration-assisted transfer rather than zero-shot generalization.

To test whether resting-state features track continuous clinical severity, out-of-fold regressions targeted MMSE in Study 5 and both MoCA and UPDRS-III in Study 7. Each endpoint ran $10 \\times 5$ cross-validation across four models (GBDT, RF, RBF support vector regression [SVR], and ridge), both across all participants and within patients only. Exact significance came from 1,000 aligned permutations yielding single-model p-values and four-model max-statistic p-values (Supplementary Table S14). The three clinical endpoints were treated as one exploratory family and Holm-corrected together.

### 2.5 Forensic and Sensitivity Audits
To examine how spectral choices affected group conclusions, I ran three boundary and estimator checks. First, fit stability was mapped across a 25-configuration grid varying lower bounds (1.0 to 3.0 Hz) and upper bounds (25.0 to 40.0 Hz, extended to 45.0 Hz on raw Study 2 files; Supplementary Table S27A), plus a sensitivity check excluding low-fit spectra ($R^2 < 0.80$). Second, primary 2.0 to 30.0 Hz residuals were compared against 1.0 to 40.0 Hz `specparam`, masked [7, 14] Hz regression, and summed Gaussian peaks via 1,000 stratified bootstraps, while all fitted spectra were verified against stable `fooof` v1.1.1 (Supplementary Table S27B). Third, Monte Carlo simulations with known ground truth (150 trials per scenario; Supplementary Section S1.3, Table S11) tested how broad alpha peaks and high-frequency roll-off distort periodic theta estimates, with the attenuation scenario parameterized from Study 2's empirical 30 to 40 Hz roll-off to test mechanistic sufficiency. In addition, multiplicative voltage scaling (0.01× to 100× across 285 spectra, plus 0.5× to 5.0× shifts in Parkinson's transfer) separated analytical gain invariance from target calibration error (Supplementary Tables S2, S19). Across these checks, stability was evaluated in terms of Cohen's d shifts, fit R², and transfer AUC drift.

To examine whether archive provenance or referencing artifacts drove group differences, I audited raw recordings and alternative montages. In Study 2, raw EDF headers and unfiltered 0.5 to 80 Hz Welch spectra were extracted across all eyes-closed files to detect acquisition-batch effects. In Study 7, BIDS metadata specify 63 channels referenced online to Pz. Note that adding a zero-valued Pz channel prior to common-average referencing recovers the Pz potential algebraically but relies on the assumed online reference. The primary reconstruction was therefore verified against a strictly 18-channel physical average reference (`CAR18_NoPz`) and a spherical-spline interpolated Pz (`CAR19_SplinePz`; Supplementary Table S28). Age- and epoch-adjusted ANCOVAs further tested demographic and data-length confounding across cohorts (Supplementary Table S25), and Study 6 included a pure eyes-closed check. For these audits, robustness was evaluated by comparing effect sizes and classification AUCs before and after adjustment.

In addition, geometric and leakage audits tested whether mathematical assumptions or data splitting distorted model comparisons. Because PLI is a pairwise phase statistic rather than an inner-product kernel, symmetrized $I_{{19}} + \\mathrm{{PLI}}$ matrices are not guaranteed to be positive semi-definite. Eigenvalues were audited across all primary sessions, comparing Euclidean PLI vectors against diagonal-loaded and eigenvalue-clipped conditioned versions. Strict fold-wise AIRM whitening was contrasted with a deliberately leaky global reference to isolate transductive optimism (Supplementary Table S21C). To measure splitting bias in repeated-visit cohorts (Studies 1, 4, and 6c), participant-grouped folds were compared against session-mixed folds (Supplementary Table S18). Note that session mixing places recordings from the same participant in both training and test splits, which biases accuracy up or down depending on whether repeated visits carry identical labels. Aligned permutation tests also audited decoding significance (Supplementary Figure S6). For these audits, impact was evaluated via the fraction of indefinite matrices and the resulting change in out-of-fold AUC.

Finally, three sensitivity checks tested whether equivalence findings depended on sample size, session aggregation, or single cohorts. Learning curves across 25% to 100% of training data (Studies 1, 3, and 7; Supplementary Table S7c) tested whether neural models improve relative to baselines as sample size grows. Participant-averaged AUCs were compared against session-level AUCs in repeated-visit Parkinson's cohorts to confirm that multiple visits per patient did not alter rankings (Supplementary Table S10c). Extra seven-contrast subsets omitting Study 5a or Study 2 verified that pooled equivalence did not depend on a single cohort. Across these checks, stability was evaluated in terms of AUC trajectories and pooled equivalence p-values.

---

## 3. Results

### 3.1 Spectral Fit Windows, Archive Confounding, and Group Effects
To examine how spectral fit choices affect group conclusions across the ten cohort contrasts (Table 1, Fig. 1), I first evaluated passband-interior parameterization (2.0 to 30.0 Hz). Across all 13,927 channel spectra, the solver produced zero hard failures, with cohort median $R^2$ ranging from 0.959 to 0.985 and agreeing closely with stable `fooof` estimates (Supplementary Figure S4, Tables S23, S27B). Between 2.7% and 13.8% of channel spectra per cohort fell below $R^2 = 0.80$; these were retained without post-hoc censoring, and excluding them shifted frontal theta effect sizes by at most 0.097 d without changing any cohort's direction or significance. When the fit window was widened to 1.0 to 40.0 Hz, model quality broke down selectively in Study 2 (Table 2, Fig. 2a). High-frequency roll-off near the passband edge shrank its nominal theta effect (d = −0.195 vs. −1.188) and reversed the sign of the aperiodic slope. In clean Study 3 spectra, the opposite distortion appeared: masked [7, 14] Hz linear regression exaggerated negative frontal theta even inside the same 2.0 to 30.0 Hz window (d = −0.669 vs. −0.464). In calibrated simulations, broad alpha peaks similarly biased masked regression (−0.322 d, reduced to −0.133 d under interior `specparam`), and Study 2's empirical roll-off was sufficient to invert [1.0, 40.0] Hz fits (Fig. 2b; Supplementary Table S11). Note that even small boundary or estimator choices can substantially attenuate or invert a group-level spectral inference.

To understand why Study 2 behaved so differently from the remaining archives, I audited its raw 181-file EDF deposit (Fig. 2c; Supplementary Table S26). File hashing uncovered two exact duplicate pairs, leaving 29 depressed outpatients and 27 unique healthy controls. Acquisition timestamps then revealed almost no temporal overlap between groups: every patient was recorded between April and July 2013, whereas only four of the 27 controls were recorded in that window. Even though every file carried identical filter header tags, unfiltered spectra separated the cohort by recording date. January-2013 controls exhibited elevated 6 Hz power and unnotched 50 Hz line noise, distinguishing them from 2011 controls alone (d = +3.35). Meanwhile, all April to July 2013 recordings, from patients and date-matched controls alike, shared steep attenuation at both spectral edges. When January-2013 controls were excluded, periodic theta separation disappeared (d = −0.082, p = 0.752), whereas batch-linked broadband slope still supported random-forest AUCs above 0.80. This demonstrates that pooled case-control contrasts of this archive cannot separate depression from acquisition batch.

Setting aside this confounded cohort, frontal periodic theta elevation emerged as the most consistent finding outside depression screening (Table 1, Fig. 1a). Frontal theta rose significantly after 36 h sleep deprivation (d~z~ = +0.355, p = 0.0039), in Alzheimer's disease and frontotemporal dementia, and in Iowa and ON-medication UNM Parkinson's cohorts (+0.867 and +0.633, $q_{{10}} = 0.0379$). Smaller medication-off Parkinson's samples showed positive trends whose intervals spanned zero (+0.528 and +0.427), whereas the undergraduate depression screen shifted negatively (−0.464, $q_{{10}} = 0.0230$). Across all six non-composite case-control cohorts, overall random-effects pooling spanned zero (K = 6: d_RE = +0.205, p_HKSJ = 0.8748, I² = 91.9%), as did omitting Study 2 (K = 5: d_RE = +0.476, p_HKSJ = 0.6291). Exploratory subgroup pooling supported positive frontal theta across neurodegenerative Parkinson's and dementia cohorts (k = 4: d_RE = +0.787, p_HKSJ = 0.0118) and eyes-open Parkinson's cohorts (k = 3: d_RE = +0.709, p_HKSJ = 0.0375; Supplementary Table S22). Note that small-k Hartung–Knapp intervals remain sensitive to cohort choice, spanning zero when Alzheimer's-only Study 5a replaced combined dementia (p_HKSJ = 0.0681) or when Iowa Study 7 was omitted (p_HKSJ = 0.1164). Across sleep-deprivation and neurodegenerative cohorts, positive frontal theta patterns held across dorsal electrode clusters, age- and epoch-adjusted models, 18-channel referencing in Study 7, and pure eyes-closed rest in Study 6 (Supplementary Tables S13, S17, S25, S28), whereas posterior alpha power varied sharply across Parkinson's sites (Supplementary Table S24).

{t1}

{t2}

![Fig. 1](Figure_1.png){{width=6.5in}}
**Fig. 1** Parameterized [2.0, 30.0] Hz spectral effect sizes across ten contrasts (564 unique participants) showing Cohen's d (95% CI) for **(a)** five-channel frontal periodic theta (4–8 Hz), **(b)** 19-channel low-frequency periodic residual (2–4 Hz), **(c)** five-channel posterior periodic alpha (8–13 Hz), and **(d)** 19-channel global aperiodic exponent χ (\\* q_50 < 0.05, \\*\\* q_50 < 0.01, \\*\\*\\* q_50 < 0.001, † q_10 < 0.05). Study 2 (29 MDD vs. 27 HC) reflects batch-confounded acquisition, whereas neurodegenerative cohorts show positive frontal periodic theta elevation

![Fig. 2](Figure_2.png){{width=6.5in}}
**Fig. 2** Spectral estimator confounding, synthetic mechanism demonstrations, and Study 2 EDF batch forensics showing **(a)** frontal periodic theta effect sizes across [7, 14] Hz masked OLS, [1, 40] Hz `specparam`, and [2, 30] Hz `specparam`, **(b)** calibrated synthetic demonstration results (150 trials/scenario) showing negative OLS theta bias (−0.32 d in S2) and [1, 40] Hz roll-off inverted theta polarity (+1.82 d vs. true −1.16 d; bias +2.98 d in S3), and **(c)** unfiltered EDF spectra (0.5–80 Hz computed, 0.5–65 Hz shown; mean ± SEM) exposing shared Apr–Jul 2013 roll-off in MDD (n = 29) and date-matched controls (n = 4) versus 2011 (n = 9) and 50 Hz-contaminated Jan-2013 controls (n = 14)

### 3.2 Graph, Convolutional, and Riemannian Classification
Next, I tested whether sensor-graph pruning or neural complexity improves classification over simpler baselines in routine 19-channel clinical cohorts (Table 3, Fig. 3a). Global cost efficiency of OMST graphs did not differ between patients and controls in any dataset (Supplementary Figure S2, Tables S1, S4). Because Studies 5a and 5b share controls, primary equivalence inference anchored on the shared-control-free seven-contrast family (k = 7; Supplementary Table S10b). Under correlation-corrected random-effects equivalence testing, `GCN-OMST` (mean AUC 0.692) showed pooled statistical equivalence within ±0.02 AUC to both edge-matched random graphs (0.694, Holm p = 0.0072) and fully connected graphs (0.695, Holm p = 0.0072), matching inclusive k = 8 findings (0.705). Pooled equivalence within ±0.02 AUC held after excluding batch-confounded Study 2 (`GCN-OMST` 0.684 vs. `GCN-Random`\\* 0.687 and `GCN-Full` 0.685; Holm p = 0.0104 and 0.0070; 7/7 contrasts within ±0.02), and when dropping both Study 5b and Study 2 (k = 6: 0.665 vs. 0.667 and 0.667; Holm p = 0.0185; 6/6 contrasts within ±0.02). Weighted phase-lag graphs missed ±0.02 equivalence in k = 7 (Holm p = 0.0738) and cleared it only in inclusive k = 8 (p = 0.0370). Removing all edges (`GCN-Identity`) increased cross-cohort heterogeneity (I² = 78.8%) and stayed inconclusive.

To rule out the possibility that fixed hyperparameters or 76-feature compression held back neural architectures, I evaluated inner-tuned `GCN-OMST` and end-to-end `ShallowSpecCNN` across the eight non-composite contrasts (Table 3; Supplementary Table S7c). Across these contrasts on average, neither tuned `GCN-OMST` (0.708; paired t p = 0.556 vs. `Linear SVM`) nor `ShallowSpecCNN` (0.709; p = 0.556) surpassed tuned linear classifiers (mean AUC 0.721) or random forests (0.720), though single-cohort leaders varied (`ShallowSpecCNN` led Studies 4 and 5a). Strikingly, a zero-parameter heuristic (frontal theta minus posterior alpha) achieved raw AUCs of 0.863 to 0.878 on the dementia contrasts, above every neural and classical model (Supplementary Table S24B). Across sample-size learning curves (25% to 100% of training data), accuracy rose in Studies 3 and 7 while plateauing after 50% in Study 1, and `GCN-OMST` tracked edge-matched random graphs within 0.011 AUC on average across fractions (≤ 0.017 in every cohort). This indicates that the topological null is not an under-tuning artifact. Rankings held after participant averaging, 18-channel referencing, and aligned permutation tests (Supplementary Figure S6, Tables S10c, S28).

Auditing matrix geometry and cross-validation splits clarified why classification behaved this way (Fig. 3b–c). Because PLI is a pairwise phase statistic rather than an inner-product kernel, 11.70% of symmetrized $I_{{19}} + \\mathrm{{PLI}}$ matrices (79 of 675) were indefinite and could not enter Riemannian tangent spaces directly. Both Euclidean and conditioned PLI features stayed near AUC 0.60 (Supplementary Table S21). In contrast, naturally positive-definite spatial covariance matrices matched tabular models on average under Log-Euclidean mapping (0.724) and strict fold-wise AIRM whitening (0.718 for random forest; Wilcoxon p ≥ 0.46 vs. `ShallowSpecCNN` and tuned `GCN-OMST`). Global whitening introduced a negligible +0.0043 optimism bias in random forests and under 0.0006 in linear models (Supplementary Table S21C). Finally, splitting repeated visits across folds shifted validation AUC in both directions by label concordance, lowering accuracy by 0.052 to 0.094 across models in sleep deprivation while inflating it by 0.036 to 0.080 in Study 4 and 0.023 to 0.051 in Study 6c, where `GCN-OMST` intervals spanned zero (Supplementary Table S18).

{t3}

![Fig. 3](Figure_3.png){{width=6.5in}}
**Fig. 3** Architectural equivalence, session-mixing leakage, and matrix definiteness across 19-channel EEG benchmarks showing **(a)** 10×5 participant-grouped ROC-AUC (mean ± SD) across the k = 8 inclusive non-composite set including inner-tuned `GCN-OMST-Tuned`, compact `ShallowSpecCNN`, and fold-wise AIRM Fréchet `Spatial Cov RF` (`GCN-Random*` denotes the session edge-count-matched Erdős–Rényi random graph baseline), **(b)** 10×5 ΔAUC (95% CI) under session mixing relative to strict participant grouping, and **(c)** cohort percentages of indefinite symmetrized $I_{{19}} + \\mathrm{{PLI}}$ matrices ({int(pli_s['n_indefinite_raw'])}/{int(pli_s['n_sessions'])} = {pli_s['pct_indefinite_raw']:.2f}%)

### 3.3 Cross-Cohort Transfer and Clinical Severity Prediction
Finally, I evaluated gain stability and calibration-assisted generalization across all 20 independent cohort pairs without retraining (Table 4, Fig. 4a). Scaling raw voltages over four orders of magnitude left `specparam` slopes and residuals unchanged (Supplementary Figure S3, Table S2). Note that scale invariance is shared by every scale-canceling feature, including relative band power and masked regression residuals. Raw log power, by contrast, suffered large probability drift under uniform fivefold gain (0.289) and lost rank accuracy under mixed scaling (0.644 to 0.585; Supplementary Table S19). Under disjoint target-control standardization, models transferred moderately between independent Parkinson's centers (up to AUC 0.75 for tuned LR) and asymmetrically across conditions with elevated frontal theta (0.67 to 0.80 from sleep deprivation or Parkinson's disease into dementia and sleep deprivation into Parkinson's disease, versus 0.55 to 0.68 in the reverse directions; Supplementary Tables S15, S16). Between Study 2 and non-affective cohorts, transfer fell near or below chance (0.18 to 0.55 in 27 of 30 evaluations, reaching 0.60 to 0.67 only for isolated-node and tree baselines from dementia). By contrast, affective transfer between Study 3 and Study 2 reached 0.80 to 0.89 from Study 3 to Study 2 and 0.59 to 0.71 in reverse, which may reflect shared negative theta polarity amplified by Study 2's batch-mixed control pool rather than confirmed disease concordance (Study 2 EO sensitivity in Supplementary Table S12).

To test whether group-level separation translates into tracking symptom severity inside patient populations, I audited out-of-fold clinical regressions with four-model max-statistic permutations (Table 5, Fig. 4b–c; Supplementary Table S14). Across all 88 dementia participants, including healthy controls pinned at maximum MMSE, support-vector regression predicted cognitive scores well (r = +0.431, p = 0.0200, OOF R² = +0.176). Once healthy controls were excluded, however, prediction inside the 59 patients collapsed completely, with every model yielding negative out-of-fold variance (−0.110 to −0.047; best ridge p = 0.854). In Iowa Parkinson's disease, cognitive associations attenuated from r = +0.362 (OOF R² = +0.065) across all 149 participants to r = +0.293 (OOF R² = +0.035) across the 100 patients, leaving an unadjusted max-statistic p = 0.0410 that did not survive Holm correction across the three exploratory endpoints (Holm p = 0.1229). Motor UPDRS-III regressions inside patients yielded r = +0.242 with negative out-of-fold variance (R² = −0.035, p = 0.0849). Across all 12 patient-only models, explained variance never exceeded 3.5% (10 of 12 negative), showing that pooled severity correlations overestimate within-patient clinical tracking whenever controls anchor score extremes.

{t4}

{t5}

![Fig. 4](Figure_4.png){{width=6.5in}}
**Fig. 4** Cross-disorder external generalization and clinical severity limits showing **(a)** `Split-Target-HC` cross-disorder `Random Forest` ROC-AUC (diagonal cells show 10×5 within-cohort baselines; `Outpt. MDD*` marks batch-confounded Study 2), **(b)** dementia `Split-0` MMSE out-of-fold predictions (`Random Forest`: r = {dem_all_rf['split0_r']:.3f} all [N = 88] vs. r = {dem_pt_rf['split0_r']:.3f} [OOF R² = {dem_pt_rf['r2_mean']:.3f}] patients only [N = 59]), and **(c)** 10×5 out-of-fold severity correlations (mean ± SD) annotated with four-model max-statistic two-sided permutation p-values (p_max)

---

## 4. Discussion

### 4.1 Principal Findings
Evaluating seven public EEG cohorts harmonized to 19 channels within one executable benchmark isolates three reproducibility bottlenecks that are routinely conflated. At the signal stage, passband-interior spectral parameterization reduces both masked-regression distortion and edge-attenuation artifacts. Raw archive forensics further show that an apparent diagnostic signature can disappear once acquisition-date batch effects are removed. At the modeling stage, in typical small clinical cohorts (N = 31 to 149), sensor-graph topology and neural complexity do not surpass edge-matched random graphs, regularized linear classifiers, or Riemannian spatial covariance baselines on average. At the translational stage, calibration-assisted transfer is asymmetric across spectral phenotypes, and patient-only severity prediction collapses in dementia while attenuating below corrected significance in Parkinson's disease. Taken together, these results point to one principle: effects attributed to neurophysiology or model sophistication often stem from estimator boundaries, archive provenance, or validation design.

### 4.2 Spectral Estimation and Archive Provenance
Recent methodological guides showed how software filter skirts and frequency-masked regressions bias synthetic spectral fits (Donoghue et al., 2022; Gerster et al., 2022). Extending that framework to archived clinical EDF files reveals a less visible hazard. Batch-specific spectral attenuation and line-noise contamination can leave file headers identical across batches. In the widely reused outpatient depression archive of Mumtaz et al. (2017), almost all patients and controls were recorded in separate time windows. Batch-specific broadband slope and high-frequency roll-off alone can then drive high classification accuracy. This offers a simple explanation for why deep learning pipelines trained on this archive often report near-perfect single-site accuracy (Mahato & Paul, 2020; Saeedi et al., 2021) yet fail externally. High-capacity models may therefore learn covert recording-batch signatures instead of depression neurophysiology.

Naming these date strata does not diminish the value of open clinical archives. It clarifies how secondary studies must analyze them. Two boundaries follow. First, only four controls share the patient acquisition window, so diagnosis and batch cannot be separated statistically. The defensible conclusion is confounding, not simple collinearity. Second, the attenuation appears only in the exported signal, so its physical source (amplifier stage, anti-aliasing hardware, or export pipeline) cannot be identified retrospectively. The undergraduate screening cohort differs from the outpatient cohort in the same way, because a questionnaire cutoff is not a clinical diagnosis. Analogue and clinical depression cohorts should therefore not be pooled (Knott et al., 2001; Olbrich & Arns, 2013; Newson & Thiagarajan, 2019). By contrast, once archive artifacts and fit-window boundaries are controlled, frontal periodic theta keeps a positive direction across exploratory neurodegenerative subgroups. Posterior alpha slowing is less consistent across sites (Stoffers et al., 2007; Cavanagh et al., 2018; Anjum et al., 2024). Overall case-control pooling spanned zero because depression screening shifted negatively, and neurodegenerative pooling remained sensitive to cohort selection, so subgroup estimates should be read as exploratory support rather than settled effect sizes.

### 4.3 Neurophysiological Interpretation
A convergent spectral direction is not evidence of a shared mechanism. Frontal periodic theta increases during acute sleep deprivation, in Parkinson's disease, and in dementia, yet different physiology underlies each shift. Sleep loss reflects rising homeostatic pressure and altered alerting. Parkinson's disease involves reorganized oscillatory coupling in a degenerating motor system. Dementia slowing accompanies broad loss of cortical processing efficiency. Calling this convergence a shared spectral phenotype, and not a single transdiagnostic biomarker, keeps the claim within what scalp resting-state EEG can support.

The same restraint applies to aperiodic and connectivity measures. Computational work links the aperiodic exponent to excitation–inhibition balance (Voytek et al., 2015; Gao et al., 2017). Here, however, the exponent is a descriptive summary of spectral shape, estimated in the same fit as the periodic peaks. It is not a direct assay of cortical excitation–inhibition ratio, and none of these archives contains an independent measurement of it. Likewise, the phase-lag index suppresses zero-lag volume conduction (Stam et al., 2007) but does not remove common-reference leakage or electrode noise. Sensor-level PLI is therefore not source-space connectivity, and OMST pruning is a data-driven cost threshold on a coarse sensor graph, not an anatomical network. Finally, gain invariance holds analytically for spectral parameters because multiplicative scaling is absorbed into the aperiodic offset. It is shared by every scale-canceling feature, including relative band power, so it is not an advantage of one classifier. Site-specific noise floors, electrode impedance, and reference montages remain outside that invariance.

### 4.4 Graph Topology, Matrix Geometry, and Model Complexity
Why did neither OMST graph pruning nor neural architectures outperform simpler baselines? Four constraints act together. First, 19 scalp electrodes form a coarse spatial grid whose pruned edges cannot encode fine-grained disease circuitry. An edge-matched random graph therefore carries comparable information. Second, 31 to 149 participants tightly limit the variance that a high-capacity model can estimate (Varoquaux, 2018). The learning curves still rise, so sample size is limiting. Yet OMST and random graphs follow nearly identical curves at every training fraction. The topological null therefore holds across sample sizes inside this regime. Third, acquisition differences across seven archives add variance that no architecture can absorb without target-domain supervision. Fourth, tuned graph networks and compact spectral CNNs agree with each other. This suggests that the ceiling lies in the data regime and not in feature compression or hyperparameter choice.

Under these conditions, regularized linear models and Riemannian spatial covariances stay competitive on average because their inductive bias matches a low-dimensional 19-channel problem. Even a zero-parameter theta-minus-alpha heuristic matched or exceeded the deep models on dementia contrasts. The negative topological result is scoped to its tested regime. It does not show that graph pruning or deep architectures lack value in high-density arrays, source-space connectomes, or archives with thousands of participants. It shows only that topology adds no average accuracy beyond edge density in routine 19-channel samples.

The geometry audit sharpens this boundary. PLI is a nonlinear pairwise phase statistic and not an inner-product kernel, so indefinite I_19 + PLI matrices are mathematically expected. They warn against unconditioned manifold use. They do not by themselves explain the AUC gap of roughly 0.11 to 0.13 between PLI features and spatial covariances. That gap more likely reflects the broadband amplitude and cross-channel covariance information that covariances carry and PLI discards. Spatial covariances generalize well when congruence whitening stays inside each training fold (Barachant et al., 2013; Congedo et al., 2017). Session-mixing ablations add that leakage is not always optimistic. Depending on whether repeated visits carry identical or opposing labels, failing to group folds by participant can inflate or deflate apparent accuracy (Saeb et al., 2017; Brookshire et al., 2024).

### 4.5 Calibration-Assisted Transfer and the Clinical Severity Floor
External transfer in this benchmark tests calibration-assisted, not zero-shot, generalization. Standardization parameters came from held-out target-site controls, and no patient label entered training. These results therefore bound what unsupervised site re-centering can achieve (Rutherford et al., 2022). Calibration transferred best between Parkinson's centers and asymmetrically from acute sleep deprivation or Parkinson's disease into dementia, while slipping toward 0.55 to 0.68 in the reverse cross-disorder directions and failing when batch confounding intervened. The high Study 3 to Study 2 values may reflect artificial alignment across Study 2's batch-mixed control pool rather than confirmed disease concordance, especially because Study 2 eyes-open recordings come from overlapping individuals and are not independent. Estimating parameters from small control halves also trades classification accuracy against probability calibration.

The severity analyses mark a firmer boundary. Strong correlations in combined dementia samples were driven largely by controls clustered at ceiling, collapsing to negative out-of-fold variance once controls were excluded. In Iowa Parkinson's disease, cognitive MoCA correlations attenuated modestly inside patients and did not survive exploratory Holm correction, while motor UPDRS-III showed negative out-of-fold explained variance. Positive correlation alongside negative out-of-fold R² reflects prediction shrinkage and scale miscalibration, alongside limited statistical power for 76 predictors in 59 to 100 patients. Telling patients from controls and tracking continuous severity within a clinical group are distinct statistical problems. Reporting pooled case-control correlations without patient-only out-of-fold validation risks overstating within-patient clinical tracking. The three-endpoint family used for multiple-comparison correction was specified after primary inspection, so corrected values are exploratory.

### 4.6 Limitations and Future Directions
Five boundaries qualify these conclusions. First, harmonizing higher-density and native archives to the shared 19-channel montage restricts spatial resolution and rules out source-space localization. Second, every dataset is resting-state, so task-evoked dynamics are untested. Third, hardware, online references, and usable recording durations differ across centers; in particular, isolating the initial pure eyes-open block in Study 6 left roughly 41 s (about 10 clean epochs) per session, increasing variance for phase-lag and covariance estimation. Fourth, modest cohort sizes and a small number of cohorts limit both model capacity and the precision of heterogeneity estimates (von Hippel, 2015). Fifth, Study 2 lacks individual ages, and the primary spectral fits used a release-candidate build of `specparam`, although all fitted spectra were verified against stable `fooof`. Future benchmarks should combine prospective multi-site protocols and preregistered participant splits with high-density source-space data and longitudinal within-patient severity modeling. Archives should also release acquisition metadata, including recording dates, filter chains, and amplifier settings, as a standard condition of reuse.

---

## 5. Conclusions

Auditing seven public resting-state EEG archives, harmonized to 19 channels, within one reproducible pipeline shows how methodological controls reshape both neurophysiological and machine-learning conclusions. Passband-interior spectral parameterization reduces boundary distortion while raw archive forensics expose batch confounding behind apparent depression effects, isolating an exploratory neurodegenerative frontal theta phenotype. In routine small clinical cohorts, graph topology shows pooled statistical equivalence to random and dense graphs, and neural complexity does not surpass regularized linear or fold-wise Riemannian spatial covariance baselines on average. Finally, indefinite connectivity matrices, bidirectional session-mixing leakage, and the collapse or attenuation of within-patient severity prediction define concrete guardrails that quantitative EEG benchmarks should meet before claiming translational readiness.

---

## Information Sharing Statement

All seven datasets remain permanently accessible under their original repository DOIs and licenses: **Study 1** (`ds004902`, CC0: https://doi.org/10.18112/openneuro.ds004902.v1.1.0; Xiang et al., 2024); **Study 2** (`4244171`, CC BY 4.0: https://doi.org/10.6084/m9.figshare.4244171.v5; Mumtaz et al., 2017); **Study 3** (`ds003478`, CC0: https://doi.org/10.18112/openneuro.ds003478.v1.1.0; Cavanagh et al., 2019); **Study 4** (`ds002778`, CC0: https://doi.org/10.18112/openneuro.ds002778.v1.0.5; Rockhill et al., 2020); **Study 5** (`ds004504`, CC0: https://doi.org/10.18112/openneuro.ds004504.v1.0.6; Miltiadous et al., 2023); **Study 6** (`ds003490`, CC0: https://doi.org/10.18112/openneuro.ds003490.v1.1.0; Cavanagh et al., 2018); and **Study 7** (`ds004584`, CC0: https://doi.org/10.18112/openneuro.ds004584.v1.0.0; Singh et al., 2023). The complete analysis and manuscript-build code, citation metadata, pinned dependency set, derived session-feature table, participant-grouped fold partitions, and out-of-fold predictions are archived publicly at `{GITHUB_URL}` (MIT Licence for code, CC BY 4.0 for derived tables, with per-source licence terms recorded inside the archive), with full supplementary tables and figures embedded directly in `Online Resource 1`. All analyses were implemented in Python 3.13.7 with PyTorch, MNE-Python, specparam, scikit-learn, SciPy, and statsmodels, with figures rendered using Matplotlib and Seaborn. The exact pinned package versions are listed in Online Resource 1, Supplementary Table S9.

---

## Statements and Declarations

### Data and Code Availability
All public EEG datasets, open-source Python code, and derived benchmark tables are publicly available as detailed in the Information Sharing Statement.

### Funding
This research received no specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

### Competing Interests
The author declares no financial or non-financial competing interests.

### Artificial Intelligence (AI) Disclosure
During the preparation of this work, the author used large language model assistants to draft modular analysis scripts, structure summary tables, and refine manuscript phrasing. All code, data hashes, validation splits, statistical outputs, and scientific interpretations were independently verified by the author, who takes full responsibility for the final manuscript.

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
- **Table S9:** Verified Computational Environment (`requirements_lock.txt`) and Open Repository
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
- **Table S22:** Random-Effects Frontal Theta Meta-Analysis Across Neurodegenerative Subgroups (`k = 4` PD/Dementia; `k = 3` Eyes-Open PD), Overall Sets (`K = 6` & `K = 5` Omit Study 2), and Leave-One-Out Suite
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

### S1.4 `NormativeGCN` Architecture and Repeated Cross-Validation TOST Equations
Pure-PyTorch `NormativeGCN` (`src/harmonizer_and_graph.py`) processes $N_{{\\mathrm{{ch}}}} \\times 4$ z-scored features and $N_{{\\mathrm{{ch}}}} \\times N_{{\\mathrm{{ch}}}}$ adjacency ($A + I$, evaluated both as binary `GCN_OMST` and PLI-weighted $A_{{\\mathrm{{bin}}}} \\odot \\mathrm{{PLI}}$), applying `4→32→32` symmetric-normalized graph convolutions (`hidden_dim = 32`, Dropout 0.25), concatenated mean+max pooling (64-D), and `64→32→2` MLP classification totaling 3,362 parameters (Adam `lr=0.005`, `wd=1e-4`, 50 fixed epochs).

For per-contrast model comparisons across $R = 10$ repeats of 5-fold stratified participant-grouped CV ($n_{{\\mathrm{{te}}}} / n_{{\\mathrm{{tr}}}} = 1/4 = 0.25$), the Nadeau & Bengio (2003) corrected standard error of the paired repeat-level AUC differences $d_r = \\mathrm{{AUC}}_{{\\mathrm{{OMST}},r}} - \\mathrm{{AUC}}_{{\\mathrm{{comp}},r}}$ with repeat sample SD $s_{{\\Delta}}$ is:

$$\\mathrm{{SE}}_{{\\mathrm{{NB}}}} = s_{{\\Delta}} \\sqrt{{\\frac{{1}}{{R}} + \\frac{{n_{{\\mathrm{{te}}}}}}{{n_{{\\mathrm{{tr}}}}}}}}, \\quad \\mathrm{{df}} = R - 1 = 9$$

Across $k$ contrasts with per-contrast variances $v_i = \\mathrm{{SE}}_{{\\mathrm{{NB}},i}}^2$, DerSimonian & Laird (1986) random-effects heterogeneity $\\tau^2 = \\max(0, (Q - (k - 1)) / C)$ yields pooled mean difference $\\mu_{{\\mathrm{{RE}}}} = \\sum w_{{\\mathrm{{re}},i}} d_i / \\sum w_{{\\mathrm{{re}},i}}$ where $w_{{\\mathrm{{re}},i}} = 1 / (v_i + \\tau^2)$, $\\mathrm{{SE}}_{{\\mathrm{{RE,DL}}}} = (\\sum w_{{\\mathrm{{re}},i}})^{{-1/2}}$, and Hartung–Knapp variance inflation $\\mathrm{{SE}}_{{\\mathrm{{HK}}}} = \\mathrm{{SE}}_{{\\mathrm{{RE,DL}}}} \\sqrt{{\\max\\left(1, \\frac{{\\sum w_{{\\mathrm{{re}},i}}(d_i - \\mu_{{\\mathrm{{RE}}}})^2}}{{k - 1}}\\right)}}$. Two one-sided equivalence tests at margin $\\delta \\in \\{{0.02, 0.04\\}}$ evaluate:

$$p_{{\\mathrm{{TOST}}}} = \\max\\left(1 - F_{{t,k-1}}\\left(\\frac{{\\mu_{{\\mathrm{{RE}}}} + \\delta}}{{\\mathrm{{SE}}_{{\\mathrm{{HK}}}}}}\\right), \\; F_{{t,k-1}}\\left(\\frac{{\\mu_{{\\mathrm{{RE}}}} - \\delta}}{{\\mathrm{{SE}}_{{\\mathrm{{HK}}}}}}\\right)\\right)$$

with Holm step-down correction applied across the four graph topology comparisons.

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
**Fig. S5** Seven-cohort participant accounting distinguishing primary analysis participants (`N = 564` across `675` primary sessions), additional unique participants appearing only in the secondary Study 2b eyes-open sensitivity cohort (`n = 5`), and total unique individuals across primary and secondary analyses (`N = 569` across `733` recordings), alongside Study 2 `181`-EDF auditing (`6` nominal participants lacked an EC EDF on disk, `2` EC and `2` EO duplicate pairs removed `737 → 733`, `53` EC–EO overlap + `5` EO-only = `61` unique Study 2 individuals, `2` `H S15` ID-prefixed EO skipped, and `61` excluded TASK files), Study 6 pure-EO isolation, and Study 7 `18`-channel sensitivity flow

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
| Study 2 | Outpatient MDD (`Figshare 4244171`) | Primary EC: 56 / 56; Secondary EO: 58 / 58 (`53` EC-overlap + `5` EO-only = `61` uniq Study 2) | 29 MDD vs. 27 HC EC (31 vs. 27 EO) | MDD 40.3 ± 12.9; HC 38.2 ± 15.6 (cohort summary) | 37.9% | 19-ch clinical linked-ear (`-LE`) system | 256 → 250 Hz | DSM-IV MDD; 6 nominal lacked EC EDF on disk; 2 SHA-256 dup pairs (-2 EC, -2 EO; `737→733`) + 3 batch regimes |
| Study 3 | Univ. Depression (`ds003478`) | 119 / 119 | BDI ≥ 14 (44) vs. ≤ 7 (75) | 19.4 ± 2.0 (N=118) | 60.5% | BioSemi ActiveTwo (64 Ch) | 500 → 250 Hz | EO screening; SCID (11 curr, 11 past MDD, 8 non-MDD, 14 unint.) |
| Study 4 | UCSD PD (`ds002778`) | 31 / 46 | PD (15 ON + 15 OFF) vs. HC (16) | PD 63.2 ± 8.1; HC 63.5 ± 9.6 | 54.8% | BioSemi ActiveTwo (32 Ch) | 512 → 250 Hz | EO fixation; counterbalanced ON vs. ≥ 12 h OFF |
| Study 5 | AHEPA Dementia (`ds004504`) | 88 / 88 | AD (36), FTD (23), HC (29) | AD 72.8 ± 7.9; FTD 68.2 ± 7.3; HC 70.1 ± 6.8 | 55.7% | Nihon Kohden (19 Ch) | 500 → 250 Hz | EC; MMSE (AD 17.8 ± 4.5, FTD 22.2 ± 4.8, HC 30.0) |
| Study 6 | UNM PD (`ds003490`) | 50 / 75 | PD (25 ON + 25 OFF EO) vs. HC (25 EO) | PD 67.4 ± 8.7; HC 69.1 ± 8.2 | 42.0% | BrainVision (64 Ch) | 500 → 250 Hz | Pure 60s EO rest (+74 pure EC sens); ≥ 15 h washout |
| Study 7 | Iowa PD (`ds004584`) | 149 / 149 | PD (100 ON) vs. HC (49) | PD 68.5 ± 8.1; HC 70.9 ± 7.6 | 42.3% | BrainVision (64 Ch, Pz ref) | 500 → 250 Hz | EO (PD ON med); MoCA (25.1 ± 3.6) & UPDRS-III (12.5 ± 7.1) |

*Note (Table S3).* Primary analysis participants totaled `N = 564` across `675` primary sessions. Adding the five unique individuals appearing only in the secondary Study 2b eyes-open cohort (`58` unique EO participants, of whom `53` overlapped with the `56` primary EC participants, yielding `61` unique Study 2 individuals) gave `N = 569` total unique individuals across all `733` recordings (`Supplementary Figure S5`).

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
| `GBDT` | Flattened 76-D | Fixed hyperparameters: 100 iterations, `max_depth=4`, `min_samples_leaf=20` (no inner tuning; yields constant `0.475` in Study 4 where `n_train ≈ 37`; lowering `min_samples_leaf=5` gives `0.627 ± 0.058` in Study 4 and `k = 8` mean `0.672`, still below `Linear SVM 0.721`; `k = 7` excl. Study 4 mean `0.679`) | `HistGradientBoostingClassifier` |
| `Single_Theta` / `Single_Chi` | 1-D θ / χ | Default L2 (`C=1.0`) | `LogisticRegression` |

### Table S7c. Hyperparameter Sensitivity, Inner-Tuned `GCN-OMST-Tuned`, Compact `ShallowSpecCNN`, and Sample-Size Learning Curves
#### Panel A (Table S7cA). Fixed-vs-Varied `NormativeGCN` Hyperparameter Sweep Across Five Cohorts (Split-0)
| Hyperparameter Configuration | Study 2 MDD | Study 3 Dep. | Study 4 UCSD | Study 6a UNM | Study 7 Iowa | 5-Cohort Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |""")
    hp_piv = hparam.pivot(index="config_label", columns="cohort", values="auc")
    hp_cols = list(hp_piv.columns)
    for cfg in hparam["config_label"].drop_duplicates():
        row_vals = [float(hp_piv.loc[cfg, c]) for c in hp_cols]
        parts.append(f"| {cfg} | " + " | ".join(f"{v:.3f}" for v in row_vals) + f" | {np.mean(row_vals):.3f} |")

    parts.append("")
    parts.append("#### Panel B (Table S7cB). True 10×5 `k = 8` Extensions: Inner-Tuned `GCN-OMST-Tuned`, Compact `ShallowSpecCNN` (`1,770` Params), and Fold-Wise `AIRM` RF")
    parts.append("| Non-Nested Contrast | `GCN-OMST` | `GCN-OMST-Tuned` | `GCN-Rand*` | `ShallowSpecCNN` | `Linear SVM` | `RandomForest` | `Foldwise AIRM RF` |")
    parts.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    vdp = v7_deep.pivot(index="cohort", columns="model", values="mean_auc")
    vdp_mods = ["GCN_OMST", "GCN_OMST_Tuned", "GCN_Random_EdgeMatched", "ShallowSpecCNN", "Linear_SVM", "RandomForest", "Foldwise_AIRM_RF"]
    for cname in v7_deep["cohort"].drop_duplicates():
        vals = [float(vdp.loc[cname, m]) for m in vdp_mods]
        parts.append(f"| {cname} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    parts.append(f"| **Mean (`k = 8` Non-Nested)** | " + " | ".join(f"**{float(vdp[m].mean()):.3f}**" for m in vdp_mods) + " |")
    parts.append("")
    parts.append("*Note (Panel B):* `GCN-OMST` uses the fixed 3,362-parameter specification (`lr=0.005`, `hidden_dim=32`, `dropout=0.25`, 50 epochs); `GCN-OMST-Tuned` performs inner 3-fold CV over `lr in {0.002, 0.005, 0.01}`, `hidden_dim in {16, 32}`, and `dropout in {0.1, 0.25}` (`Section 2.3`; `k=8` mean `0.708` vs. `Linear SVM` `0.721`, paired `p = 0.5562`, Wilcoxon `p = 0.7422`); `ShallowSpecCNN` uses 1,770 trainable parameters (`lr=0.003`; `k=8` mean `0.709`, `p = 0.5563`, Wilcoxon `p = 0.4609`); `Foldwise AIRM RF` computes Riemannian Fréchet mean whitening strictly within training folds (`k=8` mean `0.718`, Wilcoxon `p >= 0.4609` vs. neural extensions; `Log-Euclidean RF` `0.724`).")

    parts.append("")
    parts.append("#### Panel C (Table S7cC). Sample-Size Learning Curves (`5×5` Participant-Grouped CV Across `25%–100%` Training-Fold Fractions; ±SD Across 5 Repeats)")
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
### Table S9. Verified Computational Environment, Versioning, and Layered Open Licensing
| Package / Artifact | Version / Path | License / Role |
| :--- | :---: | :--- |
| Python / PyTorch | 3.13.7 / 2.8.0 | Core execution, `NormativeGCN`, & `ShallowSpecCNN` (`MIT` scripts) |
| MNE-Python / `specparam` | 1.12.1 / 2.0.0rc7 | Preprocessing & spectral fits (`https://github.com/fooof-tools/fooof`, docs `https://fooof-tools.github.io/fooof/`; verified across all 13,927 spectra vs. `fooof 1.1.1`) |
| `scikit-learn` / `scipy` / `statsmodels` | 1.7.2 / 1.16.2 / 0.14.6 | Nested CV, Nadeau–Bengio variance, Wilcoxon, `TOST`, ANCOVA, Holm/BH corrections |
| Source Code (`src/`, `scripts/`) | GitHub `{GITHUB_URL}` (end-to-end remediation & build scripts) | **MIT License** (`requirements_lock.txt` pinned) |
| Derived Benchmark Archive (`release_artifacts/`) | `derived_session_features_733.csv`, `cv_fold_indices_split0.csv`, `oof_predictions_split0.csv` | **CC BY 4.0** (unique `record_uid` + `session` keys; embedded `Online Resource 1` tables) |

### Table S10. Split-0 and 10×5 Within-Cohort Benchmark Across All 13 Models
| Cohort Contrast | Model | N | 10×5 Mean AUC (±SD) | Split-0 ROC-AUC [95% CI] | Balanced Acc | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |""")
    n_map_s10 = {**dict(zip(lofo["cohort"], lofo["n_samples"])), "Study 2b: Mumtaz MDD (Eyes Open)": 58}
    for _, r in cls0.iterrows():
        parts.append(f"| {r['cohort']} | `{r['model']}` | {int(n_map_s10[r['cohort']])} | {r['mean_auc_10x5']:.3f} (±{r['sd_auc_10x5']:.3f}) | {r['auc']:.3f} [{r['ci_lower']:.3f}, {r['ci_upper']:.3f}] | {100.0 * r['balanced_accuracy']:.1f}% | {100.0 * r['accuracy']:.1f}% |")
    parts.append("")
    parts.append("*Note (Table S10).* Column `N` denotes analyzed sessions (`Study 1`: `N = 142` paired sessions from `n = 71` participants; `Study 4`: `N = 46` sessions from `n = 31` participants; `Study 6c`: `N = 75` sessions from `n = 50` participants; all single-session contrasts have `n = N`), with participant-grouped splitting keeping all sessions from the same individual in the same fold.")

    parts.append("""
### Table S10b. Shared-Control Dependency, Per-Contrast `Nadeau & Bengio` + Random-Effects `TOST`, and Excl-Study-2 Macro-AUCs
#### Panel A (Table S10bA). Uncorrected Across-Contrast Paired `TOST` Reference (v6 Benchmark Comparison)
| Evaluation Scope | Comparator Model | Diff [90% Equivalence CI] | TOST ±0.02 p | Holm p (GNN 4) | TOST ±0.03 p | Holm ±0.03 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in tost_v6[tost_v6["is_gnn_family"]].iterrows():
        parts.append(
            f"| {r['scope']} (k={int(r['k_benchmarks'])}) | `{r['comparator_model']}` | "
            f"{r['mean_diff_auc']:+.4f} [{r['ci90_diff_lo']:+.4f}, {r['ci90_diff_hi']:+.4f}] | "
            f"{r['tost_p_002']:.4f} | {r['tost02_holm_gnn4']:.4f} | {r['tost_p_003']:.4f} | {r['tost03_holm_gnn4']:.4f} |"
        )
    parts.append("")
    parts.append("#### Panel B (Table S10bB). Cross-Benchmark Macro-AUC Sensitivity Across Benchmark Scopes (`k=8`, `Participant-Level`, `Excl. Study 2`, `Drop 5b/5a`)")
    parts.append("| Benchmark Scope | k | `GCN_OMST` | `GCN_WPLI` | `GCN_Rand` | `GCN_Full` | `Tuned_LR` | `Linear_SVM` | `RandomForest` | `SpatialCov_RF` |")
    parts.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in macro_v6.iterrows():
        parts.append(f"| {r['scope']} | {int(r['k_contrasts'])} | {r['GCN_OMST']:.3f} | {r['GCN_Weighted_PLI']:.3f} | {r['GCN_Random_EdgeMatched']:.3f} | {r['GCN_Full']:.3f} | {r['Tuned_LogisticRegression']:.3f} | {r['Linear_SVM']:.3f} | {r['RandomForest']:.3f} | {r['SpatialCov_RF']:.3f} |")

    parts.append("")
    parts.append("#### Panel C (Table S10bC). Primary `Nadeau & Bengio (2003)` Variance + `DerSimonian & Laird (1986)` Random-Effects `TOST` Pooling (`GCN_OMST` vs. Topology Comparators)")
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
    parts.append("*Note (Table S10b).* In the inclusive `k = 8` non-composite set, post-hoc averaging of per-cohort row maxima yields `0.743`, whereas consistent single-model column means top out at `Linear SVM` (`0.721`; `Identity Log-Euclidean RF` = `0.724` in Table S21). In the primary shared-control-free `k = 7` family (`GCN-OMST` = `0.692`), both `GCN-Rand*` (`0.694`, Holm `p = 0.0072`) and `GCN-Full` (`0.695`, Holm `p = 0.0072`) pass pooled `±0.02` equivalence (`7/7` contrasts `≤ ±0.02`), whereas `GCN-WPLI` (`0.685`, Holm `p = 0.0738`, `6/7 ≤ ±0.02`) meets `±0.02` only in inclusive `k = 8` (Holm `p = 0.0370`, `6/8 ≤ ±0.02`), and `GCN-Identity` (`I² = 78.8%` in `k = 7`, `79.6%` in `k = 8`) stays inconclusive at `±0.02` and clears `±0.04` only in `k = 8` (Holm `p = 0.0235`; `k = 7` `p = 0.0549`). Excluding batch-confounded `Study 2` (`k = 7 Excl. Study 2`: `GCN-OMST` = `0.684`) preserves pooled `±0.02` equivalence for both `GCN-Rand*` (`0.687`, `Δ_RE = -0.0037`, Holm `p = 0.0104`, `7/7 ≤ ±0.02`) and `GCN-Full` (`0.685`, `Δ_RE = -0.0041`, Holm `p = 0.0070`, `7/7 ≤ ±0.02`), while `GCN-WPLI` (`0.682`, `Δ_RE = +0.0083`) yields Holm `p = 0.1067` at `±0.02` and `p = 0.0021` at `±0.04`. Simultaneously dropping both shared-control `Study 5b` and `Study 2` (`k = 6 Drop 5b & Excl. Study 2`: `GCN-OMST` = `0.665`) also maintains pooled `±0.02` HKSJ equivalence (`6/6 ≤ ±0.02`) for both `GCN-Rand*` (`0.667`, `Δ_RE = -0.0026`, Holm `p = 0.0185`) and `GCN-Full` (`0.667`, `Δ_RE = -0.0052`, Holm `p = 0.0185`).")
    parts.append("")
    parts.append("#### Panel D (Table S10bD). Per-Contrast `Nadeau & Bengio (2003)` Breakdown for `GCN_OMST` vs. Isolated-Node `GCN_Identity` (`I² = 79.6%`)")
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
#### Panel A (Table S11A). Known-Ground-Truth Monte Carlo Simulation Bias Across Spectral Estimators
| Scenario | Estimator | True θ d | Est θ d (±SD) | θ d Bias | Est χ d | χ d Bias | Raw χ Bias | Median R² |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in sim_mc.iterrows():
        r2s = f"{r['median_r2']:.3f}" if pd.notnull(r["median_r2"]) else "—"
        parts.append(f"| {r['scenario']} | `{r['estimator']}` | {r['true_theta_d']:+.3f} | {r['est_theta_d_mean']:+.3f} (±{r['est_theta_d_sd']:.2f}) | {r['theta_d_bias']:+.3f} | {r['est_chi_d_mean']:+.3f} | {r['chi_d_bias']:+.3f} | {r['chi_raw_bias']:+.3f} | {r2s} |")
    parts.append("")
    parts.append("#### Panel B (Table S11B). Empirical Stratified 1,000-Bootstrap Δd Contrasts (Frontal Periodic Theta)")
    parts.append("| Cohort Contrast | Comparison (Alt vs. SP 2–30) | Alt d | SP 2–30 d | Paired Δd [95% Boot CI] | Boot p |")
    parts.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for _, r in boot_d[boot_d["marker"] == "frontal_theta_5ch"].iterrows():
        parts.append(f"| {r['cohort']} | `{r['comparison']}` | {r['d_alt']:+.3f} | {r['d_sp_2_30']:+.3f} | {r['delta_d']:+.3f} [{r['ci_lower']:+.3f}, {r['ci_upper']:+.3f}] | {fmt_p(r['boot_p'])} |")
    parts.append("")
    parts.append("*Note (Table S11B).* In Study 2, fitting into the 40 Hz band-edge attenuation shifted nominal theta (`[1, 40] Hz` `d = -0.195` vs. `[2, 30] Hz` `-1.188`; `Δd = +0.993`, `p = 0.0010`) and inverted global `χ`. In Study 3, `[7, 14] Hz`-masked OLS produced more negative theta estimates than `[2, 30] Hz` `specparam` even inside the same `[2, 30] Hz` window (`OLS [2, 30] d = -0.669` vs. `specparam -0.464`, `Δd = -0.204`, `p = 0.0020`; `OLS [1, 40] d = -0.676`, `Δd = -0.211`, `p = 0.0100`).")

    parts.append("""
### Table S12. Study 2 Secondary Recording-State Sensitivity (Unique Eyes-Open `N = 58`) and State-Matched Transfer
#### Panel A (Table S12A). Eyes-Open Secondary Benchmark (Study 2b EO: 10×5 Means and Split-0 95% CIs)
| Model | 10×5 Mean AUC (±SD) | Split-0 ROC-AUC [95% CI] | Balanced Acc | Accuracy |
| :--- | :---: | :---: | :---: | :---: |""")
    for _, r in mum_eo.iterrows():
        parts.append(f"| `{r['model']}` | {r['mean_auc_10x5']:.3f} (±{r['sd_auc_10x5']:.3f}) | {r['auc']:.3f} [{r['ci_lower']:.3f}, {r['ci_upper']:.3f}] | {100.0 * r['balanced_accuracy']:.1f}% | {100.0 * r['accuracy']:.1f}% |")
    parts.append("")
    parts.append("#### Panel B (Table S12B). Intra-Individual EC–EO Concordance (`N = 53` Unique Shared Pairs; `55` Pre-Deduplication) & `Split-Target-HC` State Transfer (Mean ± SD)")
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
    parts.append("")
    parts.append("*Note (Table S14).* `Main Table 5` selects the model with the highest `10×5 mean r` per row: `SVR RBF` for Dementia All (`10×5 r = +0.431`, `OOF R² = +0.176`, `Split-0 r = +0.393` vs. `Random Forest` `Split-0 r = +0.433`, `10×5 r = +0.408` shown in `Fig. 4b`), `Ridge Regression` for Dementia Patients Only (`10×5 r = +0.233`, `OOF R² = -0.105`), `SVR RBF` for Iowa PD MoCA All (`+0.362`, `OOF R² = +0.065`) and MoCA Patients Only (`+0.293`, `OOF R² = +0.035`), and `GBDT` for Iowa PD UPDRS-III Patients Only (`+0.242`, `OOF R² = -0.035`). Positive Pearson `r` co-occurs with negative out-of-fold `R²` when predictions preserve rank order partially while miscalibrating variance around the training mean. Inside `Study 5 Dementia Patients Only (N = 59)`, `10×5` mean OOF `R²` spans `-0.110` to `-0.047`; across all `12` patient-only models, OOF `R²` never exceeds `3.5%` (`10/12` negative), and the single nominally unadjusted `Iowa PD MoCA Patients Only SVR RBF` `Max-Stat 4M p = 0.0410` becomes `p_Holm = 0.1229` across the three exploratory clinical endpoints (`Family 12M p = 0.2238`).")

    parts.append("""
### Table S15. Tri-Center PD `Split-Target-HC` External Transfer Matrix (20 Splits, w/ Oracle Full-HC Comparison)
| Source | Target | Model | Split-HC Mean AUC (±SD) | [p05, p95] Range | Bal Acc | Oracle Full-HC AUC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |""")
    for _, r in pd_tx.iterrows():
        parts.append(f"| {r['source_cohort']} | {r['target_cohort']} | `{r['model']}` | {r['auc']:.3f} (±{r['split_hc_sd']:.3f}) | [{r['split_hc_p05']:.3f}, {r['split_hc_p95']:.3f}] | {100.0 * r['balanced_accuracy']:.1f}% | {r['oracle_full_hc_auc']:.3f} |")
    parts.append("")
    parts.append("*Note (Table S15).* Source and target PD cohorts come from independent repositories with zero participant overlap, and each of the 20 splits partitions target healthy controls into a 50% standardization half and a strictly disjoint 50% evaluation half paired with all target patients.")

    parts.append("""
### Table S16. Cross-Disorder and Affective `Split-Target-HC` Transfer Matrix
| Transfer Type | Source → Target | Model | Split-HC Mean AUC (±SD) | [p05, p95] Range | Bal Acc | Oracle Full-HC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |""")
    for _, r in td_tx[td_tx["transfer_type"] != "Within_Disorder_PD_Cross_Site"].iterrows():
        parts.append(f"| {r['transfer_type']} | {r['source_cohort']} → {r['target_cohort']} | `{r['model']}` | {r['auc']:.3f} (±{r['split_hc_sd']:.3f}) | [{r['split_hc_p05']:.3f}, {r['split_hc_p95']:.3f}] | {100.0 * r['balanced_accuracy']:.1f}% | {r['oracle_full_hc_auc']:.3f} |")
    parts.append("")
    parts.append("*Note (Table S16).* Source and target cohorts originate from independent public archives with zero participant overlap, and each calibration split holds out 50% of target healthy controls solely for feature standardization while evaluating on the remaining disjoint 50% of target controls plus all target patients.")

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
    parts.append("")
    parts.append("*Note (Table S20).* Multi-session contrasts reflect `N = 142` paired sessions from `n = 71` participants (Study 1), `N = 46` sessions from `n = 31` participants (Study 4), and `N = 75` sessions from `n = 50` participants (Study 6c), all evaluated under participant-grouped 10×5 cross-validation (participant-averaged sensitivity in Table S10c).")

    parts.append("""
### Table S21. PLI Manifold Suitability Audit (`675` Sessions), Spatial Covariance Riemannian Baselines, and Fold-Wise AIRM Fréchet-Mean Congruence Whitening Check
#### Panel A (Table S21A). Eigenvalue Spectrum of 19 × 19 Symmetrized PLI Matrices ($I_{19} + \\mathrm{PLI}$)
| Cohort | Sessions (N) | Min λ_min | Median λ_min | Indefinite (λ_min ≤ 0) | % Indefinite | After +10^-4^ *I* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in pd.concat([pli_a, d["pli_sum"]], ignore_index=True).iterrows():
        parts.append(f"| {r['cohort']} | {int(r['n_sessions'])} | {r['min_eigenvalue']:+.4f} | {r['median_min_eigenvalue']:+.4f} | {int(r['n_indefinite_raw'])}/{int(r['n_sessions'])} | {r['pct_indefinite_raw']:.2f}% | {int(r['n_indefinite_after_1e4_shift'])} still ≤ 0 |")
    parts.append("")
    parts.append("#### Panel B (Table S21B). 10×5 Euclidean PLI (171-D), SPD-Conditioned PLI Tangent, and 19 × 19 Sample Spatial Covariance Tangent (`Riemannian_Spatial_Cov_190D`)")
    parts.append("| Cohort | Classifier | Euclidean PLI 171-D | Diag-Loaded PLI SPD | Eigen-Clipped PLI SPD | `Riemannian_Spatial_Cov_190D` (±SD) |")
    parts.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    rp_m = riem.pivot(index=["cohort", "classifier"], columns="representation", values="auc")
    rp_s = riem.pivot(index=["cohort", "classifier"], columns="representation", values="sd_auc")
    for (cname, clf), r in rp_m.iterrows():
        rs = rp_s.loc[(cname, clf)]
        parts.append(f"| {cname} | `{clf}` | {r['Euclidean_UpperTri_171D']:.3f} (±{rs['Euclidean_UpperTri_171D']:.3f}) | {r['Riemannian_Gershgorin_SPD_190D']:.3f} (±{rs['Riemannian_Gershgorin_SPD_190D']:.3f}) | {r['Riemannian_Higham_SPD_190D']:.3f} (±{rs['Riemannian_Higham_SPD_190D']:.3f}) | {r['Riemannian_Spatial_Cov_190D']:.3f} (±{rs['Riemannian_Spatial_Cov_190D']:.3f}) |")
    parts.append("")
    parts.append("#### Panel C (Table S21C). Fold-Wise AIRM Fréchet-Mean Congruence Whitening vs. Identity Log-Euclidean Mapping (k = 8 Non-Nested Mean AUC)")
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
### Table S22. Random-Effects Frontal Theta Meta-Analysis Across Neurodegenerative Subgroups (`k = 4` PD/Dementia; `k = 3` Eyes-Open PD), Overall Benchmark Sets (`K = 6` & `K = 5` Omitting Study 2), and Leave-One-Out Suite
| Method | Scope | Subgroup | k | Pooled d_RE | DL 95% CI | HKSJ 95% CI | DL p | HKSJ p | I² | Q_between (p) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |""")
    s22_method_map = {
        "specparam_2to30_resid": "specparam [2–30]",
        "specparam_1to40_resid": "specparam [1–40]",
        "masked_ols_1to40": "Masked OLS [1–40]",
    }
    s22_scope_map = {
        "Primary_K6_SubjMean_PD_OFF": "Primary K=6 (SubjMean/OFF)",
        "Sens_K5_Omit_Study2_BatchConfounded": "Sens K=5 (Omit Study 2)",
        "Sens1_K6_UCSD_OFF": "Sens1 K=6 (UCSD OFF)",
        "Sens2_K6_PD_ON_Med": "Sens2 K=6 (PD ON Med)",
        "Sens3_K6_AD_Only": "Sens3 K=6 (AD Only)",
        "Sens4_K6_FTD_Only": "Sens4 K=6 (FTD Only)",
        "Sens5_K7_Plus_Sleep": "Sens5 K=7 (+Sleep)",
        "LOO_Omit_UCSD": "LOO Omit UCSD (K=5)",
        "LOO_Omit_Dementia": "LOO Omit Dementia (K=5)",
        "LOO_Omit_UNM": "LOO Omit UNM (K=5)",
        "LOO_Omit_Iowa": "LOO Omit Iowa (K=5)",
    }
    s22_subgrp_map = {
        "Depression_Cohorts_k2": "Depression (k=2)",
        "Depression_Cohorts_k1": "Depression (k=1)",
        "PD_Dementia_Cohorts": "PD + Dementia",
        "Overall_Pooled": "Overall Pooled",
    }
    for _, r in meta_df.iterrows():
        m_lbl = s22_method_map[r["method"]]
        sc_lbl = s22_scope_map[r["analysis_set"]]
        subgrp_lbl = "PD + Dementia (EO PD k=3)" if (r["analysis_set"] == "LOO_Omit_Dementia" and r["subgroup"] == "PD_Dementia_Cohorts") else s22_subgrp_map[r["subgroup"]]
        parts.append(f"| `{m_lbl}` | {sc_lbl} | {subgrp_lbl} | {int(r['k_studies'])} | {r['pooled_d']:+.3f} | [{r['ci_lower']:+.3f}, {r['ci_upper']:+.3f}] | [{r['hksj_ci_lower']:+.3f}, {r['hksj_ci_upper']:+.3f}] | {fmt_p(r['p_value'])} | {fmt_p(r['p_hksj'])} | {r['I2_percent']:.1f}% | {r['Q_between']:.2f} ({fmt_p(r['p_between'])}) |")
    ucsd_s22 = d["extra_bio"]["UCSD_All_theta"]
    parts.append("")
    parts.append(f"*Note (Table S22).* Here `K = 6` (`Primary K=6 (SubjMean/OFF)`, `Overall Pooled`) denotes all six non-nested case-control cohorts combining `k = 2` affective/depression cohorts (`Depression (k=2)`: Studies 2a, 3) and `k = 4` neurodegenerative cohorts (`PD + Dementia`: Studies 4 SubjMean, 5c, 6a, 7), while `K = 5` (`Sens K=5 (Omit Study 2)`) omits batch-confounded Study 2a (`Depression (k=1)` + `PD + Dementia` `k = 4`). In Study 4, patient-level averaging avoids treating repeated PD sessions as independent (pooled-sessions reference d = {ucsd_s22['cohens_d']:+.3f}, p = {fmt_p(ucsd_s22['p_value'])}). Across the `k = 4` neurodegenerative PD and dementia subgroup (`Primary K=6 (SubjMean/OFF)`), frontal periodic theta pools at d_RE = +0.787 (DL p = 3.53 × 10^-9, p_HKSJ = 0.0118, I² = 12.9%); omitting dementia yields the `k = 3` eyes-open PD subgroup (`LOO Omit Dementia (K=5)`: d_RE = +0.709, p_HKSJ = 0.0375, I² = 0.0%), alongside three additional leave-one-out `k = 3` neurodegenerative checks (`LOO Omit UCSD (K=5)`, `LOO Omit UNM (K=5)`, `LOO Omit Iowa (K=5)`). Small-k I² estimates remain imprecise (von Hippel, 2015) and HKSJ intervals are sensitive to subgroup selection (`Sens3 K=6 (AD Only)`: HKSJ p = 0.0681, I² = 54.6%; `LOO Omit Iowa (K=5)`: p_HKSJ = 0.1164).")

    parts.append("""
### Table S23. Per-Cohort `specparam v2.0.0rc7` Diagnostics Across Fit Windows (`[1.0, 40.0]` vs. `[2.0, 30.0] Hz`)
| Fit Window | Cohort Key | Sessions | Spectra | Failed | % R² < 0.80 | R² p05 / Median / Mean | MAE Med / Mean | Mean Peaks | Mean χ_OLS vs. χ_sp |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in fit_df.iterrows():
        parts.append(f"| {r['fit_window_hz']} Hz | `{r['cohort_key']}` | {int(r['n_sessions'])} | {int(r['n_spectra'])} | {int(r['n_failed'])} | {r['pct_r2_lt_080']:.2f}% | {r['r2_p05']:.3f} / {r['r2_median']:.3f} / {r['r2_mean']:.3f} | {r['mae_median']:.4f} / {r['mae_mean']:.4f} | {r['mean_n_peaks']:.2f} | {r['mean_chi_ols']:.3f} vs. {r['mean_chi_specparam']:.3f} |")
    parts.append("")
    parts.append("*Note (Table S23).* All `13,927` channel spectra converged with `0` failed fits; individual channel spectra below `R² = 0.80` (`2.74%–13.79%` per cohort in `[2.0, 30.0] Hz`) were retained without post-hoc censoring, and excluding them shifts frontal periodic theta effect sizes by at most `0.097 d` without altering any cohort's direction or statistical significance.")

    parts.append("""
### Table S24. Posterior Individual Alpha Peak Frequency (`IAPF`) and 10×5 Heuristic Slowing Benchmarks
#### Panel A (Table S24A). Group Differences in Posterior `IAPF` (`7.0–13.5 Hz`)
| Cohort Contrast | Valid N (Case / Ref) | Mean IAPF Case (Hz) | Mean IAPF Ctrl (Hz) | Diff (Hz) | Cohen's d | p-Value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |""")
    for _, r in iapf_df.iterrows():
        parts.append(f"| {r['cohort']} | {int(r['n_valid_case'])}/{int(r['n_valid_ctrl'])} | {r['mean_iapf_case_hz']:.3f} (±{r['sd_iapf_case_hz']:.2f}) | {r['mean_iapf_ctrl_hz']:.3f} (±{r['sd_iapf_ctrl_hz']:.2f}) | {r['diff_hz']:+.3f} | {r['cohens_d']:+.3f} | {fmt_p(r['p_value'])} |")
    parts.append("")
    parts.append("#### Panel B (Table S24B). 10×5 Heuristic Frontal (Theta − Alpha) Slowing vs. Canonical `Single_Theta`")
    parts.append("| Cohort Contrast | N | Heuristic Raw AUC | Oriented AUC | Balanced Acc | `Single_Theta` Oriented AUC |")
    parts.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for _, r in heur_df.iterrows():
        parts.append(f"| {r['cohort']} | {int(r['n_samples'])} | {r['auc_raw']:.3f} | {r['auc_oriented']:.3f} | {100.0 * r['balanced_accuracy']:.1f}% | {r['single_theta_auc_oriented']:.3f} |")

    parts.append("""
### Table S25. Epoch-Duration Balance, Joint Age + Duration ANCOVA, and UNM Pure Rest Sensitivity
#### Panel A (Table S25A). Clean 4 s Epoch Balance and Combined Chronological Age + Clean-Epoch ANCOVA (Frontal Periodic Theta)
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
    parts.append("#### Panel B (Table S25B). Study 6 (UNM `ds003490`) Contiguous Pure Eyes-Open (`N = 75`) vs. Pure Eyes-Closed (`N = 74`) Rest")
    parts.append("| Recording Block | Frontal θ d (p) | Posterior α d (p) | Global χ d (p) |")
    parts.append("| :--- | :---: | :---: | :---: |")
    for _, r in unm_sens.iterrows():
        parts.append(f"| {r['condition']} | {r['theta_d']:+.3f} ({fmt_p(r['theta_p'])}) | {r['alpha_d']:+.3f} ({fmt_p(r['alpha_p'])}) | {r['chi_d']:+.3f} ({fmt_p(r['chi_p'])}) |")

    parts.append("""
### Table S26. Figshare `4244171` (Study 2) Duplicate Hashing, Batch Sensitivity, Unfiltered EDF Profiles, and Full `181`-File Accounting
#### Panel A (Table S26A). Exact Byte-Identical SHA-256 Duplicate File Groups Detected in Public Release
| SHA-256 Prefix | Identical Files (n) | Filenames in Figshare Release |
| :---: | :---: | :--- |""")
    for _, r in mum_dups.iterrows():
        parts.append(f"| `{r['sha256_prefix']}` | {int(r['n_files'])} | `{r['filenames']}` |")
    parts.append("")
    parts.append("#### Panel B (Table S26B). Deduplicated and Batch-Stratified Biophysics (w/ 95% CIs) & 10×5 Classification Sensitivity (`N = 29 Unique MDD, 27 Unique HC EC`)")
    parts.append("| Subset / Batch Sensitivity | Total N (Case/Ctrl) | Frontal θ d [95% CI] (p) | Global χ d [95% CI] (p) | 10×5 Tuned LR (±SD) | 10×5 RF (±SD) |")
    parts.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for _, r in mum_for.iterrows():
        lrs = f"{r['lr_10x5_mean']:.3f} (±{r['lr_10x5_sd']:.3f})" if pd.notnull(r["lr_10x5_mean"]) else "—"
        rfs = f"{r['rf_10x5_mean']:.3f} (±{r['rf_10x5_sd']:.3f})" if pd.notnull(r["rf_10x5_mean"]) else "—"
        parts.append(f"| {r['subset']} | {int(r['n_total'])} ({int(r['n_case'])}/{int(r['n_ctrl'])}) | {r['theta_d']:+.3f} [{r['theta_ci_lo']:+.3f}, {r['theta_ci_hi']:+.3f}] ({fmt_p(r['theta_p'])}) | {r['chi_d']:+.3f} [{r['chi_ci_lo']:+.3f}, {r['chi_ci_hi']:+.3f}] ({fmt_p(r['chi_p'])}) | {lrs} | {rfs} |")
    parts.append("")
    parts.append("#### Panel C (Table S26C). Raw Unfiltered EDF 0.5–80 Hz Welch log10 PSD Profiles by Acquisition Batch (Identical Nominal `HP:0.5 Hz LP:80 Hz` Headers)")
    parts.append("| Acquisition Batch (Unique EC) | n | log10(1 Hz) | log10(2 Hz) | log10(6 Hz) | log10(30 Hz) | log10(40 Hz) | log10(50 Hz) | 1−2 Hz Drop | 40−30 Hz Roll-Off | 50 Hz Spike |")
    parts.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    s2u_g = s2_unf[~s2_unf["is_duplicate_sha256"]].groupby("batch", sort=False).agg(n=("subject_id", "count"), logp_1hz=("logp_1hz", "mean"), logp_2hz=("logp_2hz", "mean"), logp_6hz=("logp_6hz", "mean"), logp_30hz=("logp_30hz", "mean"), logp_40hz=("logp_40hz", "mean"), logp_50hz=("logp_50hz", "mean"), d21=("drop_2_to_1hz", "mean"), d34=("drop_30_to_40hz", "mean"), l50=("line_50hz_excess", "mean"))
    for bname, r in s2u_g.iterrows():
        parts.append(f"| `{bname}` | {int(r['n'])} | {r['logp_1hz']:.3f} | {r['logp_2hz']:.3f} | {r['logp_6hz']:.3f} | {r['logp_30hz']:.3f} | {r['logp_40hz']:.3f} | {r['logp_50hz']:.3f} | {r['d21']:+.3f} | {r['d34']:+.3f} | {r['l50']:+.3f} |")
    parts.append("")
    parts.append("#### Panel D (Table S26D). Complete `181`-File Figshare `4244171` Accounting (`EC`, `EO`, `TASK`)")
    parts.append("| Recording Block | Disposition Across On-Disk EDF Archive | File Count (n) |")
    parts.append("| :---: | :--- | :---: |")
    for (st_blk, disp), cnt in s2_181.groupby(["state_block", "disposition"]).size().items():
        parts.append(f"| `{st_blk}` | {disp} | {int(cnt)} |")
    parts.append(f"| **Total** | **All public EDF files in Figshare `4244171` release** | **{len(s2_181)}** |")

    parts.append("""
### Table S27. Complete 25-Configuration 2D Grid (105 Cohort Evaluations) and Full-Archive `13,927`-Spectrum Stable `fooof v1.1.1` Verification
#### Panel A (Table S27A). Representative 2D Fit-Window Grid Across Cohorts and Unfiltered Study 2 EDFs (`0/105` Failed Sets)
| Cohort & PSD Source | f_min (Hz) | f_max (Hz) | Spectra | Failed | Median R² | Median MAE | Frontal θ d (p) | Global χ d (p) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |""")
    sub_g = grid2d[grid2d["f_min_hz"].isin([1.0, 2.0, 3.0]) & grid2d["f_max_hz"].isin([25.0, 30.0, 35.0, 40.0, 45.0])]
    for _, r in sub_g.iterrows():
        parts.append(f"| {r['cohort']} | {r['f_min_hz']:.1f} | {r['f_max_hz']:.1f} | {int(r['n_spectra'])} | {int(r['n_failed'])} | {r['r2_median']:.3f} | {r['mae_median']:.4f} | {r['theta_d']:+.3f} ({fmt_p(r['theta_p'])}) | {r['chi_d']:+.3f} ({fmt_p(r['chi_p'])}) |")
    parts.append("")
    parts.append("#### Panel B (Table S27B). Exhaustive Full-Archive Equivalence Between Stable `fooof v1.1.1` and `specparam v2.0.0rc7` (`13,927` Unique Spectra; `[2.0, 30.0] Hz`)")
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
"""


def build_cover_letter(d: dict) -> str:
    acc = d["master"]["accounting"]
    rep = d["rep10"]
    nn8 = [c for c in rep["cohort"].unique() if not any(k in c for k in ("2b", "5c", "6b", "6c"))]
    piv8 = rep[rep["cohort"].isin(nn8)].pivot(index="cohort", columns="model", values="mean_auc")
    vt8 = d["v7_tost"][(d["v7_tost"]["record_type"] == "Random_Effects_Pool") & (d["v7_tost"]["scope"] == "k=8 Non-Nested")].set_index("comparator_model")
    vt7b = d["v7_tost"][(d["v7_tost"]["record_type"] == "Random_Effects_Pool") & (d["v7_tost"]["scope"] == "k=7 Drop 5b (AD Only)")].set_index("comparator_model")
    vt7_nos2 = d["v7_tost"][(d["v7_tost"]["record_type"] == "Random_Effects_Pool") & (d["v7_tost"]["scope"] == "k=7 Excl. Study 2")].set_index("comparator_model")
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

This manuscript presents an open Python benchmarking and dataset-auditing suite across seven public resting-state EEG archives harmonized to a shared 19-channel 10–20 subset ({acc['total_unique_participants']} unique primary participants; {acc['total_analyzed_sessions']} primary sessions; {acc['total_with_mumtaz_eo']} total recordings). The workflow tests spectral estimation, predictive modeling, and external generalization together across three stages:

1. **Stage 1 (Spectral Fit Boundaries, Reference Sensitivity, and EDF Forensics):** Fitting `specparam` inside the passband interior (2.0 to 30.0 Hz, verified against `fooof` v1.1.1) reduced edge roll-off distortion in Study 2 and masked-regression exaggeration in Study 3. Raw EDF hashing and unfiltered spectra uncovered duplicate files and acquisition-date batch confounding in Study 2: excluding January-2013 controls removed its apparent theta difference ($d = -0.082$, $p = 0.752$). While overall case-control pooling spanned zero, exploratory subgroup pooling supported positive frontal periodic theta across Parkinson's disease and dementia cohorts ($k = 4$: $d_{{\\mathrm{{RE}}}} = {ndg['pooled_d']:+.3f}$, $p_{{\\mathrm{{HKSJ}}}} = {ndg['p_hksj']:.4f}$), invariant to 18-channel referencing in Study 7.
2. **Stage 2 (Equivalence Testing, Neural Extensions, and Geometry Audits):** Because Studies 5a and 5b share controls, primary equivalence inference anchors on the shared-control-free $k = 7$ family. There, fixed `GCN-OMST` ({vt7b.loc['GCN_Random_EdgeMatched', 'gcn_mean_auc']:.3f}) showed pooled statistical equivalence to edge-matched random ({vt7b.loc['GCN_Random_EdgeMatched', 'comp_mean_auc']:.3f}; Holm $p = {vt7b.loc['GCN_Random_EdgeMatched', 'tost02_holm_gnn4']:.4f}$) and dense graphs ({vt7b.loc['GCN_Full', 'comp_mean_auc']:.3f}; Holm $p = {vt7b.loc['GCN_Full', 'tost02_holm_gnn4']:.4f}$) within ±0.02 AUC, holding after excluding Study 2 (Holm $p = {vt7_nos2.loc['GCN_Random_EdgeMatched', 'tost02_holm_gnn4']:.4f}$ and ${vt7_nos2.loc['GCN_Full', 'tost02_holm_gnn4']:.4f}$) and in $k = 6$ ($p = 0.0185$). Neither inner-tuned `GCN-OMST` ({vdeep['GCN_OMST_Tuned']:.3f}) nor `ShallowSpecCNN` ({vdeep['ShallowSpecCNN']:.3f}) outperformed `Linear SVM` ({piv8['Linear_SVM'].mean():.3f}) or Log-Euclidean (`0.724`) and fold-wise AIRM (`{vairm:.3f}`) spatial covariance random forests on average. Meanwhile, {int(pli_s['n_indefinite_raw'])}/{int(pli_s['n_sessions'])} ({pli_s['pct_indefinite_raw']:.2f}%) symmetrized phase-lag matrices were indefinite.
3. **Stage 3 (Cross-Site Transfer and Clinical Severity Floor):** Under disjoint target-control standardization across all 20 directed cohort pairs without retraining, calibration-assisted transfer was asymmetric across elevated-theta conditions and broke down on non-affective pairs involving Study 2. Once healthy controls at ceiling were removed, patient-only severity prediction collapsed in dementia ($R^2 = -0.110$ to $-0.047$) and attenuated below corrected significance in Parkinson's disease (MoCA Holm $p = 0.1229$; out-of-fold $R^2 \\le 3.5\\%$).

All figures (`Fig. 1–4` in the Main Manuscript and `Fig. S1–S6` in `Online Resource 1`) are embedded directly inside their respective submission documents alongside complete supplementary tables (`Table S1–S28`).

**Dataset Overlap Disclosure:** Subsets of two public archives examined here are analyzed in separate single-domain manuscripts by the author (one prepared for *Brain Topography* evaluating clinical decision-curve utility and reference sensitivity on Figshare `4244171`, and one studying acute sleep deprivation on OpenNeuro `ds004902`). The present submission is distinct in scope, methodology, and open benchmark design, with no duplicate figures, tables, or central claims.

All source code (MIT license) and derived tabular artifacts (CC BY 4.0) are publicly available at `{GITHUB_URL}`, alongside the seven permanent dataset repository DOIs listed in the Information Sharing Statement.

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
    vt7_nos2 = d["v7_tost"][(d["v7_tost"]["record_type"] == "Random_Effects_Pool") & (d["v7_tost"]["scope"] == "k=7 Excl. Study 2")].set_index("comparator_model")
    vdeep = d["v7_deep"].groupby("model")["mean_auc"].mean()
    vairm = d["v7_airm"][(d["v7_airm"]["representation"] == "Foldwise_AIRM_Frechet_Z") & (d["v7_airm"]["classifier"] == "RF")]["auc_mean"].mean()
    pli_s = d["pli_sum"].iloc[0]
    ff = d["fooof_full"][d["fooof_full"]["scope"] == "All_733Sessions_13927Spectra"].iloc[0]
    return f"""# Research Highlights

*Journal Target:* *{JOURNAL_NAME}* ({PUBLISHER_NAME})  
*Article Type:* {ARTICLE_TYPE}  
*Manuscript Title:* {EXACT_TITLE}

1. Open Python benchmark across seven 19-channel-harmonized resting-state EEG cohorts (564 primary participants; all spectra verified against `fooof` v1.1.1).
2. Raw file audits reveal duplicates and acquisition-batch roll-off confounding Study 2 depression effects (removing January-2013 controls leaves d = −0.082).
3. Under shared-control-free equivalence tests (k = 7), `GCN-OMST` (0.692) shows pooled equivalence to random (0.694) and dense (0.695) graphs within ±0.02 AUC (Holm p = 0.0072).
4. On average, neither tuned `GCN-OMST` (0.708) nor compact `ShallowSpecCNN` (0.709) outperforms `Linear SVM` (0.721) or Log-Euclidean (0.724) and fold-wise AIRM (0.718) spatial covariance random forests.
5. Symmetrized phase-lag matrices are indefinite in {pli_s['pct_indefinite_raw']:.2f}% of primary recordings ({int(pli_s['n_indefinite_raw'])} of {int(pli_s['n_sessions'])}), and patient-only clinical regressions explain at most 3.5% out-of-fold variance.
"""


def build_declarations() -> str:
    return f"""# Statements, Ethical Approval, Data/Code Availability, and CRediT Declarations

**Manuscript Title:** *{EXACT_TITLE}*  
**Article Type:** {ARTICLE_TYPE} | **Target Journal:** *{JOURNAL_NAME}* ({PUBLISHER_NAME})  
**Author:** {AUTHOR_NAME}^1,2†^ (`{CORRESPONDENCE}`)

1. **Ethics Approval & Consent:** Secondary analysis exclusively on de-identified public archives (Southwest Univ. `H20039`, `USM/JEPeM/1401015`, UNM IRB `ds003478`/`ds003490`, UCSD HRPP `ds002778`, AHEPA `142/12-04-2023`, Univ. Iowa IRB `201707828`). Consent for publication: Not applicable.
2. **Competing Interests & Funding:** The author declares no competing interests and received no specific grant funding.
3. **Data & Code Licensing Separation:** Executable Python source code (`{GITHUB_URL}`) is licensed under **MIT**; derived tabular benchmark CSVs (`release_artifacts/`) are licensed under **CC BY 4.0** (`release_artifacts/DATA_LICENSES.md`) with full tables/figures embedded directly in `Online Resource 1`; upstream EEG archives remain permanently cited under their repository DOIs (`ds004902.v1.1.0`, `figshare.4244171.v5`, `ds003478.v1.1.0`, `ds002778.v1.0.5`, `ds004504.v1.0.6`, `ds003490.v1.1.0`, `ds004584.v1.0.0`).
4. **CRediT:** **Chushu Tan:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data Curation, Writing – Original Draft, Writing – Review & Editing, Visualization, Project administration.
5. **AI-Assisted Workflow Disclosure (also given in Statements and Declarations of the main manuscript):** Generative AI and large-language-model coding assistants were used to help draft analysis pipeline code, format summary tables, and refine English phrasing. The author manually verified all preprocessing logic, file hashes, validation boundaries, and numerical outputs against raw archives and deterministic outputs.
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
    return f"""# Springer *Neuroinformatics* Submission Checklist & Guide (v14 Pre-Submission Final)

**Journal:** *{JOURNAL_NAME}* (Springer Nature, Editorial Manager)  
**Target Editor:** {EDITOR_NAME} | **Article Type:** {ARTICLE_TYPE} | **Date:** {SUBMISSION_DATE}

| File in `submission_Neuroinformatics/` | Editorial Manager Slot | Notes |
| :--- | :--- | :--- |
| `01_Cover_Letter_Neuroinformatics.docx` | Cover Letter | Three-stage Original Article summary & dataset overlap disclosure |
| `02_Research_Highlights_Neuroinformatics.docx` | Author Highlights | 5 concise verified takeaways |
| `03_Title_Page_Neuroinformatics.docx` | Title Page | Title, Running Title, `Original Article`, Author, Affiliations, ORCID/Email only |
| `04_Main_Manuscript_Neuroinformatics.docx` (+ `.pdf`) | Manuscript | `Abstract` ({abs_wc} words, zero undefined abbreviations), **4 embedded main figures (`Fig. 1–4`)**, unified Tables 1–5, Methods 2.1–2.5, AI in Statements and Declarations, 65 APA refs |
| `05_Online_Resource_1_Neuroinformatics.pdf` (+ `.docx`) | Online Resource 1 (ESM) | Supplementary Methods S1.1–S1.4, **6 embedded figures (`Fig. S1–S6`)**, `Table S1–S28` (self-contained) |
| `06_Declarations_CRediT_COI_Ethics.docx` | Declarations Attachment | Ethics, COI, Licensing (`MIT` Code / `CC BY 4.0` Derivatives), permanent 7 dataset DOIs + GitHub repository, AI disclosure |
| `07_Suggested_Reviewers.docx` | Suggested Reviewers | Voytek, Dimitriadis, Gramfort, Delorme |

*Note:* All figures are embedded directly inside `04_Main_Manuscript_Neuroinformatics.(docx/pdf)` and `05_Online_Resource_1_Neuroinformatics.(docx/pdf)`, with separate figure directories and auxiliary spreadsheet attachments consolidated prior to submission.
"""


def run_strict_audits(main_md: str, supp_md: str, extra_texts: list[str], doc_paths: list[Path], d: dict):
    print("\n🔍 Running strict Neuroinformatics v11 verification audits...")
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
        assert omml_cnt >= 5, f"Expected >=5 OMML equations in MAIN_DOCX, got {omml_cnt}!"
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
                cleaned = re.sub(r"\bOutpt\. MDD\*", "", cleaned)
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

    # Plain-style audits: no em dashes in prose, no AI or software-environment text inside Methods
    body_pre_refs = main_md.split("## References")[0]
    dash_lines = [ln[:90] for ln in body_pre_refs.splitlines() if "—" in ln and not ln.startswith("|")]
    assert not dash_lines, f"Em dash found in prose: {dash_lines[:3]}"
    methods_sec = main_md.split("## 2. Materials and Methods")[1].split("## 3. Results")[0]
    assert "AI-assisted" not in methods_sec and "language model" not in methods_sec.lower() and "Software Environment" not in methods_sec
    assert "### 2.6" not in methods_sec and "### 2.7" not in methods_sec
    prose_only = "\n".join(ln for ln in (methods_sec + body_pre_refs.split("## 3. Results")[1].split("## 4. Discussion")[0] + body_pre_refs.split("## 4. Discussion")[1].split("## Information Sharing Statement")[0]).splitlines() if ln.strip() and not ln.startswith(("|", "!", "**Fig", "*Note", "**Table", "#", "$$")))
    prose_only = re.sub(r"\([^()]*\d{4}[a-z]?[^()]*\)", "", prose_only)
    sent_lens = [len(s.split()) for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", prose_only) if len(s.split()) > 3]
    assert max(sent_lens) <= 60, f"Overlong sentence ({max(sent_lens)} words) in Methods/Results/Discussion"
    # v9/v10 layout, single-sentence compressed notes, zero-list Methods/Results, & style audits
    main_doc_v10 = docx.Document(MAIN_DOCX)
    assert len(main_doc_v10.tables) == 5, f"Expected 5 unified main tables, got {len(main_doc_v10.tables)}"
    bad_tbl_hdrs = [p.text for p in main_doc_v10.paragraphs if p.style.name in ("Heading 3", "Heading 4") and re.match(r"^(Table|Panel)\b", p.text.strip())]
    assert not bad_tbl_hdrs, f"Table/Panel titles still in Heading 3/4: {bad_tbl_hdrs}"
    tc_caps = [p.text.strip() for p in main_doc_v10.paragraphs if p.style.name == "Table Caption"]
    tn_caps = [p for p in main_doc_v10.paragraphs if p.style.name == "Table Note"]
    fg_caps = [p for p in main_doc_v10.paragraphs if p.style.name == "Figure Caption"]
    assert len(tc_caps) == 5, f"Expected 5 'Table Caption' paragraphs, got {len(tc_caps)}: {tc_caps}"
    assert len(tn_caps) == 5, f"Expected 5 'Table Note' paragraphs, got {len(tn_caps)}"
    assert len(fg_caps) == 4, f"Expected 4 'Figure Caption' paragraphs, got {len(fg_caps)}"
    assert all(all(r.font.size == Pt(9.0) for r in p.runs if r.text.strip()) for p in tn_caps), "Table Note runs must be 9.0 pt!"
    assert all(all(r.font.size == Pt(9.5) for r in p.runs if r.text.strip()) for p in fg_caps), "Figure Caption runs must be 9.5 pt!"
    note_lines = [ln for ln in body_pre_refs.splitlines() if ln.startswith("*Note.*")]
    note_wc = sum(len(ln.split()) for ln in note_lines)
    max_note_wc = max(len(ln.split()) for ln in note_lines)
    assert len(note_lines) == 5 and note_wc <= 125 and max_note_wc <= 32, f"Table notes count={len(note_lines)}, total={note_wc} > 125, max={max_note_wc}!"
    mr_lines = (methods_sec + body_pre_refs.split("## 3. Results")[1].split("## 4. Discussion")[0]).splitlines()
    list_lines = [ln[:80] for ln in mr_lines if re.match(r"^(?:\d+\.\s+|-\s+)", ln.strip())]
    assert not list_lines, f"Report-style list found in Methods/Results: {list_lines[:3]}"
    prose_cites = "\n".join(ln for ln in body_pre_refs.splitlines() if not ln.startswith(("|", "!", "**Fig.", "**Table ", "*Note.*")))
    fig_pos = [prose_cites.index(f"Fig. {i}") for i in range(1, 5)]
    tbl_pos = [prose_cites.index(f"Table {i}") for i in range(1, 6)]
    assert fig_pos == sorted(fig_pos), f"Non-sequential Fig first citations: {fig_pos}"
    assert tbl_pos == sorted(tbl_pos), f"Non-sequential Table first citations: {tbl_pos}"
    for fm_lbl, fm_txt in [("Cover Letter", extra_texts[0]), ("Highlights", extra_texts[1])]:
        fm_dashes = [ln[:80] for ln in fm_txt.splitlines() if "—" in ln]
        assert not fm_dashes, f"Em dash found in {fm_lbl}: {fm_dashes}"
    print(f"   ✓ Plain-style & v10 layout audit passed (5 unified tables; 9pt Table Notes total {note_wc} words <= 125; 9.5pt Fig Captions; 0 lists in Methods/Results; {len(sent_lens)} prose sentences, mean {sum(sent_lens)/len(sent_lens):.1f}, max {max(sent_lens)} words)")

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

    # Cross-document participant-accounting & Table 1-5 vs Online Resource 1 numerical consistency audit
    for tok in ("564", "569", "675", "733", "13,927"):
        assert tok in main_md and tok in supp_md, f"Participant/session accounting token '{tok}' missing across main & supp!"

    def _parse_md_tbl(md_text: str, prefix: str) -> list[list[str]]:
        lines = md_text.splitlines()
        start = next(i for i, ln in enumerate(lines) if ln.startswith(prefix))
        rows = []
        for ln in lines[start + 1 :]:
            if ln.startswith("|"):
                rows.append([c.strip() for c in ln.strip("|").split("|")])
            elif rows:
                break
        return rows

    # Parse all 5 main tables & corresponding supplementary tables and verify exact cell matches
    m_t1 = _parse_md_tbl(main_md, "**Table 1.**")
    m_t2 = _parse_md_tbl(main_md, "**Table 2.**")
    m_t3 = _parse_md_tbl(main_md, "**Table 3.**")
    m_t4 = _parse_md_tbl(main_md, "**Table 4.**")
    m_t5 = _parse_md_tbl(main_md, "**Table 5.**")
    s_t4 = _parse_md_tbl(supp_md, "### Table S4.")
    s_t10 = _parse_md_tbl(supp_md, "### Table S10.")
    s_t14 = _parse_md_tbl(supp_md, "### Table S14.")
    s_t15 = _parse_md_tbl(supp_md, "### Table S15.")
    s_t16 = _parse_md_tbl(supp_md, "### Table S16.")
    s_t22 = _parse_md_tbl(supp_md, "### Table S22.")

    # 1) Main Table 1 vs Table S4 (Frontal theta, Posterior alpha, Global chi)
    s4_idx = {(r[0], r[1]): r for r in s_t4[2:]}
    t1_key_map = [
        ("Study 1: Sleep Deprivation", "Study 1: Acute Sleep Deprivation"),
        ("Study 2: Outpatient MDD EC", "Study 2: Outpatient MDD"),
        ("Study 3: Univ. Depression", "Study 3: Univ. Depression Screening"),
        ("Study 4: UCSD PD SubjMean", "Study 4: UCSD Parkinson All"),
        ("Study 5a: Dementia AD", "Study 5a: Alzheimer's Disease (AD)"),
        ("Study 5b: Dementia FTD", "Study 5b: Frontotemporal Dementia (FTD)"),
        ("Study 5c: Dementia All", "Study 5c: Clinical Dementia (All)"),
        ("Study 6a: UNM PD-OFF EO", "Study 6a: UNM Parkinson OFF"),
        ("Study 6b: UNM PD-ON EO", "Study 6b: UNM Parkinson ON"),
        ("Study 7: Iowa PD", "Study 7: Iowa Parkinson Cohort"),
    ]
    for m_pref, s4_coh in t1_key_map:
        r_m = next(r for r in m_t1[2:] if r[0].startswith(m_pref))
        r_ft = s4_idx[(s4_coh, "Frontal Periodic Theta (4–8 Hz)")]
        r_pa = s4_idx[(s4_coh, "Posterior Periodic Alpha (8–13 Hz)")]
        r_gc = s4_idx[(s4_coh, "Global Aperiodic Exponent (χ)")]
        assert r_m[2] == r_ft[8], f"Table 1 vs S4 theta mismatch for {m_pref}: {r_m[2]} != {r_ft[8]}"
        assert r_m[3] == f"{r_ft[5]} / {r_ft[7]}", f"Table 1 vs S4 p/q10 mismatch for {m_pref}: {r_m[3]}"
        assert r_m[4].startswith(r_pa[8].split()[0]), f"Table 1 vs S4 alpha mismatch for {m_pref}"
        assert r_m[5].startswith(r_gc[8].split()[0]), f"Table 1 vs S4 chi mismatch for {m_pref}"

    # 2) Main Table 2 vs Table 1 primary [2-30] theta and chi columns
    for i_r in range(10):
        assert m_t2[2 + i_r][4].split(" (")[0] == m_t1[2 + i_r][2].split(" [")[0], f"Table 2 vs Table 1 theta mismatch row {i_r}"
        assert m_t2[2 + i_r][6].split(" / ")[1] == m_t1[2 + i_r][5].split(" (")[0], f"Table 2 vs Table 1 chi mismatch row {i_r}"

    # 3) Main Table 3 (Panel 3a & 3b) vs Table S10, S10b, S7c
    s10_idx = {(r[0], r[1].strip("`")): r[3].split()[0] for r in s_t10[2:]}
    assert len(m_t3) == 35, f"Unexpected Table 3 row count {len(m_t3)}"
    # Verify individual non-nested & primary rows in Panel 3a & 3b against Table S10
    p3a_hdr = [c.strip("*") for c in m_t3[2]]
    p3b_hdr = [c.strip("*") for c in m_t3[19]]
    t3_s10_map = [
        ("Study 2: MDD EC", "Study 2: Mumtaz MDD (Eyes Closed)"),
        ("Study 3: Univ. Dep.", "Study 3: Cavanagh University Depression"),
        ("Study 4: UCSD PD Sess.", "Study 4: UCSD Parkinson All Sessions"),
        ("Study 5a: Dementia AD", "Study 5a: Dementia AD vs Control"),
        ("Study 5b: Dementia FTD", "Study 5b: Dementia FTD vs Control"),
        ("Study 5c: Dementia All", "Study 5c: Dementia All (AD+FTD) vs Control"),
        ("Study 6a: UNM PD-OFF EO", "Study 6a: UNM PD-OFF vs Control"),
        ("Study 7: Iowa PD", "Study 7: Iowa Parkinson (ds004584)"),
        ("Study 1: Sleep Depr.", "Study 1: Sleep Deprivation (ds004902)"),
    ]
    gnn_mkeys = ["GCN_OMST", "GCN_Weighted_PLI", "GCN_Identity", "GCN_Random_EdgeMatched", "GCN_Full"]
    cls_mkeys = ["Tuned_LogisticRegression", "Tuned_Ridge", "Linear_SVM", "RBF_SVM", "RandomForest", "GBDT", "Single_Theta", "Single_Chi"]
    for t3_pref, s10_coh in t3_s10_map:
        r3a = next(r for r in m_t3[3:12] if r[0].startswith(t3_pref))
        r3b = next(r for r in m_t3[20:29] if r[0].startswith(t3_pref))
        for j, mk in enumerate(gnn_mkeys, 1):
            assert r3a[j].strip("*†") == s10_idx[(s10_coh, mk)], f"Table 3a vs S10 mismatch {t3_pref} {mk}"
        for j, mk in enumerate(cls_mkeys, 1):
            assert r3b[j].strip("*†") == s10_idx[(s10_coh, mk)], f"Table 3b vs S10 mismatch {t3_pref} {mk}"

    # Verify Table 2 OLS [1-40] != SP [1-40] across ALL 10 rows (fixes Study 6 vector-alias regression)
    for i_r in range(10):
        assert m_t2[2 + i_r][1] != m_t2[2 + i_r][2], f"Table 2 OLS[1-40] == SP[1-40] on row {i_r}: {m_t2[2 + i_r][0]}"

    # 4) Main Table 4 vs Supplementary Tables S15 & S16 (all 20 directed pairs)
    s15_idx = {(r[0], r[1], r[2].strip("`")): r[3] for r in s_t15[2:]}
    s16_idx = {(r[1], r[2].strip("`")): r[3] for r in s_t16[2:]}
    t4_pairs = [
        ("Iowa PD (149) → UNM PD-OFF EO (50)", ("Iowa_PD", "UNM_PD_OFF"), True),
        ("Iowa PD (149) → UCSD PD (46)", ("Iowa_PD", "UCSD_PD"), True),
        ("UCSD PD (46) → Iowa PD (149)", ("UCSD_PD", "Iowa_PD"), True),
        ("UCSD PD (46) → UNM PD-OFF EO (50)", ("UCSD_PD", "UNM_PD_OFF"), True),
        ("UNM PD-OFF EO (50) → Iowa PD (149)", ("UNM_PD_OFF", "Iowa_PD"), True),
        ("UNM PD-OFF EO (50) → UCSD PD (46)", ("UNM_PD_OFF", "UCSD_PD"), True),
        ("Univ. Dep. (119) → Outpatient MDD EC (56)", "Cavanagh_MDD → Mumtaz_MDD", False),
        ("Outpatient MDD EC (56) → Univ. Dep. (119)", "Mumtaz_MDD → Cavanagh_MDD", False),
        ("Iowa PD (149) → Dementia All (88)", "Iowa_PD → Dementia_All", False),
        ("Dementia All (88) → Iowa PD (149)", "Dementia_All → Iowa_PD", False),
        ("Sleep Deprivation (142) → Dementia All (88)", "Sleep_Debt → Dementia_All", False),
        ("Dementia All (88) → Sleep Deprivation (142)", "Dementia_All → Sleep_Debt", False),
        ("Sleep Deprivation (142) → Iowa PD (149)", "Sleep_Debt → Iowa_PD", False),
        ("Iowa PD (149) → Sleep Deprivation (142)", "Iowa_PD → Sleep_Debt", False),
        ("Dementia All (88) → Outpatient MDD EC (56)", "Dementia_All → Mumtaz_MDD", False),
        ("Outpatient MDD EC (56) → Dementia All (88)", "Mumtaz_MDD → Dementia_All", False),
        ("Sleep Deprivation (142) → Outpatient MDD EC (56)", "Sleep_Debt → Mumtaz_MDD", False),
        ("Outpatient MDD EC (56) → Sleep Deprivation (142)", "Mumtaz_MDD → Sleep_Debt", False),
        ("Iowa PD (149) → Outpatient MDD EC (56)", "Iowa_PD → Mumtaz_MDD", False),
        ("Outpatient MDD EC (56) → Iowa PD (149)", "Mumtaz_MDD → Iowa_PD", False),
    ]
    assert len(m_t4) == 22, f"Expected 2 header + 20 transfer rows in Table 4, got {len(m_t4)}"
    for idx_row, (lbl, key, is_pd) in enumerate(t4_pairs):
        r4 = m_t4[2 + idx_row]
        assert r4[0] == lbl
        for col_i, mod_k in enumerate(["GCN_OMST", "GCN_Identity", "Tuned_LR", "RandomForest", "GBDT"], 2):
            sup_v = s15_idx[(key[0], key[1], mod_k)] if is_pd else s16_idx[(key, mod_k)]
            main_v = r4[col_i].strip("*")
            if col_i == 2:
                assert main_v == sup_v, f"Table 4 vs S15/S16 mismatch {lbl} {mod_k}: {main_v} != {sup_v}"
            else:
                assert main_v == sup_v.split()[0], f"Table 4 vs S15/S16 mismatch {lbl} {mod_k}: {main_v} != {sup_v}"

    assert "hidden_dim=16" not in supp_md, "Found stale hidden_dim=16 in supp_md!"
    assert "52_run_v7_reviewer_remediations.py" not in supp_md, "Found internal script filename in Table S9!"

    # Verify every Supplementary Table S1..S28 & Figure S1..S6 is explicitly cited in main_md
    for s_idx in range(1, 29):
        assert re.search(rf"\bTables?\b[^.\n)]*\bS{s_idx}(?:[a-cA-C])?\b", main_md), f"Supplementary Table S{s_idx} not cited in main_md!"
    for f_idx in range(1, 7):
        assert re.search(rf"\bFigures?\s+S{f_idx}\b", main_md), f"Supplementary Figure S{f_idx} not cited in main_md!"
    print("   ✓ Full Supplementary citation coverage verified (Tables S1–S28 & Figures S1–S6)!")

    # 5) Main Table 5 vs Supplementary Table S14 (selected models, r, OOF R2, max-stat permutations)
    s14_idx = {(r[0], r[1].split(" (")[0], r[3].strip("`").replace("_Regressor", "").replace("_", " ")): r for r in s_t14[2:]}
    for r5 in m_t5[2:]:
        c_key = r5[0]
        sc_key = r5[1].split(" (")[0]
        m_key = r5[3]
        if m_key == "GBDT":
            pass
        sr = s14_idx[(c_key, sc_key, m_key)]
        assert r5[4] == sr[6], f"Table 5 vs S14 Split-0 r mismatch {c_key} {m_key}"
        assert r5[5] == sr[7], f"Table 5 vs S14 Split-0 perm p mismatch {c_key} {m_key}"
        assert r5[6] == sr[8], f"Table 5 vs S14 maxstat 4M p mismatch {c_key} {m_key}"
        assert r5[7] == sr[4], f"Table 5 vs S14 10x5 r mismatch {c_key} {m_key}"
        assert r5[8] == sr[5], f"Table 5 vs S14 Mean OOF R2 mismatch {c_key} {m_key}"

    # 6) Verify Meta-analysis numbers cited in 3.1 against Table S22 & data
    s22_k4 = next(r for r in s_t22[2:] if r[0].strip("`") == "specparam [2–30]" and r[1] == "Primary K=6 (SubjMean/OFF)" and r[2] == "PD + Dementia")
    s22_k3 = next(r for r in s_t22[2:] if r[0].strip("`") == "specparam [2–30]" and r[1] == "LOO Omit Dementia (K=5)" and "EO PD k=3" in r[2])
    assert s22_k4[4] == "+0.787" and s22_k4[8] == "0.0118"
    assert s22_k3[4] == "+0.709" and s22_k3[8] == "0.0375"

    assert "Supplementary Tables S22 and S26" in main_md, "Main Table 1 note missing S26 reference!"
    assert "58` unique EO participants, of whom `53` overlapped" in supp_md or "58 unique EO participants, of whom 53 overlapped" in supp_md, "Table S3 note missing clear Study 2 EO phrasing!"
    assert "58` unique EO minus" not in supp_md and "58 unique EO minus" not in supp_md, "Found ambiguous '58 minus 53' phrasing in Table S3 note!"

    assert "Mean k = 7 Primary (Drop Shared-HC 5b)" in main_md, "Table 3 missing 'Mean k = 7 Primary' label!"
    assert "Mean k = 7 Sensitivity (Excl. Study 2)" in main_md, "Table 3 missing 'Mean k = 7 Sensitivity' label!"
    assert "d = −0.082, p = 0.752" in main_md, "Results 3.1 missing plain-text 'd = −0.082, p = 0.752'!"
    assert "d = −0.08" in abs_text, "Abstract missing 'd = −0.08'!"
    assert "Note for Editorial Office" not in combined, "Title Page still contains Editorial Office meta-note!"
    assert "Journal of Alzheimer's Disease" not in combined, "Cover Letter still contains stale JAD disclosure!"
    assert "release tag" not in combined.lower() and "v6.0.0" not in combined.lower(), "Found unwanted release-tag/v6.0.0 reference!"

    print("   ✓ Cross-document numerical consistency & v15 final checks verified across Main Tables 1–5 & Supplementary Tables S4, S10, S10b, S14–S16, S22!")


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
    run_strict_audits(main_md, supp_md, extra_texts, generated_docx, d)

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
