# Thesis Documentation Style & Formatting Specification

**Sources Audited:**
- `documentation/core_research_thesis.md` (**Mandatory core problem, objective, and `L1 → L2 → L3` narrative anchor**)
- `documentation/references/rules.pdf` (Purbanchal University / KCC official formatting rules)
- `documentation/references/thesis_topic.jpeg` (Author & title metadata)
- `documentation/references/MCA - THESIS - GIRIJA - UPDATED_f6bd6c2c-aaa7-4490-96d1-c68589304371.pdf` (7-chapter CV/ML MCA thesis reference)
- `documentation/references/Thesisfinalreport-PrajanDai.pdf` (APA/KCC MCA thesis reference)

**Target Google Doc ID:** `12XK3F19hDKMfLgceH2JtJU3clFwV2O2BBC6XfMiIGWo`

---

## 1. Student & Thesis Metadata
- **University:** Purbanchal University, Faculty of Science and Technology (Biratnagar, Nepal)
- **College:** Kantipur City College (Putalisadak, Kathmandu)
- **Program:** Master of Computer Application (MCA)
- **Title:** *Mitigating Information Loss in Educational Videos Through Hierarchical Content-Aware Frame Selection*
- **Author:** Sagar Thapa
- **Registration / Thesis No.:** `MCA [025-3-3-05754-2022]`
- **Supervisor:** Gajendra Sharma *(confirm full designation & affiliation before final print)*
- **Submission Date:** December 13, 2026

---

## 2. Page Setup, Typography & Spacing (`rules.pdf` Final Report)
- **Paper Size:** A4
- **Margins:**
  - Top: `1.25 inch` | Bottom: `1.25 inch`
  - Left: `1.5 inch` (binding side) | Right: `1.25 inch`
  - Header & Footer: `0.5 inch`
- **Font Family:** `Times New Roman` throughout (no sans-serif body text).
- **Body Text:** `12 pt`, **Justified**, Line Spacing `1.5`, Paragraph Spacing `18 pt` (after).
- **Heading Hierarchy (all `Times New Roman`, Bold):**
  - **Heading 1 (`Chapter X: Title`):** `16 pt`, Bold *(Reference CV/ML thesis uses `Chapter 1: Introduction` title-case; `rules.pdf` Final Report specifies `1. Heading1 (16 pt, Bold)`)*.
  - **Heading 2 (`1.1 Section`):** `14 pt`, Bold.
  - **Heading 3 (`1.1.1 Subsection`):** `13 pt`, Bold.
  - **Heading 4 (`1.1.1.1 Sub-subsection`):** `12 pt`, Bold.
- **Abstract:** Heading `ABSTRACT` (`16 pt`, Bold), body `12 pt` Justified, up to ~200–250 words, ending with **Keywords:** (italic/bold label + 4–6 semicolon/comma-separated keywords).

---

## 3. Headers, Footers & Page Numbering
- **Front Matter (Cover, Certificate, Declaration, Acknowledgment, Abstract, TOC, List of Figures, List of Tables, List of Abbreviations):**
  - Page numbers: **lowercase Roman numerals** (`i, ii, iii, ...`), centered in footer.
  - **No header** on cover page, front pages, Table of Contents, or Abstract (`rules.pdf` p. 2).
- **Main Body (Chapter 1 through References & Appendices):**
  - Page numbers: **Arabic numerals** (`1, 2, 3, ...`), centered or right-aligned in footer (only integer).
  - **Header:** `MCA, Kantipur City College, Kathmandu` (`Times New Roman`, `12 pt`, Centered).
  - **Footer:** Left = Dissertation title (`Mitigating Information Loss in Educational Videos...`), Right = Page number (`Times New Roman`, `12 pt`).

---

## 4. Arrangement of Contents (`rules.pdf` + CV/ML Reference)
1. **Cover Page** (PU Logo, `PURBANCHAL UNIVERSITY`, `KANTIPUR CITY COLLEGE`, `Thesis No. MCA [025-3-3-05754-2022]`, Title in BLOCK LETTERS, `IN PARTIAL FULFILLMENT OF THE REQUIREMENT FOR THE DEGREE OF MASTER OF COMPUTER APPLICATION (MCA)`, `Submitted By`, `December 2026`)
2. **Title / Inner Cover Page** (includes Thesis Supervisor name & designation)
3. **Declaration** (signed originality statement by Sagar Thapa)
4. **Supervisor's Recommendation**
5. **Letter of Approval** (Supervisor + External Examiner)
6. **Certificate from Department** (Kantipur City College letterhead, Program Coordinator / Vice-Principal)
7. **Acknowledgment**
8. **Abstract** (+ `Keywords`)
9. **Table of Contents**
10. **List of Figures** (`Figure X.Y: Title ........ Page`)
11. **List of Tables** (`Table X.Y: Title ........ Page`)
12. **List of Abbreviations** (alphabetical `Abbreviation` | `Full Form` table)
13. **Chapters 1–7 (CV/ML Reference Structure — matches Girija reference thesis):**
    - **Chapter 1: Introduction** (Background, Statement of the Problem — *two-sided information loss* per `core_research_thesis.md`, Significance, Rationale, Scope and Limitations, Research Questions, Objectives, Organization of the Thesis)
    - **Chapter 2: Literature Review** (Thematic/chronological review of prior frame-selection & video-summarization work, Comparative Analysis Table, Identification of Research Gap, Alignment with Current Study)
    - **Chapter 3: Research Methodology** (Research Design, Primary Dataset Collection from YouTube across `Slides`/`Math`/`Coding`, Frame Extraction & FPS, 3-Level Manual Curation Protocol & Cumulative Information Preservation Policy, Active 3-Level Architecture `L1 → L2 → L3`, Feature Engineering, Classical & Sequential Model Families, Leakage-Free `StratifiedGroupKFold` Protocol, Evaluation Metrics: Recall/F2 for content preservation, Precision/Compression for noise reduction)
    - **Chapter 4: System Design and Architecture** (Design Objectives tied to `core_research_thesis.md`, High-Level `L1 → L2 → L3` Architecture Diagram, Design Decisions & Rejected Alternatives [crop-free, grouping-independent], Research Lab vs. Live Inference Mode Separation, `sessions/` & `datasets/` Storage Schema, Activity/Sequence Diagrams, Hardware & Software Requirements)
    - **Chapter 5: System Implementation** (Preprocessing & Frame Extraction, L1 Inference Optimization, L2 & L3 Training Pipeline, Interactive Streamlit Research Lab, End-to-End Live Inference Web App & Session History, Pseudo-code)
    - **Chapter 6: Results and Discussion** (Experimental Setup, Functional/Integration Testing Tables, L1/L2/L3 Quantitative Results, Feature-Family Ablations, Classical vs. Sequential `GRU`/`BiGRU`/`LSTM`/`BiLSTM` Comparison, Domain-Specific & Cross-Domain Analysis, Truncated-Clip Stress Tests, End-to-End `L1 → L2 → L3` Compression vs. Information-Retention Analysis, Confusion Matrices & Plots, Qualitative Visual Validation, Research Questions Discussion, Comparison with Prior Studies)
    - **Chapter 7: Conclusion and Future Work** (Summary, Key Contributions, Achievement of Objectives, Practical Implications, Future Work, Final Conclusion)
14. **References**
15. **Appendices** (UI Screenshots, Sample Keyframe Outputs, Glossary)

---

## 5. Voice, Figures, Tables & Citation Rules
- **Academic Voice (`rules.pdf` p. 3):**
  - **Strictly third-person** throughout Chapters 1–7 (`"this study"`, `"the author"`, `"the proposed system"`).
  - **Zero first-person pronouns** (`I`, `we`, `us`, `our`) anywhere outside Declaration/Acknowledgment.
- **Figures:**
  - Centered on page.
  - **Caption BELOW the figure**, centered, `Times New Roman`, `10 pt` (italic/bold per `rules.pdf` / reference PDF: `Figure 4.1: Hierarchical 3-Tier Frame Selection Architecture`).
- **Tables:**
  - Centered on page, clean gridlines, bold header row.
  - **Caption ABOVE the table**, right-justified (per `rules.pdf` p. 1) or centered-italic matching reference (`Table 6.1: ...` — keep consistent across the entire document).
- **References (`rules.pdf` p. 2 & Girija CV/ML reference):**
  - IEEE-style numbered citations `[1]`, `[2]` in text, ordered in **References** (`Times New Roman`, `12 pt`, `1.5` line spacing):
    - `[N] A. Author and B. Author, “Article Title,” Journal/Conference Name, vol. X, no. Y, pp. Z1–Z2, Year. [Online]. Available: https://...`
  - Publication / journal / book title in *Italics*.
  - Only cite real, verified papers and real experimental numbers observed in this project.
- **Binding (Physical Submission):**
  - Tape binding for initial submission; Black Hard binding after defense.

