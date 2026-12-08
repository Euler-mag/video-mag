# VISVESVARAYA TECHNOLOGICAL UNIVERSITY

“Jnana Sangama”, Belagavi - 590 018, Karnataka, INDIA


> *[INSERT VTU EMBLEM HERE]*

**A MINI PROJECT REPORT ON**

**“VIDEOMAG: REAL-TIME GPU-ACCELERATED VIDEO MAGNIFICATION, PULSE-GUIDED rPPG COLOR PROCESSING, AND MACHINE LEARNING VIBRATION DIAGNOSTICS”**

Submitted in partial fulfillment of the requirements for the award of the degree of
BACHELOR OF ENGINEERING
IN
COMPUTER SCIENCE AND ENGINEERING (ARTIFICIAL INTELLIGENCE & MACHINE LEARNING)

Submitted by

| Student Name | USN |
| --- | --- |
| [STUDENT NAME 1] | [1GA23CI001] |
| [STUDENT NAME 2] | [1GA23CI002] |
| [STUDENT NAME 3] | [1GA23CI003] |
| [STUDENT NAME 4] | [1GA23CI004] |

Under the Guidance of

**[Prof. GUIDE NAME]**

Assistant Professor, Department of CSE (AI & ML)


> *[INSERT GAT 25-YEARS LOGO HERE]*

**Department of Computer Science and Engineering (AI & ML)**

**GLOBAL ACADEMY OF TECHNOLOGY**

(Autonomous Institute, Affiliated to VTU, Belagavi)

Rajarajeshwarinagar, Bengaluru - 560 098

**2026 – 2027**


---

# GLOBAL ACADEMY OF TECHNOLOGY

(Autonomous Institute, Affiliated to VTU, Belagavi)

Rajarajeshwarinagar, Bengaluru - 560 098

**Department of Computer Science and Engineering (AI & ML)**


> *[INSERT GAT LOGO HERE]*

## CERTIFICATE

This is to certify that the Mini Project work entitled “VIDEOMAG: REAL-TIME GPU-ACCELERATED VIDEO MAGNIFICATION, PULSE-GUIDED rPPG COLOR PROCESSING, AND MACHINE LEARNING VIBRATION DIAGNOSTICS” is a bonafide work carried out by [STUDENT NAME 1] ([USN 1]), [STUDENT NAME 2] ([USN 2]), [STUDENT NAME 3] ([USN 3]), and [STUDENT NAME 4] ([USN 4]), in partial fulfillment for the award of the degree of Bachelor of Engineering in Computer Science and Engineering (Artificial Intelligence & Machine Learning) of Visvesvaraya Technological University, Belagavi, during the academic year 2026–2027. It is certified that all corrections and suggestions indicated for Internal Assessment have been incorporated in the report deposited in the departmental library. The mini project report has been approved as it satisfies the academic requirements in respect of the Mini Project work prescribed for the said degree.

| Signature of Guide | Signature of HOD | Signature of Principal |
| --- | --- | --- |
|   [Prof. GUIDE NAME] Assistant Professor Dept. of CSE (AI & ML) GAT, Bengaluru |   Dr. Chandramma R Professor & Head Dept. of CSE (AI & ML) GAT, Bengaluru |   Dr. S. B. Bhanu Prashanth Principal Global Academy of Technology Bengaluru |

**External Viva-Voce**

| Name of the Examiners | Signature with Date |
| --- | --- |
| 1. ____________________________________ | ________________________ |
| 2. ____________________________________ | ________________________ |


---

# GLOBAL ACADEMY OF TECHNOLOGY

**Department of Computer Science and Engineering (AI & ML)**

Rajarajeshwarinagar, Bengaluru - 560 098

## DECLARATION

We, the students of the Department of Computer Science and Engineering (Artificial Intelligence & Machine Learning), Global Academy of Technology, Bengaluru, hereby declare that the Mini Project work entitled “VIDEOMAG: REAL-TIME GPU-ACCELERATED VIDEO MAGNIFICATION, PULSE-GUIDED rPPG COLOR PROCESSING, AND MACHINE LEARNING VIBRATION DIAGNOSTICS” has been independently carried out by us under the supervision and guidance of [Prof. GUIDE NAME], Assistant Professor, Department of CSE (AI & ML), Global Academy of Technology, Bengaluru, in partial fulfillment of the requirements for the award of the degree of Bachelor of Engineering by Visvesvaraya Technological University, Belagavi, during the academic year 2026–2027.

We further declare that the matter embodied in this report has not been submitted previously to any other University or Institution for the award of any degree or diploma, and that all software benchmarks, experimental results, and limitations reported herein reflect genuine executions of our implemented system.

| Sl. No. | Student Name | USN | Signature |
| --- | --- | --- | --- |
| 1 | [STUDENT NAME 1] | [1GA23CI001] |  |
| 2 | [STUDENT NAME 2] | [1GA23CI002] |  |
| 3 | [STUDENT NAME 3] | [1GA23CI003] |  |
| 4 | [STUDENT NAME 4] | [1GA23CI004] |  |

Place: Bengaluru
Date: ________________


---


# ABSTRACT

Subtle temporal variations in everyday video—such as subpixel mechanical vibrations on rotating motors and motorcycles or micro-scale skin reflectance changes driven by peripheral blood circulation—lie well below the threshold of human visual perception. Existing video magnification tools typically operate as offline MATLAB prototypes or simple linear color filters that conflate physiological signals with ambient flicker, lack non-contact frequency metrology, and offer no machine learning (ML) fault diagnostics.

This project presents VideoMag, an end-to-end real-time video magnification, non-contact vibration analysis, and ML diagnostics platform built with a Python FastAPI backend, PyTorch CUDA acceleration on an NVIDIA RTX 4060 Laptop GPU, a React 19 + Vite frontend, and a live Android USB/ADB/scrcpy capture pipeline. VideoMag integrates three signal-processing and AI pillars: (1) Real-time GPU-accelerated motion and color magnification spanning Linear Eulerian Video Magnification (EVM), CUDA Riesz-pyramid phase magnification, and a novel Multi-Patch POS/CHROM Pulse-Guided rPPG color magnification engine with 4-factor signal-quality gating and hue-preserving soft clipping; (2) Dual-method non-contact vibration metrology combining a cancellable live frequency band sweep (Method A) with a hybrid coarse Normalized Cross-Correlation and 4-iteration inverse-compositional Lucas-Kanade subpixel tracker (Method B) featuring stationary reference camera-shake subtraction and timestamp-resampled Welch FFT; and (3) An on-device ML Diagnostics suite operating on 14 engineered time-frequency features per sliding window using a Denoising Bottleneck Autoencoder (14→8→3→8→14) for unsupervised anomaly detection, a time-blocked Softmax MLP (14→16→C) for operating-state classification with permutation feature importance, and a 2D STFT spectrogram with deterministic K-Means++ operating regime discovery. Safe AI-assisted tuning is provided via a locked-down 4-tool Model Context Protocol (MCP) stdio server protected by optimistic revision locking (HTTP 409).

Verification across 36 automated backend pytest suites, frontend static linting, production builds, and empirical ground-truth benchmarks demonstrates 98.0 FPS 720p CUDA pulse-guided throughput (10.7× faster than CPU), ~155× ambient flicker reduction relative to Linear Color EVM (30.5:1 pulse-to-flicker ratio), ≤0.003 px subpixel tracking accuracy, 0.0% false-positive rate with 100.0% fault detection on the Denoising Autoencoder, 100.0% holdout accuracy and macro-F1 on the 3-class MLP classifier, and 0.742 silhouette separation on two-stage speed-ramp clustering.

**Keywords: **Eulerian Video Magnification, Riesz Pyramid, Remote Photoplethysmography (rPPG), POS, CHROM, Subpixel Lucas-Kanade Tracking, Welch FFT, Denoising Autoencoder, Softmax MLP, STFT, K-Means++, Model Context Protocol (MCP).


---


# ACKNOWLEDGEMENT

The satisfaction and euphoria that accompany the successful completion of any engineering endeavor would be incomplete without expressing heartfelt gratitude to the individuals whose constant guidance, encouragement, and institutional support made this project possible.

We express our sincere gratitude to Dr. S. B. Bhanu Prashanth, Principal, Global Academy of Technology, Bengaluru, for providing a conducive academic environment and state-of-the-art laboratory facilities.

We are deeply indebted to Dr. Chandramma R, Professor and Head, Department of Computer Science and Engineering (AI & ML), Global Academy of Technology, Bengaluru, for her visionary leadership, continuous encouragement, and valuable institutional support throughout the course of this mini project.

We extend our warm appreciation to our Mini Project Coordinators, Prof. Saranya Babu and Prof. Nishchal Narayan S, Department of CSE (AI & ML), for their structured reviews, constructive feedback, and timely coordination during every evaluation milestone.

We express our deepest gratitude to our project guide, [Prof. GUIDE NAME], Assistant Professor, Department of CSE (AI & ML), for constant mentorship, technical insights, and patient review of our algorithms, experimental validation, and documentation.

Finally, we thank all faculty members and technical staff of the Department of CSE (AI & ML), our parents, and our friends for their unwavering moral support throughout the development of VideoMag.


---


# TABLE OF CONTENTS

| Section | Title | Description |
| --- | --- | --- |
| Front Matter | Certificate, Declaration, Abstract, Acknowledgement | Institutional certification & overview |
| Chapter 1 | Introduction | Background, Problem Statement, Objectives, Applications, Outline |
| Chapter 2 | Literature Survey | Existing Systems (Table 2.1) & Research Gaps |
| Chapter 3 | System Requirement Specification | Functional, Non-Functional, Hardware & Software Specs |
| Chapter 4 | System Design | Architecture, Modules, DFDs (L0/L1), Closed-Loop Pipeline & Math |
| Chapter 5 | Implementation | Workflow, Implementation Steps, Pseudocode & Verbatim Code |
| Chapter 6 | Testing | Testing Strategy, 36 Automated Test Cases, Metrics & Procedure |
| Chapter 7 | Results | Output Visualizations (Figs 7.1–7.6), Benchmarks & Analysis |
| Chapter 8 | Conclusion | Summary of Contributions & Future Enhancements |
| References | Bibliography | Peer-Reviewed Research Papers & Open-Source Tools |
| Annexure A–D | Plagiarism Reports, SDG Mapping, CO–PO–PSO | Compliance templates, SDG & Outcome Attainment |


---


# LIST OF FIGURES

| Figure No. | Figure Title |
| --- | --- |
| Figure 4.1 | VideoMag System Architecture |
| Figure 4.2 | Data Flow Diagram — Level 0 (Context Diagram) |
| Figure 4.3 | Data Flow Diagram — Level 1 (Subsystem Decomposition) |
| Figure 4.4 | Closed-Loop Live Processing, Revision-Guarded MCP Control & ML Pipeline |
| Figure 5.1 | End-to-End Implementation & Verification Workflow |
| Figure 7.1 | Live Original vs. Amplified Preview with Target ROI and Method A Live Band Sweep |
| Figure 7.2 | Method B Welch Spectrum with Camera-Shake Cancellation, H/V Displacement, and In-Plane Orbit |
| Figure 7.3 | Pulse-Guided rPPG (POS/CHROM) vs. Linear Color EVM Flicker Rejection Benchmark |
| Figure 7.4 | ML Diagnostics — Unsupervised Denoising Autoencoder Anomaly Detection Dashboard |
| Figure 7.5 | ML Diagnostics — 3-Class Softmax MLP Confusion Matrix, Feature Importance & STFT K-Means++ |
| Figure 7.6 | Comparative System Benchmarks: 720p CPU vs. CUDA Throughput, Subpixel Error & ML Accuracy |


---


# LIST OF TABLES

| Table No. | Table Title |
| --- | --- |
| Table 2.1 | Comparative Summary of Literature Survey |
| Table 3.1 | Functional Requirements Specification |
| Table 3.2 | Non-Functional Requirements Specification |
| Table 3.3 | Hardware Requirements |
| Table 3.4 | Software Requirements |
| Table 4.1 | System Modules and Responsibilities |
| Table 4.2 | Level 0 DFD External Entities and Data Flows |
| Table 4.3 | Level 1 DFD Internal Subsystems and Data Flows |
| Table 6.1 | Types of Testing Employed in VideoMag |
| Table 6.2 | Unit & Integration Test Cases — Capture, EVM, Session & Recording |
| Table 6.3 | Unit & Benchmark Test Cases — Pulse-Guided rPPG Color Magnification |
| Table 6.4 | Unit & Protocol Test Cases — Method A/B Vibration Analysis & MCP Guardrails |
| Table 6.5 | ML Diagnostics, Linting & End-to-End UI Verification Test Cases |
| Table 6.6 | Summary of Key Performance Metrics |
| Table 7.1 | Consolidated Experimental Results Across All Subsystems |
| Table C.1 | Sustainable Development Goals (SDG) Alignment Matrix |
| Table D.1 | CO–PO–PSO Mapping Matrix |
| Table D.2 | Justification of CO–PO–PSO Mappings |


# CHAPTER 1: INTRODUCTION


## 1.1 Introduction

Digital video cameras capture far more physical information than the human visual system can directly perceive. Micro-scale mechanical oscillations on motors, brackets, and vehicle frames typically span fractions of a pixel in amplitude, while peripheral blood perfusion modulates human skin reflectance by less than one percent per cardiac cycle. Making these invisible temporal phenomena both visually observable and quantitatively measurable without attaching physical accelerometers or optical contact probes unlocks low-cost, non-contact inspection across mechanical engineering, predictive maintenance, and biomedical research.

Eulerian Video Magnification (EVM) pioneered the spatio-temporal decomposition of video streams to reveal subtle motion and color changes, followed by phase-based steerable and Riesz pyramid formulations that resist noise amplification. Simultaneously, remote photoplethysmography (rPPG) methods such as CHROM and Plane-Orthogonal-to-Skin (POS) demonstrated how pulse-induced chromatic variations can be separated from specular reflection and ambient illumination flicker. Yet bridging these computer-vision algorithms with real-time GPU execution, subpixel frequency metrology, and machine learning (ML) fault diagnostics inside a single interactive workbench remains a major practical challenge.

VideoMag addresses this gap by combining live Android smartphone USB video ingestion (via ADB, scrcpy, and FFmpeg), GPU-accelerated Eulerian, Riesz-phase, and Multi-Patch POS/CHROM pulse-guided magnification on an NVIDIA RTX 4060 Laptop GPU, subpixel Lucas-Kanade vibration spectrum analysis with camera-shake subtraction, and an integrated PyTorch CUDA ML Diagnostics suite (Denoising Autoencoder anomaly detection, time-blocked Softmax MLP operating-state classification, and STFT + K-Means++ regime clustering), together with a revision-guarded 4-tool Model Context Protocol (MCP) server for safe AI-assisted parameter tuning.


## 1.2 Problem Statement

Conventional video magnification implementations suffer from four compounding limitations that prevent practical engineering and physiological inspection:

- **Flicker and Artifact Contamination in Color Magnification: **Linear color EVM amplifies all temporal intensity variations within a passband indiscriminately, causing ambient room lighting flicker and subtle camera motion to completely overwhelm true skin-perfusion signals.
- **Absence of Non-Contact Vibration Metrology: **Visual magnification alone reveals where motion occurs, but does not produce quantitative subpixel displacement traces, camera-shake-cancelled Welch spectra, RPM readouts, or multi-speed comparison CSVs.
- **Lack of Automated ML Fault Diagnostics: **Even when displacement traces are extracted, operators must manually inspect plots to determine whether a machine has deviated from healthy baseline vibration behavior or transitioned across operating regimes.
- **Real-Time Throughput and Safe Automation Gaps: **CPU-only pyramid and rPPG pipelines fall well below 30 FPS at 720p, and allowing autonomous AI assistants to tune live parameters without optimistic concurrency locks risks silently overwriting operator adjustments.

## 1.3 Objectives

- Engineer a low-latency live capture pipeline supporting Android USB cameras (Galaxy S24 via ADB + scrcpy + FFmpeg), synthetic deterministic demo signals, and uploaded 30–240 FPS clips with timestamped original-frame recording.
- Implement GPU-accelerated (CUDA) and CPU video magnification spanning Linear EVM, Riesz-pyramid phase magnification, offline steerable-pyramid phase magnification, and Multi-Patch POS/CHROM Pulse-Guided rPPG color magnification with 4-factor quality gating and hue-preserving soft limiting.
- Build dual-method non-contact vibration frequency measurement: Method A (cancellable live band sweep) and Method B (coarse NCC + 4-iteration inverse-compositional Lucas-Kanade subpixel tracking with 1D aperture conditioning, reference ROI shake subtraction, and Welch PSD estimation).
- Develop an interactive PyTorch CUDA (with exact NumPy fallback) ML Diagnostics engine on 14 windowed vibration features for unsupervised Denoising Autoencoder anomaly detection, supervised time-blocked Softmax MLP fault classification, and 2D STFT + K-Means++ regime discovery.
- Expose a locked-down 4-tool stdio MCP server protected by localhost-only binding, rate limiting, and optimistic revision locking (HTTP 409 on stale writes), validated by a comprehensive automated test suite.

## 1.4 Applications

- Non-contact structural and rotating-machinery vibration inspection (motors, cooling fans, bearings, motorcycle engines/frames) where mounting physical accelerometers is impractical or intrusive.
- Early anomaly detection and operating-state monitoring on rotating assemblies by training compact Denoising Autoencoders on healthy baseline recordings.
- Qualitative visualization of subtle skin reflectance variations associated with peripheral blood circulation in controlled lighting for computer-vision research and educational demonstrations (explicitly non-medical).
- AI-assisted laboratory instrumentation where an LLM inspects live frequency sweeps and bounded preview frames through a safe, auditable MCP guardrail layer.

## 1.5 Project Report Outline

The remainder of this report is organized as follows: Chapter 2 reviews foundational literature in video magnification, rPPG, optical subpixel tracking, and vibration ML, identifying key research gaps. Chapter 3 specifies functional, non-functional, hardware, and software requirements. Chapter 4 details the system architecture, modular breakdown, Level 0 and Level 1 Data Flow Diagrams, closed-loop processing pipeline, and mathematical formulations. Chapter 5 presents the implementation workflow, algorithms, engineering fixes, and verbatim code excerpts. Chapter 6 covers unit, integration, protocol, and benchmark testing across 36 automated test cases. Chapter 7 analyzes empirical figures, performance benchmarks, and verified outcomes. Chapter 8 concludes the work and outlines future enhancements, followed by the Bibliography and Annexures A–D.


---


# CHAPTER 2: LITERATURE SURVEY


## 2.1 Existing Systems

VideoMag builds upon peer-reviewed foundations spanning computational photography, remote physiological signal extraction, subpixel optical metrology, and machine learning condition monitoring. Six representative lines of prior work were surveyed to inform our architectural and algorithmic decisions:


### 1. Eulerian Video Magnification (Wu et al., ACM SIGGRAPH 2012)

Wu et al. introduced Eulerian Video Magnification (EVM), decomposing video frames into spatial Laplacian or Gaussian pyramids, applying temporal bandpass filters to every spatial scale, multiplying the filtered band by an amplification factor α, and adding the amplified signal back to the source video. While computationally simple and effective for color amplification, linear EVM relies on a first-order Taylor approximation that breaks down at large gains, amplifying sensor noise linearly alongside motion and amplifying ambient lighting flicker indiscriminately alongside skin-color changes.


### 2. Phase-Based Video Motion Processing (Wadhwa et al., ACM SIGGRAPH 2013)

Wadhwa et al. replaced linear intensity amplification with local phase manipulation in complex steerable pyramids. Because spatial translations correspond directly to phase shifts in complex subbands, amplifying temporally bandpass-filtered phase differences supports substantially larger magnification factors with far lower noise amplification than linear EVM. However, full multi-orientation complex steerable pyramids are computationally expensive and typically restricted to offline video processing.


### 3. Riesz Pyramids for Fast Phase-Based Magnification (Wadhwa et al., ICCP 2014)

To achieve near-real-time phase magnification, Wadhwa et al. proposed replacing overcomplete steerable pyramids with an approximate Riesz transform applied to a lightweight Laplacian pyramid. Requiring only two 3-tap finite-difference filters per pyramid level to estimate local phase and orientation, Riesz pyramids enable real-time GPU execution while preserving superior noise immunity over linear EVM.


### 4. Chrominance (CHROM) and Plane-Orthogonal-to-Skin (POS) rPPG (De Haan & Jeanne 2013; Wang et al. 2017)

In remote photoplethysmography, De Haan and Jeanne (IEEE TBME 2013) proposed CHROM, projecting normalized RGB traces onto orthogonal chrominance combinations to cancel specular motion reflections. Wang et al. (IEEE TBME 2017) introduced POS (Plane-Orthogonal-to-Skin), defining a skin-tone-invariant projection plane with sliding-window overlap-add normalization that isolates pulsatile hemoglobin absorption from illumination intensity changes. Both methods extract 1D pulse waveforms rather than directly reconstructing amplified 2D video frames.


### 5. Spatio-Temporal rPPG Consistency in FakeCatcher (Ciftci et al., IEEE TPAMI 2020)

Ciftci et al. demonstrated in Intel's FakeCatcher that genuine biological blood circulation exhibits coherent spatio-temporal rPPG signatures across multiple facial skin patches, whereas synthetic deepfakes lack inter-patch coherence. Although FakeCatcher performs binary deepfake classification rather than video magnification, its insight—that multi-patch spatial coherence and chrominance purity are essential to distinguish genuine pulse signals from in-band noise—directly motivated VideoMag's 4-factor quality gate.


### 6. Optical Subpixel Tracking and ML Vibration Condition Monitoring (Lucas & Kanade 1981; Welch 1967; Industrial Autoencoder/MLP Diagnostics)

Inverse-compositional Lucas-Kanade (LK) image alignment estimates subpixel translations by minimizing intensity residuals along precomputed template gradients, while Welch's overlapped segmented periodogram provides low-variance power spectral density (PSD) estimation. Recent predictive-maintenance literature pairs windowed time-frequency vibration features (RMS, peak-to-peak, crest factor, kurtosis, spectral centroid, band energy ratios) with bottleneck autoencoders for zero-fault-label anomaly detection and compact neural classifiers for multi-state fault identification.


**Table 2.1: Comparative Summary of Literature Survey**

| Ref. / System | Core Technique | Strengths | Limitations Addressed by VideoMag |
| --- | --- | --- | --- |
| Wu et al. (2012) Linear EVM | Gaussian/Laplacian pyramid + temporal IIR bandpass | Simple, fast, handles both motion and color | Amplifies noise & lighting flicker equally; no quality gating or metrology |
| Wadhwa et al. (2013) Steerable Phase | Complex steerable pyramid temporal phase filtering | High SNR and large motion gain without artifacts | Computationally heavy; unsuitable for live 30–60 FPS video |
| Wadhwa et al. (2014) Riesz Pyramid | Approximate Riesz transform on Laplacian pyramid | Fast phase-based motion suitable for real-time GPU | Motion-focused only; lacks rPPG color path, tracking & ML |
| De Haan (2013) & Wang (2017) CHROM/POS | Normalized RGB orthogonal projection + overlap-add | Strong rejection of specular motion & flicker | Outputs 1D pulse traces only; does not render magnified video |
| Ciftci et al. (2020) FakeCatcher | Multi-patch spatio-temporal rPPG consistency | Proves multi-patch coherence separates real pulse | Classification-only deepfake detector; no video reconstruction |
| Vision Metrology & ML Condition Monitoring | Subpixel template tracking + Welch FFT + AE/MLP | Non-contact spectrum + automated fault scoring | Rarely unified with live magnification, shake subtraction & MCP |


## 2.2 Research Gaps

- Standalone video magnification frameworks amplify pixels visually without verifying whether a color oscillation originates from genuine physiological chrominance changes or ambient LED/fluorescent lighting flicker.
- rPPG algorithms (POS and CHROM) extract reliable 1D pulse references but lack a spatially localized, glare-aware, hue-safe 2D reconstruction pipeline capable of running at 60+ FPS on consumer GPUs.
- Non-contact camera vibration trackers frequently suffer from 1D straight-edge aperture drift and handheld/tripod camera shake, corrupting low-frequency spectral peaks unless reference subtraction and gradient conditioning are enforced.
- Few open-source platforms unify real-time GPU magnification, calibrated subpixel FFT metrology, and on-device neural ML diagnostics (anomaly detection, state classification, regime clustering) behind a safe, revision-locked AI control protocol.
**Overall Research Gap: **Consequently, there is a clear need for an integrated, GPU-accelerated system that couples scientifically honest pulse-guided magnification with subpixel vibration metrology, compact PyTorch ML diagnostics, and guardrailed MCP automation.


---


# CHAPTER 3: SYSTEM REQUIREMENT SPECIFICATION


## 3.1 Functional Requirements


**Table 3.1: Functional Requirements Specification**

| Req. ID | Category | Functional Requirement Description |
| --- | --- | --- |
| FR-01 | Live Ingestion | Capture live video from an Android device over USB (ADB + scrcpy + FFmpeg) at selectable 15/20/24/30/60 FPS, or switch seamlessly to a deterministic synthetic 1.2 Hz demo source. |
| FR-02 | Magnification | Support live and offline Motion magnification (Linear EVM CPU/CUDA, Riesz Phase CUDA, Offline Steerable Phase) and Color magnification (Linear EVM and Multi-Patch POS/CHROM Pulse-Guided rPPG). |
| FR-03 | Pulse Quality | Compute a 4-factor rPPG quality score (spectral SNR, chrominance purity, multi-patch coherence, POS-vs-CHROM agreement), automatically gate gain on weak/flicker signals, and prevent RGB clipping via hue-safe soft limiting. |
| FR-04 | Recording | Record timestamped original-only MP4 clips accompanied by monotonic arrival-time CSVs and JSON metadata, or optional side-by-side backup MP4s, without stalling the live preview thread. |
| FR-05 | Method A Sweep | Perform a cancellable live frequency band sweep measuring net settled band-passed motion over (Target ROI − Reference ROI), automatically aborting if external settings change mid-sweep. |
| FR-06 | Method B Metrology | Track target and stationary reference ROIs on recorded/uploaded videos (including 30–240 FPS slow-motion clips) with subpixel accuracy, compute shake-cancelled Welch FFT spectra, H/V traces, orbits, and multi-RPM CSV reports. |
| FR-07 | ML Diagnostics | Extract 14 windowed time-frequency features from Method B traces and execute: (a) Denoising Autoencoder anomaly detection, (b) time-blocked Softmax MLP fault classification, and (c) 2D STFT + K-Means++ regime discovery. |
| FR-08 | MCP Guardrails | Expose exactly 4 stdio MCP tools (get_session_status, get_preview_samples, set_preview_settings, run_band_sweep) bound strictly to localhost with rate limits, audit logging, and HTTP 409 stale-revision protection. |


## 3.2 Non-Functional Requirements


**Table 3.2: Non-Functional Requirements Specification**

| Req. ID | Attribute | Target Specification |
| --- | --- | --- |
| NFR-01 | Real-Time Performance | Live CUDA magnification and LivePulse rPPG must exceed 30 FPS (targeting ≥60 FPS) at 1280×720 on an RTX 4060 Laptop GPU. |
| NFR-02 | Metrology Accuracy | Subpixel optical tracker error must remain ≤0.01 px across multi-pixel shifts without 1D straight-edge drift; Welch FFT must recover peak frequencies within ±0.25 Hz. |
| NFR-03 | Memory Safety | Offline pulse-guided processing must stream arbitrary-length uploaded clips using memory-mapped buffers (float32 memmap) rather than loading uncompressed frames into RAM. |
| NFR-04 | Security & Safety | MCP server must provide zero shell, filesystem, or capture-source mutation tools; every settings mutation requires optimistic revision matching (HTTP 409 on conflict). |
| NFR-05 | Portability | Backend must gracefully fall back from PyTorch CUDA (.venv-gpu) to pure NumPy/OpenCV CPU (.venv) with identical API schemas and deterministic outputs. |
| NFR-06 | Usability & Clarity | Frontend must provide pure SVG interactive charts, clear non-medical/pixel-unit disclaimers, weak-signal status indicators, and audit logs of operator vs. AI changes. |


## 3.3 Hardware Requirements


**Table 3.3: Hardware Requirements**

| Component | Development & Verification System | Minimum Requirement |
| --- | --- | --- |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, CUDA 12.8) | CPU-only fallback supported (reduced live FPS) |
| Processor | x86_64 Multi-Core Laptop CPU (12+ logical threads) | Quad-core 64-bit CPU (2.0 GHz+) |
| RAM | 16 GB DDR5 System Memory | 8 GB RAM |
| Storage | NVMe SSD (≥10 GB free for recordings & CUDA venv) | 5 GB free disk space |
| Camera Input | Samsung Galaxy S24 over USB-C (ADB + scrcpy) | Any Android 12+ USB phone or uploaded MP4/MOV |


## 3.4 Software Requirements


**Table 3.4: Software Requirements**

| Layer | Technology / Version | Role in VideoMag |
| --- | --- | --- |
| Operating System | Linux (Fedora KDE Plasma) | Host workstation environment |
| Backend Runtime | Python 3.12, FastAPI, Uvicorn, Pydantic v2 | REST API, MJPEG streaming, async background jobs |
| Signal & Vision | OpenCV (cv2), NumPy, SciPy (Butterworth SOS, Welch, STFT) | Pyramids, NCC/LK tracking, rPPG, FFT, ECC alignment |
| GPU & ML Stack | PyTorch 2.11.0+cu128 (.venv-gpu) & NumPy fallback (.venv) | CUDA EVM/Riesz/Pulse ops, Denoising AE, Softmax MLP |
| Video Ingestion | ADB, scrcpy, FFmpeg | Low-latency Android camera stream & H.264 MP4 muxing |
| Frontend Stack | React 19, Vite 8, Oxlint, Custom SVG Charts | Interactive Live, Video, Vibration & ML Diagnostics UI |
| AI Integration | Model Context Protocol SDK (mcp==2.3.0), httpx | 4-tool stdio MCP server for safe AI tuning |
| Testing Suite | pytest (36 automated tests), headless browser verification | Automated regression, accuracy & end-to-end validation |


---


# CHAPTER 4: SYSTEM DESIGN


## 4.1 Design Overview

VideoMag is designed around a clean separation of concerns between deterministic real-time video acquisition, stateful per-frame magnification engines, non-blocking disk recording, offline subpixel vibration metrology, on-device ML diagnostics, and a browser-plus-MCP presentation tier. Crucially, the system enforces a strict metrology rule: live magnification is intended for visual discovery and previewing, whereas quantitative vibration frequencies, displacements, and ML features are always extracted from unmagnified original frames with monotonic frame timestamps so temporal filter artifacts never corrupt scientific measurements.


## 4.2 System Architecture

Figure 4.1 illustrates the complete ten-component architecture of VideoMag. Video frames enter on the left from one of three sources: a USB-connected Android camera via scrcpy → MKV FIFO → FFmpeg, a deterministic 1.2 Hz synthetic demo generator, or uploaded 30–240 FPS clips. The central FastAPI backend (127.0.0.1:8000) hosts the Live Session & Magnification Engine, Async Recorder, Method A Sweep Controller, Method B Vibration & Offline Job Worker, and ML Diagnostics Engine. Two clients interface with the backend on the right: the React 19 + Vite web UI (127.0.0.1:5173) and the locked-down stdio MCP server.


![Figure 4.1: VideoMag System Architecture](figures/fig4_1_architecture.png)
*Figure 4.1: VideoMag System Architecture*


## 4.3 System Modules


**Table 4.1: System Modules and Responsibilities**

| Module File | Subsystem | Key Responsibilities |
| --- | --- | --- |
| backend/app/capture.py | Live Ingestion | Manages ADB/scrcpy/FFmpeg phone pipeline, synthetic demo source, capture FPS control, and thread-safe frame loop. |
| backend/app/evm.py backend/app/evm_cuda.py | Linear EVM (CPU/CUDA) | Gaussian/Laplacian pyramid construction, causal Butterworth bandpass filtering, and gain reconstruction on CPU or PyTorch CUDA. |
| backend/app/riesz_cuda.py backend/app/phase.py | Phase Magnification | CUDA Riesz pyramid real-time phase amplification and offline complex steerable pyramid magnification with zero-phase sosfiltfilt. |
| backend/app/pulse.py | Pulse-Guided rPPG | Multi-patch POS/CHROM extraction, 4-factor quality score, glare masking, offline float32 memmap regression, and LivePulse CPU/CUDA engines. |
| backend/app/recording.py | Timestamped Recorder | Background queue writer producing original-only MP4 + monotonic _timestamps.csv + _meta.json without blocking live preview. |
| backend/app/sweep.py | Method A Live Sweep | Cancellable band sweep scoring settled (Target ROI − Reference ROI) motion with mid-sweep revision-change abort guard. |
| backend/app/analysis.py | Method B Metrology | Coarse NCC + 4-iter inverse-compositional LK subpixel tracker, 1D aperture conditioning, reference shake subtraction, Welch FFT, orbit & CSV export. |
| backend/app/ml_diagnostics.py | ML Diagnostics Engine | 14-feature window extractor, Denoising Autoencoder (14→8→3→8→14), time-blocked Softmax MLP (14→16→C), STFT + K-Means++. |
| backend/app/main.py backend/mcp_server.py | API & MCP Guardrails | FastAPI REST/MJPEG endpoints, optimistic revision lock (HTTP 409), audit trail, and 4-tool rate-limited stdio MCP server. |
| frontend/src/*.jsx | Web Interface | Live Camera + ROI overlays, Process a Video (4-point polygon), Vibration Analysis, and ML Diagnostics pure-SVG dashboards. |


## 4.4 Data Flow Diagrams


### Level 0 Data Flow Diagram (Context Diagram)

At Level 0 (Figure 4.2), VideoMag operates as a single unified process mediating between four external entities: Camera/Video Sources, the Browser Operator, the AI Assistant via MCP, and persisted Reports & Artifacts.


**Table 4.2: Level 0 DFD External Entities and Data Flows**

| External Entity | Inputs to VideoMag | Outputs from VideoMag |
| --- | --- | --- |
| Camera / Video Source | Raw BGR live frames (15–60 FPS) or uploaded MP4/MOV clips | Capture FPS / device status signals |
| Operator (Browser UI) | Frequency band, gain, mode/method, Target/Reference ROIs, RPM tags, ML triggers | Live MJPEG original & amplified feeds, sweep results, FFT & ML SVG charts |
| AI Assistant (MCP) | Guarded tool requests with expected_revision & reason | Session status JSON, bounded JPEG samples (≤4), sweep summaries |
| Reports & Artifacts | Previously recorded clips & trace CSVs for ML/RPM comparison | Timestamped MP4s, _timestamps.csv, trace.csv, multi-RPM CSV reports |


![Figure 4.2: Data Flow Diagram — Level 0 (Context Diagram)](figures/fig4_2_dfd0.png)
*Figure 4.2: Data Flow Diagram — Level 0 (Context Diagram)*


### Level 1 Data Flow Diagram (Subsystem Decomposition)

Level 1 (Figure 4.3) decomposes Process 0.0 into seven cooperating subsystems, clearly separating the real-time visual preview/MCP control loop (Processes 1.0–4.0) from the unmagnified timestamped metrology and machine learning diagnostic pipeline (Processes 5.0–7.0).


**Table 4.3: Level 1 DFD Internal Subsystems and Data Flows**

| Process | Subsystem Name | Input Data | Output Data |
| --- | --- | --- | --- |
| 1.0 | Capture & Ingestion | USB scrcpy stream, demo signal, or upload | Raw BGR frames + arrival timestamps t_s |
| 2.0 | Magnification Processing | Raw BGR frames + active revision settings | Magnified preview frames + pulse quality metrics |
| 3.0 | Live Band Sweep (Method A) | Magnified/original ROI pixel differences | Band-by-band net motion score ranking |
| 4.0 | MCP Guardrail Layer | Stdio tool calls from AI client | Revision-checked HTTP requests to Processes 2.0 & 3.0 |
| 5.0 | Timestamped Recording | Unmagnified original frames + t_s | Original MP4 + _timestamps.csv + _meta.json |
| 6.0 | Subpixel Tracker & FFT (Method B) | Original MP4 + timestamps + Target/Ref ROIs | Subpixel trace.csv, Welch PSD, orbit & RPM summary |
| 7.0 | ML Diagnostics Engine | One or more trace.csv files + model config | Anomaly timeline/PCA, MLP confusion matrix, STFT regimes |


![Figure 4.3: Data Flow Diagram — Level 1 (Subsystem Decomposition)](figures/fig4_3_dfd1.png)
*Figure 4.3: Data Flow Diagram — Level 1 (Subsystem Decomposition)*


### Closed-Loop Live Processing, MCP Control & ML Pipeline

Figure 4.4 illustrates the five-step runtime execution loop. Every frame moves sequentially through acquisition, pyramid/rPPG processing, 4-factor quality gating and hue-safe soft clipping, live MJPEG streaming with asynchronous original-frame recording, and downstream subpixel FFT + ML diagnostics. Both human operators and MCP AI clients feed settings updates back to Step 02 via an optimistic concurrency revision counter that rejects stale concurrent writes with HTTP 409 Conflict.


![Figure 4.4: Closed-Loop Live Processing, Revision-Guarded MCP Control & ML Pipeline](figures/fig4_4_control_loop.png)
*Figure 4.4: Closed-Loop Live Processing, Revision-Guarded MCP Control & ML Pipeline*


## 4.5 Mathematical and Machine Learning Formulation


### 1. Canonical POS and CHROM rPPG Extraction with 4-Factor Quality Gating

Within each skin patch k ∈ {1,…,K}, per-frame masked RGB means c_k(t) = [R, G, B]^T are temporally normalized over a 1.6 s sliding window c̃_k(t) = c_k(t) / μ(c_k) to cancel multiplicative illumination scaling. The Plane-Orthogonal-to-Skin (POS) projection computes two orthogonal chrominance traces and combines them via standard-deviation tuning α:


`S1 = G̃ − B̃,    S2 = G̃ + B̃ − 2R̃,    h_POS(t) = S1 + (σ(S1) / σ(S2)) · S2`  (4.1)

Similarly, CHROM forms Xs = 3R̃ − 2G̃ and Ys = 1.5R̃ + G̃ − 1.5B̃ with h_CHROM(t) = −(Xf − (σ(Xf)/σ(Yf))·Yf). Because ambient lighting flicker can fall inside the 0.7–3.0 Hz cardiac passband, VideoMag computes a composite 4-factor quality score Q ∈ [0, 1] combining spectral SNR (Q_snr), multi-patch spatial coherence (Q_coh), POS-vs-CHROM cross-method agreement (Q_agr), and chrominance-to-luminance purity (Q_chrom) that penalizes purely achromatic intensity flicker:


`Q = clamp( (0.45·Q_snr + 0.30·Q_coh + 0.25·Q_agr) · Q_chrom , 0, 1 )`  (4.2)

Local pixel-grid filtered RGB variations ΔI(x,y,t) are regressed against the unit-variance pulse reference r(t) via local correlation β(x,y) = ⟨ΔI(x,y,·), r⟩ / (⟨r, r⟩ + ε), reconstructing only measured pulse-coherent skin color variations, modulated smoothly by Q and a hue-preserving soft limiter.


### 2. Hybrid Coarse NCC + Inverse-Compositional Lucas-Kanade Subpixel Tracking

To measure mechanical displacement across both subpixel (<0.05 px) and multi-pixel (>5 px) motions, Method B first locates the integer shift (dx0, dy0) via normalized cross-correlation (TM_CCOEFF_NORMED) with a tiny 2×10⁻³ quadratic spatial tie-breaker that suppresses drift along featureless 1D straight edges. Four inverse-compositional Lucas-Kanade iterations then refine subpixel displacement Δp = [Δx, Δy]^T using precomputed zero-mean template Sobel gradients (gx, gy) and a regularized Hessian H:


`Δp = H⁻¹ · Σ [gx, gy]^T · (I_warped(x; p) − T(x)),    x_net(t) = x_target(t) − x_ref(t)`  (4.3)

Subtracting the tracked stationary reference ROI trajectory x_ref(t) removes tripod or hand-held camera shake before uniform timestamp resampling and Welch power spectral density estimation.


### 3. Machine Learning Diagnostics (Denoising Autoencoder, Softmax MLP & K-Means++)

Method B subpixel traces are segmented into overlapping sliding windows (default 1.5 s window, 0.25 s hop), yielding a 14-dimensional physically interpretable feature vector z_w ∈ R^14 per window (RMS X/Y/radial, peak-to-peak, crest factor, kurtosis, dominant frequency, spectral peak power, spectral centroid, spectral entropy, low/mid/high band energy ratios, and X/Y anisotropy). Features are standardized using baseline mean μ and a physically floored scale s_j = max(σ_j, s_min,j) to prevent finite-sample kurtosis variance from causing false alarms on short healthy clips.

For unsupervised anomaly detection, a Denoising Bottleneck Autoencoder f_θ: R^14 → R^8 → R^3 → R^8 → R^14 with Tanh hidden activations is trained solely on healthy baseline windows corrupted with Gaussian noise ε ~ N(0, 0.15²I) using Adam (lr=0.025, weight_decay=10⁻⁴):


`L_AE(θ) = (1/N) Σ || f_θ(z_i + ε_i) − z_i ||₂²,    τ = μ_err + k · σ_err`  (4.4)

For supervised operating-state classification, a Softmax MLP (14→16→C) minimizes L2-regularized cross-entropy on a chronological time-blocked train/test split separated by an overlap guard gap (preventing sliding-window leakage), with permutation feature importance quantifying each feature's accuracy drop when shuffled. Unsupervised operating-regime discovery combines 2D STFT log-magnitude spectra with deterministic K-Means++ clustering evaluated via mean silhouette score.


## 4.6 Design Considerations and Guardrails

- Optimistic Concurrency Control: Every settings update carries an integer expected_revision; stale MCP or browser writes receive HTTP 409 Conflict instead of clobbering concurrent operator edits.
- Auditability & Bounded Bandwidth: Every settings mutation (operator or AI) is recorded in a rolling audit log with actor and reason; MCP preview sampling is strictly capped at ≤4 JPEG frames per call.
- Scientific Honesty: Pixel displacements remain explicitly labeled in pixels (px) unless physically calibrated; pulse indicators explicitly disclaim non-medical use; local arrival timestamps are documented rather than misrepresented as hardware sensor PTS.

---


# CHAPTER 5: IMPLEMENTATION

VideoMag was implemented iteratively across six tightly verified engineering stages, progressing from live video capture and timestamped recording through non-contact vibration metrology, live sweeping, locked-down MCP automation, pulse-guided rPPG color magnification, and PyTorch CUDA ML diagnostics (Figure 5.1).


![Figure 5.1: End-to-End Implementation & Verification Workflow](figures/fig5_1_workflow.png)
*Figure 5.1: End-to-End Implementation & Verification Workflow*


## 5.1 Steps for Implementation


### Stage 1: Live Capture & Timestamped Original Recording

Implemented in backend/app/capture.py and backend/app/recording.py. Android phone video is captured via scrcpy writing an MKV stream into a named FIFO piped directly into FFmpeg raw BGR decoding, eliminating temporary disk buffering. Recording runs on a dedicated asynchronous worker queue so writing H.264 MP4 frames plus monotonic arrival timestamps (_timestamps.csv) and session metadata (_meta.json) never stalls the real-time magnification thread.


### Stage 2: Method B Subpixel Vibration Analysis

Implemented in backend/app/analysis.py and frontend/src/VibrationAnalysis.jsx. Given an original MP4 and user-drawn Target and optional Stationary Reference ROIs, _PatchTracker tracks frame-to-frame motion using coarse NCC followed by 4-iteration inverse-compositional Lucas-Kanade refinement. The pipeline supports slow-motion capture_fps overrides (30–240 FPS) for high-RPM motorcycle engines, resamples non-uniform timestamps onto a uniform grid, computes Welch PSD and dominant frequency/RPM, and exports trace.csv plus multi-RPM comparison tables.


### Stage 3: Method A Live Band Sweep & Dynamic ROI Overlay

Implemented in backend/app/sweep.py. When triggered from the UI or MCP, the sweep controller iterates across user-defined frequency bands, waits a deterministic settle interval after each bandpass filter reset, scores net amplified energy inside (Target ROI − Reference ROI), and ranks candidate resonant bands while watching session revision counters so any operator override aborts cleanly.


### Stage 4: Locked-Down 4-Tool MCP Server

Implemented in backend/mcp_server.py using mcp==2.3.0 (MCPServer stdio transport) and httpx targeting 127.0.0.1:8000 exclusively. Exposes only get_session_status, get_preview_samples, set_preview_settings, and run_band_sweep with strict rate limits and no shell or filesystem access.


### Stage 5: Multi-Patch POS/CHROM Pulse-Guided Color Magnification (CPU & CUDA)

Implemented in backend/app/pulse.py and integrated into backend/app/video_jobs.py, capture.py, and frontend/src/VideoWorkflow.jsx. Offline uploaded wrist/skin videos stream through float32 NumPy memmaps with ECC crop stabilization, feathered polygon masking, glare suppression, zero-phase Butterworth filtering, and local pulse-reference regression. Live video uses causal LivePulseMagnifier (CPU) and CudaLivePulseMagnifier (PyTorch CUDA) with cached downsampled 320×180 patch masks to achieve 98.0 FPS at 720p.


### Stage 6: Machine Learning Vibration Diagnostics & Interactive SVG Dashboard

Implemented in backend/app/ml_diagnostics.py, backend/app/main.py, and frontend/src/MLDiagnostics.jsx. Provides three tabs—Anomaly Detection (Denoising Autoencoder), State Classifier (time-blocked Softmax MLP), and Spectrogram & Regimes (2D STFT + K-Means++)—all rendered with crisp, zero-dependency SVG charts and one-click synthetic demo generation for instant verification.


### Data Used and Key Engineering Fixes

- Synthetic Ground-Truth Datasets: Deterministic 1.2 Hz demo video; 5.0 Hz (300 RPM) housing vibration mixed with 1.2 Hz camera shake; 50.0 Hz (3000 RPM) 240 FPS slow-mo synthetic clips; 1.2 Hz skin pulse + 2.0 Hz ambient flicker clips; and multi-state healthy/high-speed/imbalanced vibration traces.
- 1D Straight-Edge Aperture Drift Fix: Raw NCC drifted up to 18 px along featureless vertical edges under H.264 noise; resolved via per-axis Hessian gradient conditioning (h_ii ≥ 0.015·max_h) and a 2×10⁻³ spatial tie-breaker.
- Autoencoder Healthy-vs-Healthy False-Positive Fix: Small kurtosis fluctuations on short healthy clips triggered false positives when divided by near-zero std; resolved via Denoising Gaussian input noise (σ=0.15) and physically grounded FEATURE_MIN_SCALES floors.
- LivePulse 720p Bottleneck Fix: Caching downsampled 320×180 patch masks per ROI geometry eliminated repeated per-frame CPU mask resizes, boosting RTX 4060 CUDA throughput to 10.20 ms/frame (98.0 FPS).

## 5.2 Algorithms


**Algorithm 5.1: Multi-Patch POS/CHROM Pulse-Guided Color Magnification**
```text
Input : Video stream V[1..T], ROI mask M, passband [f_low, f_high], gain G, mode ∈ {auto, pos, chrom}
Output: Amplified video V_out[1..T] and telemetry {quality, peak_hz, active_method, effective_gain}

1. Feather ROI mask M and partition active pixels into K (3x3) local spatial skin patches {P_1 .. P_K}.
2. For each frame t = 1..T:
   a. Compute glare/shadow reliability weight W_glare(t) ramping down near pixel saturation (>0.90) or shadow (<0.02).
   b. Extract weighted RGB means c_k(t) for every patch P_k and store downsampled spatial grid frame G_t.
3. For each patch k, compute sliding-window (1.6 s) normalized POS(k) and CHROM(k) signals and bandpass filter [f_low, f_high].
4. Evaluate 4-factor quality Q = clamp((0.45*Q_snr + 0.30*Q_coh + 0.25*Q_agr) * Q_chrom, 0, 1):
   a. Select dominant method (POS or CHROM) with highest quality and combine top coherent patches into unit reference r(t).
   b. Gate effective gain G_eff = G * smoothstep(Q; low=0.18, high=0.55)  (suppresses pure lighting flicker to ~0).
5. Bandpass filter spatial grid G_t into ΔG_t and regress per-cell pulse amplitude β(x,y) = <ΔG(x,y,t), r(t)> / (<r,r> + ε).
6. Reconstruct pulse-coherent delta ΔI_rec(t) = upsample(β * r(t)) * M * W_glare(t).
7. Apply hue-preserving soft limiter to V[t] + G_eff * ΔI_rec(t) and emit V_out[t].
```


**Algorithm 5.2: Hybrid Coarse NCC + Inverse-Compositional LK Subpixel Tracker (Method B)**
```text
Input : Original grayscale frames I[1..T], Target ROI R_t, optional Reference ROI R_ref, timestamps t_s
Output: Net displacement trace (x_net, y_net), Welch PSD, peak_hz, peak_rpm, rms_px

1. Extract initial templates T_target from I[1] inside R_t (and T_ref inside R_ref if provided).
2. Precompute zero-mean Sobel gradients (gx, gy), axis conditioning flags (_has_x_grad, _has_y_grad),
   regularized Hessian H, and 2e-3 quadratic spatial tie-breaker map.
3. For each frame t = 1..T:
   a. Compute TM_CCOEFF_NORMED response map in padded search window minus tie-breaker -> integer shift (dx0, dy0).
   b. Run up to 4 inverse-compositional Lucas-Kanade iterations warping I[t] at (dx0+sx, dy0+sy) and solving H * Δp = b.
   c. Record subpixel displacement (dx0 + sx, dy0 + sy); subtract reference trajectory if R_ref is present.
4. Resample (x_net, y_net) onto uniform time grid from monotonic t_s (or capture_fps override).
5. Compute Welch PSD (Hann window, 50% overlap), dominant frequency peak_hz, RPM = 60 * peak_hz, and export trace.csv.
```


**Algorithm 5.3: Denoising Autoencoder Anomaly Detection & Time-Blocked Softmax MLP**
```text
Input : Method B trace.csv files (healthy baseline H, test clip X, or labeled clips {(T_i, y_i)})
Output: Anomaly MSE timeline, 2D PCA, threshold τ, MLP confusion matrix, macro-F1, permutation importance

1. Segment each trace into 1.5 s windows (0.25 s hop) and compute 14 time-frequency features per window.
2. Standardize features with baseline mean μ and floored scale s_j = max(std_j, FEATURE_MIN_SCALES[j]).
3. [Anomaly Mode] Train 14->8->3->8->14 Tanh Autoencoder on healthy windows with Gaussian input noise σ=0.15
   using Adam (PyTorch CUDA if available, else NumPy). Set τ = mean(MSE_healthy) + k * std(MSE_healthy).
   Score test windows, compute anomaly %, per-feature squared error contribution, and 2D PCA projection.
4. [Classifier Mode] Split each class chronologically (75% train / 25% test) dropping windows overlapping the
   boundary (guard gap). Train 14->16->C Softmax MLP, evaluate holdout accuracy, macro-F1, confusion matrix,
   and permutation feature importance (3 deterministic shuffles per feature).
```


## 5.3 Verbatim Code Snippets

The following concise verbatim excerpts are drawn directly from the production VideoMag repository to illustrate the core rPPG extraction, subpixel gradient conditioning, PyTorch CUDA Denoising Autoencoder, and revision-guarded MCP settings endpoint.


**Listing 5.1: Canonical POS rPPG Extractor (backend/app/pulse.py)**
```python
def extract_pos_1d(rgb: np.ndarray, fps: float, low: float, high: float,
                   order: int = 2, zero_phase: bool = True) -> np.ndarray:
    """Canonical Plane-Orthogonal-to-Skin (Wang et al., IEEE TBME 2017) with overlap-add."""
    rgb = np.asarray(rgb, dtype=np.float64)
    n = len(rgb)
    if n < 8:
        return np.zeros(n, dtype=np.float64)
    win = max(6, min(n, int(round(1.6 * fps))))
    h_acc = np.zeros(n, dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)
    for start in range(0, n - win + 1):
        seg = rgb[start : start + win]
        mean_rgb = np.where(np.mean(seg, axis=0) > 1e-5, np.mean(seg, axis=0), 1.0)
        cn = seg / mean_rgb
        s1 = cn[:, 1] - cn[:, 2]
        s2 = cn[:, 1] + cn[:, 2] - 2.0 * cn[:, 0]
        alpha = float(np.clip(float(np.std(s1)) / (float(np.std(s2)) + 1e-8), 0.0, 5.0))
        h = (s1 + alpha * s2)
        h_acc[start : start + win] += h - np.mean(h)
        counts[start : start + win] += 1.0
    return _safe_bandpass_1d(h_acc / np.maximum(counts, 1.0), low, high, fps, order, zero_phase)
```


**Listing 5.2: Aperture-Conditioned Subpixel Tracker Initialization (backend/app/analysis.py)**
```python
class _PatchTracker:
    """Coarse normalized cross-correlation + inverse-compositional Lucas-Kanade subpixel tracker."""

    def __init__(self, first_gray: np.ndarray, roi: list[float]):
        h, w = first_gray.shape
        self.x0, self.y0, self.tw, self.th = _roi_pixels(roi, w, h)
        self.template = np.ascontiguousarray(
            first_gray[self.y0 : self.y0 + self.th, self.x0 : self.x0 + self.tw]
        ).copy()
        t_zm = self.template - float(np.mean(self.template))
        gx = cv2.Sobel(t_zm, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(t_zm, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        s = slice(2, -2)
        self._t_inner, self._gx, self._gy = t_zm[s, s], gx[s, s], gy[s, s]
        h11 = float(np.sum(self._gx * self._gx))
        h12 = float(np.sum(self._gx * self._gy))
        h22 = float(np.sum(self._gy * self._gy))
        max_h = max(h11, h22)
        self._has_x_grad = h11 >= max(1e-6, 0.015 * max_h)
        self._has_y_grad = h22 >= max(1e-6, 0.015 * max_h)
        reg = max_h * 1e-3
        self._h11, self._h22 = h11 + reg, h22 + reg
        self._h12 = h12 if (self._has_x_grad and self._has_y_grad) else 0.0
        self._det = self._h11 * self._h22 - self._h12 * self._h12
```


**Listing 5.3: PyTorch CUDA Denoising Autoencoder Training Loop (backend/app/ml_diagnostics.py)**
```python
def _fit_autoencoder_torch(x_train: np.ndarray, epochs: int):
    model = nn.Sequential(
        nn.Linear(x_train.shape[1], 8), nn.Tanh(),
        nn.Linear(8, 3),                nn.Tanh(),
        nn.Linear(3, 8),                nn.Tanh(),
        nn.Linear(8, x_train.shape[1]),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.025, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    xt = torch.tensor(x_train, dtype=torch.float32, device=device)
    losses = []
    model.train()
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        # Denoising regularization prevents small-sample overfitting on short healthy baselines
        noisy = xt + 0.15 * torch.randn_like(xt)
        loss = loss_fn(model(noisy), xt)
        loss.backward()
        opt.step()
        losses.append({"epoch": ep, "loss": round(float(loss.item()), 5)})
    model.eval()
    return reconstruct, losses, f"PyTorch ({'CUDA' if device.type == 'cuda' else 'CPU'})"
```


**Listing 5.4: Revision-Guarded MCP Settings Tool (backend/mcp_server.py)**
```python
@mcp.tool()
def set_preview_settings(
    low: float | None = None, high: float | None = None, gain: float | None = None,
    expected_revision: int | None = None, mode: Literal["color", "motion"] | None = None,
    method: Literal["linear", "riesz", "pulse"] | None = None,
    rppg_method: Literal["auto", "pos", "chrom"] | None = None,
    reason: str = "", reset: bool = False,
) -> dict:
    """Update live preview band/gain settings with backend validation and stale-revision protection."""
    _check_rate_limit()
    if reset:
        return _request("POST", "/api/settings/reset",
                        payload={"actor": "ai", "reason": reason or "AI reset to defaults"})
    if expected_revision is None:
        raise ValueError("expected_revision is required; call get_session_status first.")
    current = _request("GET", "/api/status")
    cfg = dict(current["config"])
    # Merge requested updates and pass expected_revision -> backend returns HTTP 409 if stale
    payload = {**cfg, "expected_revision": int(expected_revision), "actor": "ai", "reason": reason}
    return _request("POST", "/api/settings", payload=payload)
```


---


# CHAPTER 6: TESTING


## 6.1 Types of Testing

VideoMag was validated using a multi-layered automated and empirical testing strategy spanning unit tests, signal-processing ground-truth tests, GPU/CPU numerical parity checks, live MCP stdio protocol tests, frontend static analysis, and live browser UI verification.


**Table 6.1: Types of Testing Employed in VideoMag**

| Test Level | Scope | Tooling & Verification Method |
| --- | --- | --- |
| Unit Testing | EVM pyramids, Riesz/phase math, POS/CHROM rPPG, NCC+LK tracker, ML feature extraction | pytest across 7 backend test modules (36 collected cases) |
| Integration Testing | FastAPI REST endpoints, session revision locking (HTTP 409), async recorder & sweep abort | FastAPI TestClient + temporary workspace fixtures |
| Protocol Testing | Real stdio MCP subprocess interacting with live FastAPI CUDA server | mcp.client.stdio client verifying all 4 tools end-to-end |
| GPU / CPU Parity | 720p LivePulse CUDA vs CPU throughput and metric equivalence | NVIDIA RTX 4060 PyTorch 2.11.0+cu128 vs NumPy CPU |
| Frontend & UI Testing | Static lint checks, Vite production bundle, and interactive live browser walkthrough | oxlint (0 warnings/errors), vite build, browser subagent |


## 6.2 Test Cases


**Table 6.2: Unit & Integration Test Cases — Capture, EVM, Session & Recording**

| Test ID | Module / Test Case | Expected Outcome | Observed Result | Status |
| --- | --- | --- | --- | --- |
| TC-01 | test_evm.py (9 parametrized cases) | Linear color/motion EVM and offline phase magnify 1.2 Hz demo without NaN/clipping errors | All 9 EVM/phase cases passed | PASS |
| TC-02 | test_capture.py (1 case) | Synthetic demo capture starts cleanly, delivers BGR frames, and stops cleanly | Frame loop verified | PASS |
| TC-03 | test_session_and_recording.py (4 cases) | Original-only MP4 + monotonic _timestamps.csv written; stale expected_revision returns HTTP 409 | MP4/CSV valid; HTTP 409 enforced | PASS |


**Table 6.3: Unit & Benchmark Test Cases — Pulse-Guided rPPG Color Magnification**

| Test ID | Test Case (backend/tests/test_pulse.py) | Expected Outcome | Observed Result | Status |
| --- | --- | --- | --- | --- |
| TC-04 | Pure 1.2 Hz ambient flicker (no pulse) | Quality score suppressed; added output modulation near 0 | Quality=0.009, chrom_purity=0.0, added=0.000 gray levels | PASS |
| TC-05 | Mixed 1.2 Hz pulse + 2.0 Hz in-band flicker | Pulse-guided rejects 2.0 Hz flicker vastly better than Linear EVM | 20.65 pulse vs 0.677 flicker (~155× less flicker than EVM) | PASS |
| TC-06 | Localized pulsing-half vs static-half skin | Amplifies pulsing region without painting static skin | Pulsing half amplified >3× stronger than static half | PASS |
| TC-07 | Short clip zero-phase fallback & hue limiter | No sosfiltfilt padlen crash; hue preserved under high gain | Graceful causal fallback; soft limiter prevents hard clip | PASS |
| TC-08 | LivePulse CPU vs CUDA parity (720p, 150f) | CUDA matches CPU metrics while exceeding 60 FPS target | CUDA 98.0 FPS (10.7× CPU); identical q=0.743, peak=1.172 Hz | PASS |


**Table 6.4: Unit & Protocol Test Cases — Method A/B Vibration Analysis & MCP Guardrails**

| Test ID | Test Case | Expected Outcome | Observed Result | Status |
| --- | --- | --- | --- | --- |
| TC-09 | Subpixel multi-shift accuracy probe (0.3–7.4 px) | Max tracking error ≤ 0.01 px across square & non-square ROIs | Worst-case error = 0.003 px | PASS |
| TC-10 | Camera-shake subtraction (5.0 Hz + 1.2 Hz shake) | Reference subtraction removes 1.2 Hz shake and recovers 5.0 Hz | Peak recovered within ±0.2 Hz; 1.2 Hz spike cancelled | PASS |
| TC-11 | 1D straight-edge aperture regression (demo_frame) | Zero vertical drift along featureless vertical stripe | peak_hz ≈ 1.2 Hz, rms_y_px < 0.02 px, rms_x_px ≈ 0.42 px | PASS |
| TC-12 | 240 FPS slow-mo capture_fps override | Correctly maps 50.0 Hz (3000 RPM) signal | Peak accurately recovered at 50.0 Hz (3000 RPM) | PASS |
| TC-13 | Method A sweep + mid-sweep revision abort & MCP stdio | Sweep peaks at 1.2 Hz, aborts on external edit; 4 MCP tools succeed | All 3 sweep/MCP tests + live stdio check passed (is_error=False) | PASS |


**Table 6.5: ML Diagnostics, Linting & End-to-End UI Verification Test Cases**

| Test ID | Test Case | Expected Outcome | Observed Result | Status |
| --- | --- | --- | --- | --- |
| TC-14 | Autoencoder healthy-vs-healthy & healthy-vs-faulty | 0% false positives on healthy; ~100% detection on imbalanced fault | 0.0% FP (MSE 0.2004 < 0.3732); 100.0% fault detected (MSE 57.17) | PASS |
| TC-15 | 3-Class Softmax MLP time-blocked holdout | No leakage across split; high holdout accuracy & macro-F1 | 100.0% holdout accuracy, 100.0% macro-F1 (~103 ms CUDA train) | PASS |
| TC-16 | 2D STFT Spectrogram + K-Means++ (3 Hz → 9 Hz) | Discovers 2 clean operating regimes with strong silhouette | Silhouette = 0.742 (Regime 1: 2.81 Hz vs Regime 2: 8.91 Hz) | PASS |
| TC-17 | Frontend oxlint, Vite build & browser walkthrough | Zero lint errors, clean bundle, all 3 ML sub-tabs interactive | oxlint 0 errors/warnings; vite build 105 ms; live UI verified | PASS |


## 6.3 Performance Metrics


**Table 6.6: Summary of Key Performance Metrics**

| Metric | Measured Value | Target / Baseline | Assessment |
| --- | --- | --- | --- |
| Automated Pytest Pass Rate | 36 / 36 passed (18.99 s) | 100% pass rate | Met (zero regressions) |
| LivePulse 720p CUDA Throughput | 98.0 FPS (10.20 ms/frame) | ≥30 FPS (CPU baseline: 9.1 FPS) | Exceeded (10.7× speedup) |
| Flicker Rejection Ratio (rPPG vs EVM) | ~155× lower flicker (30.5:1 ratio) | Reject in-band 2.0 Hz flicker | Substantial improvement |
| Subpixel Tracker Worst-Case Error | 0.003 px (across 0.3–7.4 px shifts) | ≤0.01 px | Exceeded |
| Denoising Autoencoder FP / Detection | 0.0% FP / 100.0% Fault Detected | <5% FP / >90% Detection | Met on CUDA & NumPy |
| Softmax MLP Holdout Acc / Macro-F1 | 100.0% / 100.0% (~103 ms CUDA) | >85% holdout accuracy | Met (chronological split) |
| K-Means++ Speed-Ramp Silhouette | 0.742 (2 regimes: 2.81 & 8.91 Hz) | >0.50 silhouette score | Strong cluster separation |


## 6.4 Experimental Procedure

All experiments were executed reproducibly on the target Linux workstation equipped with an NVIDIA GeForce RTX 4060 Laptop GPU (CUDA 12.8, PyTorch 2.11.0+cu128). Backend regression suites were run via pytest in backend/.venv, while GPU parity and PyTorch CUDA ML diagnostics were executed in backend/.venv-gpu. Frontend quality was verified using oxlint and Vite production builds, followed by live browser inspection against a running FastAPI server and a live stdio MCP client invocation.


---


# CHAPTER 7: RESULTS


## 7.1 Output Visualizations and System Screens

Figures 7.1 through 7.6 present genuine empirical outputs generated directly by the VideoMag signal-processing, vibration metrology, and machine learning modules.


![Figure 7.1: Live Original vs. Amplified Preview with Target ROI and Method A Live Band Sweep Response](figures/fig7_1_live_sweep.png)
*Figure 7.1: Live Original vs. Amplified Preview with Target ROI and Method A Live Band Sweep Response*

Figure 7.1 demonstrates real-time visual discovery on the deterministic 1.2 Hz demo scene. Panel A shows the side-by-side original and amplified preview with the operator-defined Target ROI highlighted over the oscillating edge, while Panel B shows Method A's live band sweep cleanly peaking in the 0.7–1.7 Hz band (score 1.06) and falling off sharply across higher bands.


![Figure 7.2: Method B Welch Spectrum with Camera-Shake Cancellation, H/V Subpixel Trace & In-Plane Orbit](figures/fig7_2_method_b_spectrum.png)
*Figure 7.2: Method B Welch Spectrum with Camera-Shake Cancellation, H/V Subpixel Trace & In-Plane Orbit*

Figure 7.2 validates Method B non-contact vibration metrology on a 5.0 Hz (300 RPM) vibrating housing corrupted by 1.2 Hz (1.2 px) global camera shake. Without reference subtraction (red curve in Panel A), the camera-shake peak dominates the spectrum. Subtracting the stationary reference ROI (blue curve) cancels the 1.2 Hz artifact cleanly and isolates the true 5.0 Hz machine peak, yielding crisp horizontal/vertical subpixel waveforms (Panel B) and an elliptical in-plane orbit trajectory (Panel C).


![Figure 7.3: Pulse-Guided rPPG (POS/CHROM) vs. Linear Color EVM Flicker Rejection Benchmark](figures/fig7_3_pulse_vs_evm.png)
*Figure 7.3: Pulse-Guided rPPG (POS/CHROM) vs. Linear Color EVM Flicker Rejection Benchmark*

Figure 7.3 compares VideoMag's Multi-Patch POS/CHROM Pulse-Guided color magnification against classical Linear Color EVM at gain = 20× in the 0.7–3.0 Hz passband. Under mixed 1.2 Hz skin pulse and 2.0 Hz in-band lighting flicker (Panel A), Linear Color EVM is overwhelmed by violent 105.1-gray-level flicker oscillations, whereas Pulse-Guided rPPG recovers a smooth 1.2 Hz pulsatile waveform with only 0.677 gray levels of residual flicker (~155× flicker reduction, 30.5:1 pulse-to-flicker ratio). Under pure 1.2 Hz flicker with no pulse (Panel B left), Pulse-Guided rPPG suppresses output modulation to 0.00 gray levels (quality = 0.009) compared to 97.76 gray levels of false flashing in Linear EVM.


![Figure 7.4: ML Diagnostics — Unsupervised Denoising Autoencoder Anomaly Detection Dashboard](figures/fig7_4_ml_anomaly.png)
*Figure 7.4: ML Diagnostics — Unsupervised Denoising Autoencoder Anomaly Detection Dashboard*

Figure 7.4 illustrates the 2×2 Unsupervised Anomaly Detection dashboard trained exclusively on healthy baseline vibration windows. When evaluated on an imbalanced fault trace, reconstruction MSE spikes sharply above the adaptive threshold (Panel A), test windows separate cleanly from the healthy baseline cluster in 2D PCA space (Panel B), the Denoising Autoencoder training loss converges smoothly within 120 epochs (Panel C), and per-feature error attribution (Panel D) automatically pinpoints the physical vibration features (RMS, peak-to-peak, band energy) responsible for the anomaly.


![Figure 7.5: ML Diagnostics — 3-Class Softmax MLP Confusion Matrix, Feature Importance & STFT K-Means++](figures/fig7_5_ml_classifier_stft.png)
*Figure 7.5: ML Diagnostics — 3-Class Softmax MLP Confusion Matrix, Feature Importance & STFT K-Means++*

Figure 7.5 displays the supervised and time-frequency ML modules. On the chronological time-blocked holdout split (with overlap guard gap), the 3-class Softmax MLP attains 100.0% test accuracy and 100.0% macro-F1 across Healthy, High Speed, and Imbalanced states (Panel A), while permutation importance ranks the most discriminative physical features (Panel B). Panel C shows the 2D STFT spectrogram of a two-stage speed ramp (3 Hz → 9 Hz), where deterministic K-Means++ discovers both operating regimes with strong silhouette separation.


![Figure 7.6: Comparative System Benchmarks — 720p CUDA Throughput, Subpixel Error & Verified ML Metrics](figures/fig7_6_system_benchmarks.png)
*Figure 7.6: Comparative System Benchmarks — 720p CUDA Throughput, Subpixel Error & Verified ML Metrics*


## 7.2 Consolidated Experimental Result Table


**Table 7.1: Consolidated Experimental Results Across All Subsystems**

| Subsystem / Experiment | Configuration / Input | Baseline / Reference | VideoMag Observed Result |
| --- | --- | --- | --- |
| LivePulse 720p Throughput | 1280×720, 150 frames | CPU: 109.34 ms/f (9.1 FPS) | RTX 4060 CUDA: 10.20 ms/f (98.0 FPS, 10.7× speedup) |
| Pure 1.2 Hz Lighting Flicker | gain=20×, 0.7–3.0 Hz | Linear EVM: 97.76 gray lvls | Pulse-Guided rPPG: 0.000 gray lvls (q=0.009) |
| Mixed 1.2 Hz Pulse + 2.0 Hz Flicker | gain=20×, 0.7–3.0 Hz | Linear EVM: 45.82 vs 105.10 | Pulse-Guided rPPG: 20.65 vs 0.677 (~155× less flicker) |
| Method B Subpixel Tracker | 0.3–7.4 px shifts, rect ROIs | Target ≤ 0.01 px | Max error 0.003 px; 1D edge rms_y < 0.02 px |
| Method B Shake Cancellation | 5.0 Hz target + 1.2 Hz shake | Raw spectrum peaked at 1.2 Hz | Net spectrum peaked at ~5.0 Hz (300 RPM) |
| Denoising Autoencoder (CUDA) | 14→8→3→8→14, 120 epochs | Healthy-vs-Healthy vs Faulty | 0.0% FP (MSE 0.2004 < 0.3732); 100.0% fault (MSE 57.17) |
| Softmax MLP State Classifier | 14→16→3, chronological split | Holdout unseen time windows | 100.0% Test Accuracy, 100.0% Macro-F1 (103 ms CUDA) |
| STFT + K-Means++ Clustering | 3 Hz → 9 Hz two-stage ramp | Unlabeled trace.csv | Silhouette 0.742 (Regime 1: 2.81 Hz, Regime 2: 8.91 Hz) |


## 7.3 Result Analysis

Three technical insights stand out from the empirical benchmarks. First, combining POS/CHROM chrominance projection with multi-patch spatial coherence and chrominance-to-luminance purity solves Linear Color EVM's fundamental lighting-flicker failure mode without synthesizing fake animations—confirmed by the >3× amplitude contrast between pulsing and static halves of the same skin frame. Second, caching downsampled 320×180 patch masks on GPU allows full 720p live pulse-guided color magnification to run at 98.0 FPS on a laptop RTX 4060, leaving ample headroom for 60 FPS live Android camera capture and concurrent recording. Third, pairing Denoising Autoencoder noise injection (σ=0.15) with physically floored feature scaling eliminates false positives on short healthy recordings while preserving 100% fault sensitivity and full feature-level interpretability.


## 7.4 Verified Outcomes and Honest Limitations

- Verified Outcomes: All 36 automated backend tests pass; live CUDA throughput exceeds 60 FPS; subpixel tracking accuracy reaches 0.003 px; ML diagnostics achieve 0% false positives and 100% fault/class separation on synthetic benchmarks; and the 4-tool stdio MCP server enforces revision locks cleanly.
- Physical Scale Units: Displacement amplitudes are reported in pixels (px) unless a known in-plane millimeter-per-pixel reference target is calibrated.
- Ground-Truth Sensor Validation: All quantitative benchmarks reported above were verified on controlled synthetic ground-truth videos and live demo/capture loops; synchronized validation against a physical piezo accelerometer and contact finger oximeter/PPG sensor remains planned future work.
- Timestamping & Non-Medical Scope: Frame timestamps reflect local host arrival times rather than hardware camera sensor PTS, and pulse-guided visualization is strictly a qualitative research/inspection tool, not a certified medical heart-rate monitor.

---


# CHAPTER 8: CONCLUSION


## 8.1 Conclusion

This mini project designed, implemented, and rigorously verified VideoMag—a unified, GPU-accelerated video magnification, non-contact vibration metrology, and machine learning diagnostics platform. Moving beyond offline academic prototypes, VideoMag integrates live USB Android camera capture, Linear EVM and Riesz-phase motion magnification, flicker-resistant Multi-Patch POS/CHROM Pulse-Guided rPPG color magnification, aperture-conditioned subpixel Lucas-Kanade vibration spectrum analysis with camera-shake subtraction, on-device PyTorch CUDA ML diagnostics (Denoising Autoencoder, time-blocked Softmax MLP, and STFT K-Means++), and a locked-down 4-tool MCP automation server inside a single cohesive web application.

Empirical evaluation confirms real-time 98.0 FPS 720p CUDA throughput, ~155× ambient flicker reduction over classical color EVM, 0.003 px subpixel tracking accuracy, 0.0% healthy false positives with 100.0% fault detection on the Denoising Autoencoder, and 36/36 passing automated regression tests. The resulting platform provides a practical, transparent, and extensible foundation for non-contact mechanical inspection and computer-vision rPPG experimentation.


## 8.2 Future Enhancements

- Synchronized Physical Sensor Validation: Benchmark Method B frequency/displacement traces against a contact MEMS/piezo accelerometer and benchmark Pulse-Guided rPPG against a synchronized contact PPG oximeter across diverse lighting and skin tones.
- Automatic Face & Wrist Landmark Tracking: Integrate lightweight MediaPipe or YuNet facial/wrist landmark tracking so live rPPG ROIs automatically follow natural subject movement without manual ROI redrawing.
- In-Plane Pixel-to-Millimeter Calibration: Allow users to draw a known physical scale bar (e.g., 10 mm reference sticker) on the preview frame to convert displacement and RMS readouts directly into micrometers (µm) and mm/s velocity.
- Persistent ML Model Registry & Multi-Machine Profiles: Persist trained Denoising Autoencoder and Softmax MLP weights per machine ID on disk for continuous shift-to-shift predictive maintenance trending.
- Hardware PTS Ingestion: Parse raw H.264/MKV presentation timestamps directly from scrcpy packets to eliminate USB/OS arrival jitter on high-frequency (>60 Hz) live captures.

---


# BIBLIOGRAPHY


## Research Paper References

[1] H.-Y. Wu, M. Rubinstein, E. Shih, J. Guttag, F. Durand, and W. T. Freeman, “Eulerian Video Magnification for Revealing Subtle Changes in the World,” ACM Transactions on Graphics (SIGGRAPH), vol. 31, no. 4, pp. 1–8, Jul. 2012.

[2] N. Wadhwa, M. Rubinstein, F. Durand, and W. T. Freeman, “Phase-Based Video Motion Processing,” ACM Transactions on Graphics (SIGGRAPH), vol. 32, no. 4, pp. 1–10, Jul. 2013.

[3] N. Wadhwa, M. Rubinstein, F. Durand, and W. T. Freeman, “Riesz Pyramids for Fast Phase-Based Video Magnification,” IEEE International Conference on Computational Photography (ICCP), pp. 1–10, May 2014.

[4] G. de Haan and V. Jeanne, “Robust Pulse Rate from Chrominance-Based rPPG,” IEEE Transactions on Biomedical Engineering, vol. 60, no. 10, pp. 2878–2886, Oct. 2013.

[5] W. Wang, A. C. den Brinker, S. Stuijk, and G. de Haan, “Algorithmic Principles of Remote PPG,” IEEE Transactions on Biomedical Engineering, vol. 64, no. 7, pp. 1479–1491, Jul. 2017.

[6] U. A. Ciftci, I. Demir, and L. Yin, “FakeCatcher: Detection of Synthetic Portrait Videos using Biological Signals,” IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), Jul. 2020. arXiv:1901.02212.

[7] B. D. Lucas and T. Kanade, “An Iterative Image Registration Technique with an Application to Stereo Vision,” Proc. 7th International Joint Conference on Artificial Intelligence (IJCAI), pp. 674–679, 1981.

[8] S. Baker and I. Matthews, “Lucas-Kanade 20 Years On: A Unifying Framework,” International Journal of Computer Vision, vol. 56, no. 3, pp. 221–255, 2004.

[9] P. D. Welch, “The Use of Fast Fourier Transform for the Estimation of Power Spectra: A Method Based on Time Averaging Over Short, Modified Periodograms,” IEEE Transactions on Audio and Electroacoustics, vol. 15, no. 2, pp. 70–73, Jun. 1967.

[10] P. Vincent, H. Larochelle, Y. Bengio, and P.-A. Manzagol, “Extracting and Composing Robust Features with Denoising Autoencoders,” Proc. 25th International Conference on Machine Learning (ICML), pp. 1096–1103, 2008.


## Website and Software Tool References

[11] MIT CSAIL Video Magnification Project Page: https://people.csail.mit.edu/mrub/vidmag/

[12] PyTorch CUDA Deep Learning Framework: https://pytorch.org/docs/stable/

[13] OpenCV Computer Vision Library: https://docs.opencv.org/

[14] SciPy Signal Processing (Butterworth SOS, Welch PSD, STFT): https://docs.scipy.org/doc/scipy/reference/signal.html

[15] FastAPI High-Performance Python Web Framework: https://fastapi.tiangolo.com/

[16] Model Context Protocol (MCP) Python SDK: https://modelcontextprotocol.io/

[17] scrcpy Android Screen & Camera Mirroring over USB/ADB: https://github.com/Genymobile/scrcpy

[18] VideoMag Source Repository (Euler-mag Organization): https://github.com/Euler-mag/video-mag


---


# ANNEXURE A: MINI PROJECT REPORT PLAGIARISM CERTIFICATE

Attach the official Turnitin / DrillBit similarity report summary page generated by the Department of CSE (AI & ML), Global Academy of Technology, Bengaluru, confirming that the similarity index of this Mini Project Report is within the VTU / GAT permissible threshold.


> *[ATTACH MINI PROJECT REPORT PLAGIARISM CERTIFICATE / SIMILARITY SUMMARY HERE]*


---


# ANNEXURE B: RESEARCH PAPER PLAGIARISM CERTIFICATE

Attach the official plagiarism verification report for the accompanying student technical paper prepared from the VideoMag mini project work.


> *[ATTACH TECHNICAL PAPER PLAGIARISM CERTIFICATE / SIMILARITY SUMMARY HERE]*


---


# ANNEXURE C: SUSTAINABLE DEVELOPMENT GOALS (SDG) MAPPING

VideoMag aligns directly with the United Nations Sustainable Development Goals (SDGs) by enabling low-cost, non-contact predictive maintenance and accessible open-source optical sensing using commodity smartphones and laptop GPUs.


**Table C.1: Sustainable Development Goals (SDG) Alignment Matrix**

| SDG Goal | Target Alignment | How VideoMag Contributes |
| --- | --- | --- |
| SDG 9: Industry, Innovation & Infrastructure | Target 9.4 & 9.5 — Upgrade industrial inspection and foster applied AI research | Replaces costly laser vibrometers and wired accelerometer rigs with a camera-based GPU subpixel vibration & ML fault diagnostics workbench. |
| SDG 12: Responsible Consumption & Production | Target 12.2 & 12.5 — Extend machinery life and reduce mechanical waste | Early Denoising Autoencoder anomaly detection flags bearing/imbalance wear before catastrophic motor or vehicle failure. |
| SDG 3: Good Health & Well-Being (Research Scope) | Target 3.d — Advance non-contact optical sensing research | Advances flicker-resistant POS/CHROM rPPG video visualization for academic and wellness exploration (explicitly non-medical; not a clinical device). |


---


# ANNEXURE D: COURSE OUTCOMES & CO–PO–PSO MAPPING


## Course Outcomes (Mini Project)

- **CO1: **Identify real-world computer vision, signal processing, and predictive-maintenance challenges and formulate clear engineering requirements.
- **CO2: **Design modular full-stack software and GPU-accelerated signal/ML architectures adhering to concurrency, latency, and security constraints.
- **CO3: **Implement modern signal-processing algorithms (EVM, Riesz, POS/CHROM rPPG, NCC+LK tracking) and neural ML models (Denoising Autoencoder, Softmax MLP, STFT K-Means++) using Python, PyTorch CUDA, and React.
- **CO4: **Design and execute automated regression tests, accuracy benchmarks, and honest empirical evaluations to validate system reliability.
- **CO5: **Collaborate effectively as an engineering team, practice ethical/honest scientific reporting, and deliver professional technical documentation and demonstrations.

**Table D.1: CO–PO–PSO Mapping Matrix (3: High, 2: Medium, 1: Low)**

| CO | PO1 | PO2 | PO3 | PO4 | PO5 | PO6 | PO7 | PO8 | PO9 | PO10 | PO11 | PO12 | PSO1 | PSO2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CO1 | 3 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | 2 | 2 | 1 | 2 | 3 | 2 |
| CO2 | 3 | 3 | 3 | 2 | 3 | 1 | 1 | 2 | 2 | 2 | 2 | 2 | 3 | 3 |
| CO3 | 3 | 2 | 3 | 3 | 3 | - | 1 | 1 | 3 | 2 | 2 | 3 | 3 | 3 |
| CO4 | 2 | 3 | 2 | 3 | 3 | - | - | 2 | 2 | 2 | 1 | 2 | 3 | 3 |
| CO5 | 1 | 1 | 1 | 1 | 2 | 2 | 2 | 3 | 3 | 3 | 2 | 3 | 2 | 2 |
| Avg | 2.4 | 2.4 | 2.2 | 2.2 | 2.4 | 1.3 | 1.3 | 1.8 | 2.4 | 2.2 | 1.6 | 2.4 | 2.8 | 2.6 |


**Table D.2: Justification of Key CO–PO–PSO Mappings**

| Outcome Pair | Level | Engineering Justification |
| --- | --- | --- |
| CO1 → PO1, PO2 | 3 (High) | Applies linear algebra, Fourier/Welch spectral analysis, and rPPG physics to decompose subtle motion and flicker problems. |
| CO2 → PO3, PSO1 | 3 (High) | Designs an integrated GPU backend, revision-guarded MCP server, and ML pipeline balancing real-time latency with metrology integrity. |
| CO3 → PO5, PSO2 | 3 (High) | Uses modern AI/ML and engineering tools (PyTorch CUDA, OpenCV, SciPy, FastAPI, React 19, MCP SDK) to build end-to-end AI diagnostics. |
| CO4 → PO4, PSO2 | 3 (High) | Conducts controlled ground-truth experiments (36 pytest cases, flicker benchmarks, 0.003 px tracker probe, chronological ML holdout). |
| CO5 → PO8, PO9, PO10 | 3 (High) | Maintains honest reporting of limitations (pixel units, non-medical scope, no fabricated sensor claims), team ownership, and VTU documentation. |

