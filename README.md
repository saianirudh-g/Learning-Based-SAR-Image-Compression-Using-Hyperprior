# Learning-Based SAR Image Compression using a Hyperprior and Multi-Stage Context Model

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![MATLAB](https://img.shields.io/badge/MATLAB-Optional%20Visualization-orange)
![Domain](https://img.shields.io/badge/Domain-SAR%20Image%20Compression-green)

## Overview

This project implements a lightweight Learning-Based Image Codec (LIC)
for Synthetic Aperture Radar (SAR) amplitude images using PyTorch.

The proposed architecture combines a Haar-based transform, learned
residual convolutional networks, a factorized logistic hyperprior,
and a two-stage conditional latent entropy model to optimize
rate–distortion performance.

The learned codec is evaluated at six target bit rates:

- 0.5 bits per pixel
- 1.0 bits per pixel
- 1.5 bits per pixel
- 2.0 bits per pixel
- 2.5 bits per pixel
- 3.0 bits per pixel

The reconstruction performance is compared against conventional JPEG
compression using Peak Signal-to-Noise Ratio (PSNR).

This project was developed as part of **ECE 5578 – Multimedia
Communication** at the University of Missouri–Kansas City (UMKC).

---

## Project Objectives

1. Implement a learning-based SAR image compression architecture.
2. Train analysis and synthesis transforms using deep learning.
3. Implement a factorized hyperprior entropy model.
4. Implement a two-stage latent context model.
5. Optimize the rate–distortion loss function.
6. Achieve the target estimated bit rates through quantization calibration.
7. Compare reconstruction quality against JPEG compression.
8. Generate rate–distortion curves and reconstructed SAR images.

---

## Technologies Used

| Technology | Application |
|---|---|
| Python | Neural codec implementation |
| PyTorch | Deep learning and model training |
| NumPy | Numerical computations |
| Pillow | Image processing and JPEG compression |
| Matplotlib | Performance visualization |
| MATLAB | Optional rate–distortion visualization |
| Git and GitHub | Version control and project documentation |

---

## Input SAR Image Dataset

Two SAR amplitude images are used in this project.

| Parameter | Description |
|---|---|
| Number of images | 2 |
| Image resolution | 256 × 256 |
| Image format | WEBP |
| Image representation | Grayscale |
| Pixel depth | 8 bits |
| Normalization | 0 to 1 |
| Total input pixels | 131,072 |
| Training patch size | 32 × 32 |

### Original SAR Images

| SAR Image 1 | SAR Image 2 |
|:---:|:---:|
| ![SAR Image 1](Gotcha435588.webp) | ![SAR Image 2](Gotcha435918.webp) |
| Gotcha435588.webp | Gotcha435918.webp |

The images contain spatial structures, amplitude variations,
and speckle-like noise commonly observed in SAR imagery.

Randomly selected image patches, horizontal flips, and vertical
flips are used for training.

---

## System Architecture

The proposed learning-based image compression system consists
of the following major components:

1. Input image preprocessing
2. Haar-based analysis transform
3. Learned residual convolutional encoder
4. Primary latent representation
5. Hyper-analysis transform
6. Factorized hyperprior entropy model
7. Two-stage conditional latent context model
8. Latent quantization
9. Synthesis transform
10. SAR image reconstruction
11. Rate–distortion performance evaluation

### Architecture Flowchart

```mermaid
flowchart TD
    A[Input SAR Image] --> B[Haar Transform and Learned Encoder]
    B --> C[Primary Latent Representation]
    C --> D[Hyper-analysis Transform]
    D --> E[Quantized Hyperprior]
    E --> F[Factorized Entropy Model]
    E --> G[Hyper-synthesis Transform]
    C --> H[Quantized Latent Group 1]
    C --> I[Quantized Latent Group 2]
    G --> J[Stage 1 Probability Model]
    G --> K[Stage 2 Probability Model]
    H --> J
    H --> K
    I --> K
    F --> L[Estimated Total Bit Rate]
    J --> L
    K --> L
    H --> M[Synthesis Transform]
    I --> M
    M --> N[Reconstructed SAR Image]
    N --> O[Distortion Evaluation]
    L --> P[Rate-Distortion Loss]
    O --> P
```

---

## Mathematical Formulation

### 1. Rate–Distortion Loss Function

The neural compression model is optimized using the
Lagrangian rate–distortion loss function:

$$
\mathcal{L}=R+\lambda D
$$

where:

- L represents the total training loss.
- R represents the estimated bit rate.
- D represents the reconstruction distortion.
- λ represents the Lagrangian multiplier.

The distortion is calculated using Mean Squared Error.

$$
\mathcal{L}=R+\lambda\operatorname{MSE}(x,\hat{x})
$$

A larger Lagrangian multiplier places greater emphasis on
reconstruction quality, while a smaller multiplier places
greater emphasis on compression efficiency.

### 2. Mean Squared Error

$$
\operatorname{MSE}
=
\frac{1}{HW}
\sum_{i=1}^{H}
\sum_{j=1}^{W}
(x_{ij}-\hat{x}_{ij})^2
$$

where:

- H is the image height.
- W is the image width.
- x is the original SAR image.
- x̂ is the reconstructed SAR image.

### 3. Estimated Bit Rate

The total estimated bit rate consists of the primary latent
rate and hyperprior rate.

$$
R=R_y+R_z
$$

$$
R_y=
-\frac{1}{HW}
\sum_i\log_2 p(\hat{y}_i|\hat{z},context)
$$

$$
R_z=
-\frac{1}{HW}
\sum_j\log_2 p_j(\hat{z}_j)
$$

The estimated rate is normalized by the total number of input
pixels, including both images during evaluation.

### 4. Factorized Hyperprior

The hyperprior provides additional information for modeling
the probability distribution of the primary latent variables.

The joint probability distribution is expressed as:

$$
p(\hat{z})=\prod_j p_j(\hat{z}_j)
$$

The probability mass of a quantized symbol is calculated using:

$$
p_j(k)=F_j(k+0.5)-F_j(k-0.5)
$$

where F is the logistic cumulative distribution function.

The location and scale parameters are learned during training.

### 5. Multi-Stage Latent Context Model

The primary latent representation is divided into two groups.

$$
\hat{y}=[\hat{y}^{(1)},\hat{y}^{(2)}]
$$

The first group is modeled using the hyperprior information.

$$
p(\hat{y}^{(1)}|\hat{z})
$$

The second group is modeled using both the hyperprior and
the first quantized latent group.

$$
p(\hat{y}^{(2)}|\hat{z},\hat{y}^{(1)})
$$

The resulting conditional probability distribution is:

$$
p(\hat{y}|\hat{z})
=
p(\hat{y}^{(1)}|\hat{z})
p(\hat{y}^{(2)}|\hat{z},\hat{y}^{(1)})
$$

### 6. Peak Signal-to-Noise Ratio

$$
PSNR=10\log_{10}
\left(\frac{MAX_I^2}{MSE}\right)
$$

Since the input images are normalized between 0 and 1:

$$
PSNR=-10\log_{10}(MSE)
$$

Higher PSNR indicates better pixel-level reconstruction quality.

The reported PSNR is calculated using pooled MSE across
both input images.

### 7. Theoretical Compression Ratio

$$
CR=\frac{8}{R}
$$

For an original 8-bit grayscale image:

| Target Bit Rate | Theoretical Compression Ratio |
|---:|---:|
| 0.5 bpp | 16:1 |
| 1.0 bpp | 8:1 |
| 1.5 bpp | 5.33:1 |
| 2.0 bpp | 4:1 |
| 2.5 bpp | 3.2:1 |
| 3.0 bpp | 2.67:1 |

These are theoretical ratios based on target rates and do not
represent measured LIC compressed file sizes.

---

## Training Configuration

| Parameter | Value |
|---|---|
| Deep Learning Framework | PyTorch |
| Execution Device | CPU |
| Input Resolution | 256 × 256 |
| Patch Size | 32 × 32 |
| Batch Size | 6 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Random Seed | 42 |
| Gradient Clipping | Norm 5 |
| Loss Function | Rate–Distortion Loss |
| Hyperprior | Factorized Logistic Distribution |
| Context Model | Two-Stage Conditional Model |
| Main Training Steps at 2–3 bpp | 480 per operating point |
| Main Training Steps at 1.5 bpp | 840 |
| Adaptive Training Steps | 160 per operating point |
| Evaluation Metrics | PSNR, MSE, bpp |

The final operating points at 0.5 and 1.0 bpp are obtained
from the adaptive-multiplier training run.

The operating points from 1.5 to 3.0 bpp are obtained from
the main training run.

Quantization steps are calibrated using the estimated entropy
rate to achieve the required target bit rates.

---

## Experimental Results

### Learning-Based Image Compression Results

| Target bpp | Final Lambda | Estimated bpp | Normalized MSE | PSNR (dB) |
|---:|---:|---:|---:|---:|
| 0.5 | 1.999 | 0.499979 | 0.01728647 | 17.62 |
| 1.0 | 175.296 | 0.999956 | 0.00229251 | 26.40 |
| 1.5 | 800 | 1.500003 | 0.00107648 | 29.68 |
| 2.0 | 1500 | 2.000001 | 0.00044379 | 33.53 |
| 2.5 | 3000 | 2.499999 | 0.00023843 | 36.23 |
| 3.0 | 5000 | 3.000007 | 0.00016336 | 37.87 |

### Performance Comparison with JPEG

JPEG compression is evaluated using quality factors from
1 to 100. The closest measured JPEG operating point is
selected for comparison with each LIC operating point.

| Target bpp | JPEG Actual bpp | JPEG PSNR (dB) | LIC PSNR (dB) | PSNR Difference |
|---:|---:|---:|---:|---:|
| 0.5 | 0.514343 | **25.22** | 17.62 | -7.59 dB |
| 1.0 | 0.988892 | **27.31** | 26.40 | -0.92 dB |
| 1.5 | 1.498352 | 29.02 | **29.68** | +0.66 dB |
| 2.0 | 1.982910 | 30.55 | **33.53** | +2.98 dB |
| 2.5 | 2.482727 | 32.29 | **36.23** | +3.94 dB |
| 3.0 | 3.048401 | 34.40 | **37.87** | +3.47 dB |

PSNR differences are calculated using unrounded values.

---

## Rate–Distortion Performance

The following graph illustrates the relationship between
bit rate and reconstruction quality for the learned codec
and conventional JPEG compression.

![Rate-Distortion Curve](sar_results/sar_rd_curve.png)

**Figure 1:** Rate–distortion comparison between LIC and JPEG.

### Key Observations

- JPEG achieves higher PSNR at 0.5 and 1.0 bpp.
- LIC achieves higher observed PSNR from 1.5 to 3.0 bpp.
- The highest LIC reconstruction PSNR is 37.87 dB at 3.0 bpp.
- The largest observed PSNR difference is 3.94 dB at 2.5 bpp.
- Reconstruction quality increases with the available bit rate.

The comparison uses estimated LIC entropy rates and actual
JPEG file sizes. Therefore, it does not establish an actual
compressed-file storage advantage.

---

## Reconstructed SAR Images

The following figure illustrates the reconstructed SAR images
at all six target compression rates.

![Reconstructed SAR Images](sar_results/sar_reconstructions.png)

**Figure 2:** Original and reconstructed SAR images at different
estimated bit rates.

### Individual Reconstruction Results

| Bit Rate | SAR Image 1 | SAR Image 2 |
|:---:|:---:|:---:|
| Original | ![Original 1](Gotcha435588.webp) | ![Original 2](Gotcha435918.webp) |
| 0.5 bpp | ![0.5 bpp](sar_results/lic_0.5bpp_image1.png) | ![0.5 bpp](sar_results/lic_0.5bpp_image2.png) |
| 1.0 bpp | ![1 bpp](sar_results/lic_1bpp_image1.png) | ![1 bpp](sar_results/lic_1bpp_image2.png) |
| 1.5 bpp | ![1.5 bpp](sar_results/lic_1.5bpp_image1.png) | ![1.5 bpp](sar_results/lic_1.5bpp_image2.png) |
| 2.0 bpp | ![2 bpp](sar_results/lic_2bpp_image1.png) | ![2 bpp](sar_results/lic_2bpp_image2.png) |
| 2.5 bpp | ![2.5 bpp](sar_results/lic_2.5bpp_image1.png) | ![2.5 bpp](sar_results/lic_2.5bpp_image2.png) |
| 3.0 bpp | ![3 bpp](sar_results/lic_3bpp_image1.png) | ![3 bpp](sar_results/lic_3bpp_image2.png) |

---

## Repository Structure

```text
SAR_LIC_Project/
│
├── README.md
├── README_SAR.txt
│
├── Gotcha435588.webp
├── Gotcha435918.webp
│
├── sar_lic.py
├── sar_lic_first.py
├── merge_results.py
├── plot_sar_rd.m
│
└── sar_results/
    │
    ├── lic_rd.csv
    ├── jpeg_rd.csv
    ├── sar_rd_curve.png
    ├── sar_reconstructions.png
    │
    ├── lic_0.5bpp.pt
    ├── lic_1bpp.pt
    ├── lic_1.5bpp.pt
    ├── lic_2bpp.pt
    ├── lic_2.5bpp.pt
    ├── lic_3bpp.pt
    │
    ├── lic_0.5bpp_image1.png
    ├── lic_0.5bpp_image2.png
    ├── lic_1bpp_image1.png
    ├── lic_1bpp_image2.png
    ├── lic_1.5bpp_image1.png
    ├── lic_1.5bpp_image2.png
    ├── lic_2bpp_image1.png
    ├── lic_2bpp_image2.png
    ├── lic_2.5bpp_image1.png
    ├── lic_2.5bpp_image2.png
    ├── lic_3bpp_image1.png
    └── lic_3bpp_image2.png
```

The `first_results/` directory is automatically generated
when the adaptive training script is executed.

---

## Installation and Execution

### Step 1: Prerequisites

Ensure that the following software is installed:

- Python 3.10 or later
- pip
- MATLAB (optional)
- Git (optional)

### Step 2: Create a Virtual Environment

For macOS and Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

For Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Step 3: Install Required Dependencies

```bash
python -m pip install torch numpy pillow matplotlib
```

### Step 4: Execute Main Training

```bash
python sar_lic.py
```

This script performs:

- SAR image preprocessing
- Neural network training
- Hyperprior entropy modeling
- Latent quantization calibration
- JPEG compression evaluation
- Model checkpoint generation
- Preliminary rate–distortion visualization

### Step 5: Execute Adaptive Training

```bash
python sar_lic_first.py
```

This script implements adaptive Lagrangian multiplier
training and generates the earlier operating-point results.

### Step 6: Generate Final Results

```bash
python merge_results.py
```

This script selects the final operating points and
regenerates the final CSV files and visualization figures.

The complete execution sequence is:

```bash
python sar_lic.py
python sar_lic_first.py
python merge_results.py
```

All final results are stored in the `sar_results/` directory.

The supplied project already includes the generated results
and trained model checkpoints. Retraining is optional
for viewing the results.

Rerunning the scripts overwrites corresponding output files.
Minor numerical differences may occur across platforms.

---

## MATLAB Visualization

MATLAB can optionally be used to generate the
rate–distortion curve from the existing CSV files.

Open MATLAB and navigate to the project directory.

Execute:

```matlab
run('plot_sar_rd.m');
```

The MATLAB script:

1. Reads the LIC experimental results.
2. Reads the JPEG experimental results.
3. Plots PSNR versus bit rate.
4. Displays the rate–distortion performance.
5. Exports a 300 dpi visualization.

The generated figure is saved as:

```text
sar_results/sar_rd_matlab.png
```

MATLAB is not required for neural network training.

---

## Results and Discussion

The implemented learning-based compression model demonstrates
the application of learned residual transforms, hyperprior
entropy estimation, and multi-stage context modeling to
SAR image compression.

Experimental results show that conventional JPEG achieves
higher PSNR at very low bit rates, particularly at 0.5 bpp.

However, the implemented LIC achieves higher observed PSNR
at the selected operating points from 1.5 to 3.0 bpp.

At the 2.5 bpp target, the learned model achieves approximately
36.23 dB, compared with 32.29 dB for JPEG at 2.4827 bpp.

The highest observed PSNR difference is approximately 3.94 dB.

These results demonstrate the potential of learning-based
compression techniques for SAR image representation, subject
to the limitations of the experimental setup.

---

## Potential Applications

- Synthetic Aperture Radar image processing
- Satellite image compression
- Remote sensing systems
- Geospatial image storage
- Earth observation systems
- Multimedia communication
- Neural image compression
- Bandwidth-constrained image transmission

---

## Limitations

1. Only two SAR images are used for training and evaluation.
2. There is no independent testing dataset.
3. LIC bit rates are estimated using entropy probabilities.
4. Actual arithmetic-coded bitstreams are not generated.
5. Model checkpoint sizes and bitstream overhead are excluded
   from the estimated LIC rates.
6. The implemented architecture is a lightweight baseline,
   not a complete ELIC or IEEE 1857 reference implementation.
7. PSNR alone does not establish preservation of all
   application-specific SAR features.

---

## Future Enhancements

- Train the model using a larger SAR image dataset.
- Implement a complete arithmetic entropy coder and decoder.
- Evaluate performance using independent test images.
- Implement advanced attention-based neural compression.
- Extend the architecture using ELIC-based context modeling.
- Evaluate SSIM and MS-SSIM performance.
- Analyze SAR structural and speckle preservation.
- Investigate GPU-accelerated training.
- Optimize the neural network for embedded hardware deployment.
- Investigate FPGA-based neural image compression.

---

## Conclusion

This project presents a learning-based SAR image compression
framework using learned analysis and synthesis transforms,
a factorized logistic hyperprior, and a two-stage conditional
latent entropy model.

The rate–distortion analysis demonstrates higher observed
reconstruction PSNR than JPEG at the selected medium and
high estimated bit rates.

Further research involving larger datasets, independent
evaluation, and actual entropy-coded bitstreams is required
to establish practical compression performance.

---

## References

1. J. Ballé et al., "Variational Image Compression with
   a Scale Hyperprior," ICLR, 2018.

   https://arxiv.org/abs/1802.01436

2. D. He et al., "ELIC: Efficient Learned Image Compression
   with Unevenly Grouped Space-Channel Contextual Adaptive
   Coding," CVPR, 2022.

   https://arxiv.org/abs/2203.10886

3. PyTorch Documentation

   https://pytorch.org/docs/

4. MATLAB Documentation

   https://www.mathworks.com/help/matlab/

5. Pillow Documentation

   https://pillow.readthedocs.io/

---

## Author

**Sai Anirudh Godavarthi**

Master's Student – Electrical and Computer Engineering

University of Missouri–Kansas City (UMKC)

Course: ECE 5578 – Multimedia Communication

Research Interests:

- Digital Signal Processing
- Deep Learning
- Image Processing
- Wireless Communications
- Embedded Systems
- Neural Image Compression

---

## Acknowledgment

This project was developed as part of the graduate-level
Multimedia Communication course at the University of
Missouri–Kansas City.

The project explores the practical implementation of
learning-based image compression, entropy modeling,
and rate–distortion optimization for SAR imagery.

---

If you find this project useful, consider giving the
repository a star.

**Thank you for visiting this repository!**
