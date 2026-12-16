# Optimal Fuzzy Modeling: Offline Gradient Descent, Online RLS and the Box-Jenkins Gas Furnace

Identification of fuzzy systems from data in three stages, with full mathematical derivations, modular Python code, and technical reports.
University project for the course *Introduction to Artificial Intelligence (AI)*.

**Author:** Farzad Farsinia

| Part | Data | Method | Main result |
|---|---|---|---|
| **A** | $g(x)=\sin x + x^2$ on $[-2,2]$ | Offline batch gradient descent (all parameters trained) | Test RMSE **0.0101** with 7 rules |
| **B** | $g(x)=e^{x/2}+\cos 2x$ on $[-3,3]$, clean and noisy | Online recursive least squares (RLS) with covariance analysis | Test RMSE **0.0083** (clean), **0.095** (noise $\sigma_v=0.3$) |
| **C** | Real Box-Jenkins gas furnace, 296 samples | Both methods compared, plus a linear ARX baseline | One-step test RMSE **0.64 to 0.67** (CO2 %), $R^2\approx0.92$ |

A short visual summary of the whole project is in [`docs/Project_Overview_Portfolio.pdf`](docs/Project_Overview_Portfolio.pdf).

## The model

Singleton fuzzifier, product inference, Gaussian membership functions, center-average defuzzifier:

$$f(\mathbf{x})=\frac{\sum_{l=1}^{M}\theta_l\,z_l(\mathbf{x})}{\sum_{m=1}^{M}z_m(\mathbf{x})}=\boldsymbol\theta^{T}\mathbf{b}(\mathbf{x}),\qquad z_l(\mathbf{x})=\exp\Big[-\sum_i\Big(\frac{x_i-c_{il}}{\sigma_{il}}\Big)^2\Big]$$

* **Offline:** gradient descent on $\theta_l, c_{il}, \sigma_{il}$ minimising $J=\frac{1}{2N}\sum e^2$.
* **Online:** RLS on $\theta$ with fixed antecedents, $K(k)=\frac{P(k-1)b}{1+b^TP(k-1)b}$, $\theta(k)=\theta(k-1)+K(k)e(k)$, $P(k)=P(k-1)-K(k)b^TP(k-1)$.

## Repository structure

```
part_a_offline_gradient_descent/   Part A: 6 steps, main.py, save_figures.py
part_b_online_rls/                 Part B: 6 steps, main.py, save_figures.py
part_c_gas_furnace_benchmark/      Part C: 5 steps, main.py, save_figures.py, gas-furnace.csv
docs/                              Technical reports (PDF) and a project overview
```

Each part has one script per step, a shared core module, and a single entry point `main.py` that runs all steps and shows the figures one by one.

## How to run

```bash
pip install -r requirements.txt

cd part_a_offline_gradient_descent
python main.py            # figures appear one by one; close a window to see the next

# to save all figures as 300 dpi PNG files (no windows) into ./figures
python save_figures.py
```

Run Parts B and C the same way from their own folders (`part_b_online_rls`, `part_c_gas_furnace_benchmark`).

## What each part does

### Part A: offline fuzzy modeling by gradient descent
* Analytical gradients for the consequents, centers and widths.
* Three initial conditions and four learning rates (0.05, 0.2, 0.5, 2.0).
* A learning rate of 2.0 is unstable, 0.5 is the best (train RMSE 0.0102).
* Train and test errors are equal (0.0102 vs 0.0101): no over-fitting.

![Learning curves](docs/images/A2.jpg)
![Validation](docs/images/A5.jpg)

### Part B: online modeling with RLS
* Streaming RLS, $P(0)=10^3 I$, compared with the batch least-squares solution (largest parameter difference $2.5\times10^{-3}$).
* Analysis of $P(k)$ and $\mathrm{trace}(P)$: it falls from 11000 to about 8 and does not depend on the output noise.
* White Gaussian noise at several levels and a 100-run Monte-Carlo test: mean test RMSE 0.0710 against the theoretical $\sigma_v\sqrt{M/N}=0.0704$.

![Parameter convergence](docs/images/B3.jpg)
![Clean vs noisy](docs/images/B5.jpg)

### Part C: Box-Jenkins gas furnace
* Input: gas flow rate. Output: CO2 concentration of the exhaust gas. 296 samples, one every 9 s.
* Cross-correlation shows a dead time of about 5 samples (45 s). NARX model $y(k)=f\big(y(k-1),u(k-4)\big)$ with 6 rules initialised by k-means.
* Chronological split (204 training / 88 test samples), scaling from training data only.

| Model | Train RMSE | Test RMSE | Test R² |
|---|---|---|---|
| Offline fuzzy (gradient descent) | 0.280 | 0.645 | 0.921 |
| Online fuzzy (RLS, frozen parameters) | 0.337 | 0.672 | 0.915 |
| Online fuzzy (RLS, streaming) | 0.694* | 0.636 | 0.923 |
| Linear ARX baseline | 0.291 | 0.724 | 0.901 |

\* includes the initial learning transient (0.367 after the first 30 samples).

Offline and online models are equally accurate on test data, but RLS needs 6 instead of 30 parameters and about 2 ms instead of 0.22 s. Both fuzzy models are only 7 to 12 % better than a linear model, because the furnace is nearly linear.

![Rule centers](docs/images/C2.jpg)
![Test comparison](docs/images/C5.jpg)

## Figures

All 59 figures of the project (downscaled JPEG copies; running `save_figures.py` regenerates them at 300 dpi):

* [Part A figures (18)](docs/figures/part_a)
* [Part B figures (24)](docs/figures/part_b)
* [Part C figures (17)](docs/figures/part_c)

## Reports

If GitHub's PDF preview does not load in your browser, use the download button on the file page.

* [Part A report](docs/Report_Part_A_Offline_Gradient_Descent.pdf)
* [Part B report](docs/Report_Part_B_Online_RLS.pdf)
* [Part C report](docs/Report_Part_C_Gas_Furnace.pdf), including a review of Sugeno and Yasukawa, "A fuzzy-logic-based approach to qualitative modeling", *IEEE Trans. Fuzzy Systems*, 1993, which uses the same data set.

## Data

The gas-furnace data are the classical Box-Jenkins data (G. E. P. Box and G. M. Jenkins, *Time Series Analysis: Forecasting and Control*, 1970), obtained from https://openmv.net/file/gas-furnace.csv.
