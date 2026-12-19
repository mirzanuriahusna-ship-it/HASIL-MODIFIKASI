# HASIL-REPLIKASI DAN MODIFIKASI
# Replication and Genetic Algorithm-Based Hyperparameter Optimization of CNN-LSTM for Residential Electricity Consumption Forecasting

## 1. Project Overview
This repository contains the implementation of CNN-LSTM replication and Genetic Algorithm (GA)-based hyperparameter optimization for residential electrical power consumption forecasting. The original CNN-LSTM architecture is based on the study conducted by Kim and Cho (2019). This research replicates the original architecture under computational resource constraints and extends it through GA-based hyperparameter optimization. Both the replication and proposed methods are implemented in a single Google Colab notebook using identical dataset subsets and outer cross-validation partitions.
## 2. Research Objectives
- Replicate the original CNN-LSTM architecture.
- Evaluate replication performance under computational resource constraints.
- Develop GA-based hyperparameter optimization.
- Investigate predictive performance and model complexity.
- Compare the original, replicated, and proposed methods.
## 3. Repository Structure
| File | Description |
|---|---|
| README.md | Project documentation and execution instructions |
| Hasil Modifikasi.ipynb | Complete replication and GA-CNN-LSTM implementation |
## 4. Dataset
This study uses the Individual Household Electric Power Consumption (IHEPC) dataset from the UCI Machine Learning Repository.
Dataset source:
https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
Dataset DOI:
https://doi.org/10.24432/C58K54
### Dataset Characteristics
| Characteristic | Value |
|---|---:|
| Original observations | 2,075,259 |
| Missing observations | 25,979 |
| Cleaned observations | 2,049,280 |
| Sampled observations | 9,731 |
| Sampling proportion | 0.4748% |
| Temporal blocks | 47 |
| Temporal resolution | 1 minute |
| Input features | 10 |
| Input sequence length | 60 |
| Forecast horizon | 60 minutes |
| Valid input-output pairs | 4,138 |
Due to computational resource limitations, proportionate stratified temporal block sampling was employed to construct a reduced dataset.
The same dataset subset was used for both the CNN-LSTM replica and GA-CNN-LSTM.
## 5. Experimental Environment
The experiments were conducted using Google Colab with GPU acceleration.
| Component | Configuration |
|---|---|
| Platform | Google Colab |
| Operating system | Linux |
| Architecture | x86_64 |
| Python | 3.13.18 |
| GPU runtime | NVIDIA T4 |
| Deep learning framework | TensorFlow / Keras |
| Random seed | 42 |
### Library Versions
The following versions were recorded in the notebook environment verification outputs.
| Library | Version |
|---|---|
| NumPy | 2.4.6 |
| Pandas | 2.2.3 |
| Matplotlib | 3.10.0 |
| SciPy | 1.16.3 |
| Statsmodels | 0.15.0 |
| Scikit-learn | 1.6.1 |
| TensorFlow | 2.21.0 |
| Keras | 3.15.1 |
| Joblib | 1.6.0 |
| PyYAML | 6.0.4 |
| Jedi | 0.20.2 |
Library versions may differ in future Google Colab runtimes. The notebook includes environment verification cells to inspect installed dependencies.
## 6. How to Run
### Step 1 — Download the Notebook
Download the following notebook from this repository:
Hasil Modifikasi.ipynb
### Step 2 — Open Google Colab
Open:
https://colab.research.google.com/
Select:
File > Upload notebook
Upload the downloaded notebook.
### Step 3 — Enable GPU Acceleration
Select:
Runtime > Change runtime type
Choose a GPU hardware accelerator.
GPU acceleration is recommended because the experiments involve multiple deep learning models, 10-fold cross-validation, and repeated GA fitness evaluations.
### Step 4 — Prepare the Dataset
1. Download the IHEPC dataset from the UCI Machine Learning Repository.
2. Extract the downloaded ZIP archive.
3. Locate the following dataset file:
   household_power_consumption.txt
4. Run the dataset loading cell in the notebook.
5. Upload the extracted TXT file when prompted.
The notebook automatically reads the semicolon-separated dataset and identifies missing values represented by "?".
### Step 5 — Verify the Environment
Execute the initial environment verification cells.
The notebook checks:
- Python version
- Installed library versions
- TensorFlow availability
- GPU availability
- Dependency consistency
- Basic neural network functionality
The notebook also includes installation commands for PyYAML and Jedi.
### Step 6 — Execute the Notebook Sequentially
Execute the notebook from the first cell to the final cell in the original order.
The experimental workflow consists of:
1. Environment verification
2. Dataset loading and inspection
3. Missing-value removal
4. Temporal block identification
5. Proportionate stratified temporal block sampling
6. Feature engineering
7. GroupKFold cross-validation
8. Fold-based normalization
9. Sliding-window construction
10. Machine learning baseline experiments
11. Deep learning baseline experiments
12. CNN-LSTM replication
13. Genetic Algorithm configuration
14. Hyperparameter optimization
15. Final GA-CNN-LSTM training
16. Performance comparison
17. Statistical and complexity analysis
18. Results visualization and export
Google Drive authorization is required when the notebook requests access for checkpoint storage.
### Step 7 — Checkpoint Management
The notebook supports checkpoint saving and restoration to reduce repeated computation.
The default Google Drive directories are:
```text
MyDrive/
└── CNN_LSTM_Replication/
    └── GA_CNN_LSTM/
        └── Final_Training/
```
Existing checkpoints and result files may cause completed experiments to be skipped automatically.
For a complete experiment from scratch, use a clean output directory or back up and remove existing experiment checkpoints and cached result files before execution.
The baseline deep learning experiment also uses the following local result file:
`deep_learning_results.csv`
Do not reuse results or checkpoints generated using incompatible experimental configurations.
## 7. CNN-LSTM Replication
The replicated CNN-LSTM retains the fundamental architecture proposed by Kim and Cho (2019).
### Model Architecture
| Layer | Configuration |
|---|---|
| Input | 60 × 10 |
| Conv2D 1 | 64 filters |
| Activation | ReLU |
| Max Pooling 1 | 2 × 1 |
| Conv2D 2 | 64 filters |
| Activation | ReLU |
| Max Pooling 2 | 2 × 1 |
| TimeDistributed | Flatten |
| LSTM | 64 units |
| Dense | 32 units |
| Output | 60 units |
| Trainable parameters | 192,988 |
### Training Configuration
| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss function | MSE |
| Learning rate | 0.001 |
| Batch size | 512 |
| Training epochs | 100 |
| Cross-validation | 10-fold GroupKFold |
| Random seed | 42 |
### Replication Results
| Metric | Original Study | CNN-LSTM Replica |
|---|---:|---:|
| MSE | 0.3738 | 0.8973 |
| RMSE | 0.6114 | 0.9246 |
| MAE | 0.3493 | 0.6541 |
| MAPE (%) | 34.84 | 108.20 |
| Trainable parameters | 192,988 | 192,988 |
Architectural replication was achieved by maintaining the original network topology and parameter count.
However, equivalent predictive performance was not achieved under the reduced-data experimental conditions.
## 8. Proposed GA-CNN-LSTM
The proposed method integrates a Genetic Algorithm with CNN-LSTM to automate hyperparameter selection while preserving the fundamental network topology.
### Hyperparameter Search Space
| Hyperparameter | Candidate Values |
|---|---|
| Conv2D 1 filters | 16, 32, 64 |
| Conv2D 2 filters | 16, 32, 64 |
| LSTM units | 16, 32, 64 |
| Dense units | 16, 32, 64 |
| Learning rate | 0.0001, 0.0005, 0.001, 0.005 |
| Batch size | 64, 128, 256, 512 |
Total possible hyperparameter combinations: 1,296.
### Genetic Algorithm Configuration
| Parameter | Value |
|---|---|
| Population size | 6 |
| Number of generations | 5 |
| Selection method | Tournament selection |
| Tournament size | 3 |
| Crossover method | Single-point crossover |
| Crossover probability | 0.80 |
| Mutation method | Discrete gene mutation |
| Mutation probability | 0.20 per gene |
| Elitism | 1 individual |
| Fitness function | Validation MSE |
| Fitness evaluation epochs | 20 |
| Final training epochs | 100 |
| Inner validation ratio | 20% |
| Outer cross-validation | 10 folds |
| Fitness caching | Enabled |
| Random seed | 42 |
GA optimization is conducted independently within each outer fold.
The selected hyperparameter configuration is subsequently used to train a new CNN-LSTM model using the entire outer training fold.
The outer test fold remains excluded from hyperparameter optimization.
## 9. Experimental Results
### GA Optimization Results
| Indicator | Value |
|---|---:|
| Initial mean best fitness | 0.5427 |
| Final mean best fitness | 0.5134 |
| Fitness reduction | 5.41% |
### Predictive Performance Comparison
| Metric | CNN-LSTM Replica | GA-CNN-LSTM | Reduction |
|---|---:|---:|---:|
| MSE | 0.8973 | 0.8486 | 5.43% |
| RMSE | 0.9246 | 0.8744 | 5.43% |
| MAE | 0.6541 | 0.6163 | 5.79% |
| MAPE (%) | 108.20 | 97.62 | 9.78% |
| Trainable parameters | 192,988 | 57,871.2 | 70.01% |
### Statistical Analysis
A corrected resampled t-test was employed to assess performance differences while accounting for overlapping cross-validation training sets.
| Metric | p-value |
|---|---:|
| MSE | 0.7001 |
| RMSE | 0.4701 |
| MAE | 0.4919 |
| MAPE | 0.4450 |
All p-values exceed the significance level of 0.05.
Although GA-CNN-LSTM achieved lower mean prediction errors and substantially reduced model complexity, statistically significant predictive superiority was not established.
## 10. Generated Results and Artifacts
The notebook generates experimental results, trained models, prediction data, statistical analyses, and visualizations.
The principal output files include:
| File | Description |
|---|---|
| deep_learning_results.csv | Deep learning baseline results |
| GA_Evolution_Results.csv | GA candidate evaluation results |
| GA_Evolution_History.csv | Fitness evolution history |
| GA_Optimal_Chromosomes.csv | Selected hyperparameters |
| GA_Mean_Fitness_History.csv | Mean GA fitness evolution |
| GA_Final_Test_Results.csv | Final GA-CNN-LSTM test results |
| GA_Final_Performance_Summary.csv | Proposed model performance summary |
| GA_Fold_Comparison.csv | Fold-wise performance comparison |
| GA_Performance_Comparison.csv | Overall performance comparison |
| GA_Complexity_Comparison.csv | Model complexity comparison |
| Paper_Replica_Proposed_Comparison.csv | Original, replica, and proposed comparison |
| Final_Statistical_Analysis.csv | Statistical significance analysis |
| Final_Baseline_Reproducibility_Audit.csv | Baseline reproducibility assessment |
| Final_Forecast_Horizon_Analysis.csv | Forecast horizon error analysis |
| FINAL_SCIENTIFIC_RESULTS.csv | Final consolidated experimental results |
Trained models and checkpoints are saved to the configured Google Drive directories.
## 11. Reproducibility and Limitations
The notebook uses fixed random seeds, identical dataset subsets, and consistent outer cross-validation partitions.
However, numerical results may vary due to differences in:
- Hardware and GPU availability
- TensorFlow and Keras versions
- Weight initialization
- Stochastic training processes
- Runtime environment
- Computational determinism
The principal limitations of this research include:
- Reduced dataset size
- Limited GA search budget
- Increased cross-fold performance variability
- Non-chronological GroupKFold evaluation
- Absence of statistically significant predictive improvement
The reduction in trainable parameters does not necessarily imply a reduction in total computational cost because GA requires repeated candidate model training.
## 12. References and Code Attribution
### Original Reference Paper
T.-Y. Kim and S.-B. Cho, "Predicting residential energy consumption using CNN-LSTM neural networks," Energy, vol. 182, pp. 72–81, 2019.
DOI: https://doi.org/10.1016/j.energy.2019.05.230
### Dataset Attribution
G. Hebrail and A. Berard, "Individual Household Electric Power Consumption," UCI Machine Learning Repository, 2006.
DOI: https://doi.org/10.24432/C58K54
### Software Libraries
This implementation uses the following third-party software libraries:
- TensorFlow
- Keras
- NumPy
- Pandas
- Scikit-learn
- SciPy
- Statsmodels
- Matplotlib
- Joblib
- PyYAML
The CNN-LSTM architecture was implemented based on the methodology described by Kim and Cho (2019).
lt interpretation, and documentation refinement.
