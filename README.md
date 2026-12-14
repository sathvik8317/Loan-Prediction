# Loan Prediction

A Jupyter notebook that predicts whether a home-loan application gets approved, from details like income, loan amount and credit history. It cleans the data, draws a few charts, and compares two models: a decision tree and a small neural network (MLP).

## The data

`loan.csv` has 614 applications and 13 columns:

| Column | Meaning |
| --- | --- |
| `Loan_ID` | Application ID (dropped before training) |
| `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed` | Applicant details |
| `ApplicantIncome`, `CoapplicantIncome` | Incomes |
| `LoanAmount`, `Loan_Amount_Term` | Size and length of the loan |
| `Credit_History` | 1 or 0 |
| `Property_Area` | Urban, Semiurban or Rural |
| `Loan_Status` | The target: `Y` approved, `N` not approved |

Several columns have missing values, with `Credit_History` (50) and `Self_Employed` (32) missing the most.

## What the notebook does

1. **Explore.** Looks at column types, missing values and the approved vs rejected counts.
2. **Visualize.** Count plots of loan status (also split by education), box plots and histograms of the numeric columns.
3. **Clean.**
   - Takes the log of `ApplicantIncome` (`log1p`) to shrink its long tail.
   - Fills missing numbers with the median and missing categories with the most common value.
   - Turns categories into numbers with `LabelEncoder`.
   - Scales the numeric columns with `StandardScaler`.
   - Drops `Loan_ID`.
4. **Split.** 80% train, 20% test (`random_state=42`), so 123 rows are held out.
5. **Train and compare two models.**
   - A decision tree (`DecisionTreeClassifier`).
   - An MLP in Keras: Dense 64 (ReLU), Dropout 0.5, Dense 32 (ReLU), Dense 2 (softmax), Adam, 20 epochs, batch size 16.
6. **Compare.** Prints the test accuracy of both and draws a bar chart.

## Results

From the outputs saved in the notebook, on the 123 test rows:

| Model | Test accuracy |
| --- | --- |
| Decision tree | 0.691 |
| MLP | 0.789 |

The MLP's number can change a little each time you run it, because no random seed is set for TensorFlow.

## Requirements

- Python 3 with Jupyter, or Google Colab
- `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `tensorflow`

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow jupyter
```

## How to run

**On Google Colab (how it was made).** Open `Loan_Prediction.ipynb` in Colab, upload `loan.csv` to the session's files, and run all cells. The notebook reads the file from `/content/loan.csv`.

**Locally.**

```bash
git clone https://github.com/sathvik8317/Loan-Prediction
cd Loan-Prediction
jupyter notebook Loan_Prediction.ipynb
```

Before running, change the load line so it points to the file in the repo:

```python
data = pd.read_csv("loan.csv")
```

Then run the cells from top to bottom.

## Project layout

```
Loan-Prediction/
├── Loan_Prediction.ipynb   the whole project: cleaning, charts, models, comparison
├── loan.csv                614 loan applications
└── LICENSE
```
