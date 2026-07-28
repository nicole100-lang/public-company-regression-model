# public-company-regression-model
# Target Quarterly Revenue Analysis

## Overview

This project analyzes **Target Corporation's quarterly revenue** using Python and an ordinary least squares regression model.

The analysis examines whether Target's quarterly revenue can be explained by:

- A long-term growth trend
- The recurring fiscal fourth-quarter holiday increase
- A structural change in revenue beginning in fiscal 2020

The dataset contains **93 quarterly observations** covering fiscal Q4 2000 through fiscal Q4 2023. Revenue is reported in **USD millions**.

## Business Question

How much of Target's quarterly revenue pattern can be explained by time, holiday-season demand, and the change in revenue beginning in fiscal 2020?

## Dataset

The notebook uses the following CSV file:

```text
qSales_2024.csv
```

The full dataset contains quarterly sales information for multiple companies. The analysis filters the dataset for Target Corporation using its ticker symbol:

```python
target_sales = qSales.loc[qSales["tic"] == "TGT"].copy()
```

Important variables include:

| Variable | Description |
|---|---|
| `datadate` | Quarter-end date |
| `fyearq` | Fiscal year |
| `fqtr` | Fiscal quarter |
| `tic` | Company ticker |
| `conm` | Company name |
| `saleq` | Quarterly revenue in USD millions |

The filtered Target dataset contains 93 observations with no missing values in the displayed variables.

## Libraries Used

The analysis uses the following Python libraries:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
```

To make financial values easier to read, scientific notation is removed:

```python
pd.options.display.float_format = "{:,.2f}".format
```

## Analysis Process

The project follows these steps:

1. Import the required Python libraries.
2. Load the quarterly sales dataset.
3. Filter the dataset for Target Corporation.
4. Check the data types and missing values.
5. Visualize Target's quarterly revenue.
6. Create a time variable and two dummy variables.
7. Build an OLS regression model.
8. Compare actual revenue with predicted revenue.
9. Calculate the model's mean absolute percentage error.

## Exploratory Analysis

Target's quarterly revenue was plotted over time to identify patterns.

```python
plt.figure(figsize=(10, 6))
plt.title("Target Quarterly Revenue")
plt.xlabel("Time")
plt.ylabel("Revenue ($M)")
plt.plot(
    target_sales["datadate"],
    target_sales["saleq"],
    marker="o"
)
plt.xticks(rotation=90)
plt.show()
```

The graph shows:

- A general upward trend in quarterly revenue
- A repeating revenue increase every fiscal fourth quarter
- A noticeable increase in Target's revenue level beginning around fiscal 2020

## Model Variables

### Time Variable

A time variable was created that increases by one for every quarterly observation.

```python
target_sales["time"] = range(1, len(target_sales) + 1)
```

This variable captures Target's long-term revenue trend.

### Holiday Dummy Variable

```python
target_sales["holiday_dv"] = np.where(
    target_sales["fqtr"] == 4,
    1,
    0
)
```

The `holiday_dv` variable equals:

- `1` during Target's fiscal fourth quarter
- `0` during all other quarters

Target's fiscal fourth quarter includes the holiday shopping season and usually produces higher revenue than the other quarters.

### COVID-Era Dummy Variable

```python
target_sales["covid_dv"] = np.where(
    target_sales["fyearq"] >= 2020,
    1,
    0
)
```

The `covid_dv` variable equals:

- `1` for fiscal 2020 and later
- `0` for fiscal years before 2020

This variable captures the structural increase in Target's revenue beginning in fiscal 2020.

## Regression Model

The regression model predicts Target's quarterly revenue using:

- Time
- Holiday-quarter status
- COVID-era status

```python
x = target_sales.loc[:, ["time", "holiday_dv", "covid_dv"]]
x = sm.add_constant(x)

y = target_sales.loc[:, "saleq"]

model_target = sm.OLS(y, x).fit()
```

The estimated regression equation is:

```text
Predicted Revenue =
9,447.95
+ 130.01 × Time
+ 4,835.37 × Holiday Dummy
+ 4,233.24 × COVID-Era Dummy
```

## Regression Results

| Measure | Result |
|---|---:|
| Number of observations | 93 |
| R-squared | 0.946 |
| Adjusted R-squared | 0.944 |
| F-statistic | 517.8 |
| Intercept | $9,447.95 million |
| Time coefficient | $130.01 million |
| Holiday-quarter coefficient | $4,835.37 million |
| COVID-era coefficient | $4,233.24 million |
| Mean absolute percentage error | 6.58% |

All three explanatory variables had p-values below 0.001 in the regression model.

## Interpretation

Holding the other variables constant:

- Target's underlying quarterly revenue increased by approximately **$130 million per quarter**.
- Target's fiscal fourth-quarter revenue was approximately **$4.84 billion higher** than a typical non-holiday quarter.
- Revenue from fiscal 2020 onward was approximately **$4.23 billion higher** than the level predicted by the time trend and holiday effect alone.
- The model explains approximately **94.6% of the variation** in Target's quarterly revenue.

## Actual vs. Predicted Revenue

The model's fitted revenue was compared with Target's actual quarterly revenue.

```python
target_sales["predicted_saleq"] = model_target.predict(x)

plt.figure(figsize=(10, 6))
plt.title("Target Actual vs. Predicted Quarterly Revenue")
plt.xlabel("Time")
plt.ylabel("Revenue ($M)")

plt.plot(
    target_sales["datadate"],
    target_sales["saleq"],
    marker="o",
    label="Actual Revenue"
)

plt.plot(
    target_sales["datadate"],
    target_sales["predicted_saleq"],
    marker="o",
    label="Predicted Revenue"
)

plt.xticks(rotation=90)
plt.legend()
plt.show()
```

The predicted values follow the general growth trend and reproduce the recurring fiscal fourth-quarter revenue increases.

## Model Performance

The model was evaluated using mean absolute percentage error.

```python
model_target_assessment = target_sales.copy()

model_target_assessment[
    "model_target_predicted_revenue"
] = model_target.predict(x)

model_target_assessment[
    "model_target_abs_pct_error"
] = abs(
    (
        model_target_assessment["saleq"]
        - model_target_assessment[
            "model_target_predicted_revenue"
        ]
    )
    / model_target_assessment["saleq"]
)

mape = model_target_assessment[
    "model_target_abs_pct_error"
].mean()
```

The model produced a MAPE of approximately:

```text
6.58%
```

This means that the model's predicted quarterly revenue differed from Target's actual quarterly revenue by approximately **6.6% on average**.

Because the model was evaluated using the same observations used to estimate it, this result represents an **in-sample performance measure**.

## Key Findings

The analysis identifies three major patterns in Target's quarterly revenue:

1. **Long-term growth**

   Target's revenue generally increased throughout the sample period.

2. **Holiday seasonality**

   Target consistently earned more revenue during fiscal Q4 because this period includes the holiday shopping season.

3. **Post-2020 revenue increase**

   Target's revenue level increased beginning in fiscal 2020, even after accounting for the time trend and holiday-quarter effect.

## Requirements

The project requires Python 3 and the following packages:

```text
pandas
numpy
matplotlib
statsmodels
```

Install the required packages using:

```bash
pip install pandas numpy matplotlib statsmodels
```

## How to Run the Project

1. Clone or download this repository.
2. Place `qSales_2024.csv` in the same folder as the notebook.
3. Open `AFM244_Quiz8.ipynb` in Google Colab or Jupyter Notebook.
4. Run the notebook cells from top to bottom.

To open the notebook using Jupyter:

```bash
jupyter notebook AFM244_Quiz8.ipynb
```

## Suggested Repository Structure

```text
target-quarterly-revenue-analysis/
├── AFM244_Quiz8.ipynb
├── qSales_2024.csv
└── README.md
```

Do not upload the CSV publicly when its licence or course restrictions prohibit redistribution.

## Limitations

- The model is historical and descriptive rather than a validated future forecast.
- The model only analyzes quarterly revenue.
- The MAPE was calculated using the same data used to estimate the model.
- The COVID-era dummy assumes that the revenue increase beginning in 2020 is a permanent level shift.
- The model does not directly account for inflation, store growth, promotions, economic conditions, e-commerce expansion, or changes in Target's strategy.
- The low Durbin-Watson statistic suggests that positive serial correlation may remain in the regression residuals.
- A more advanced forecasting model could include lagged revenue, separate quarterly dummy variables, inflation measures, or time-series forecasting methods.

## Conclusion

Target's quarterly revenue demonstrates a strong upward trend, a large and consistent fiscal fourth-quarter holiday effect, and a higher revenue level beginning in fiscal 2020.

The regression model fits the historical data well, explaining approximately 94.6% of the variation in quarterly revenue and producing an in-sample MAPE of approximately 6.6%.

However, the results summarize historical revenue patterns and should not be treated as an investment recommendation or a guaranteed forecast of Target's future performance.
