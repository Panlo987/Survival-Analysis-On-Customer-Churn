# Generated from: SurvivalAnalysisPJSKSVBBLJ.ipynb
# Converted at: 2026-12-25T17:50:30.248Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# # Customer Churn Survival Analysis
# ### Reproducible Google Colab notebook
# 
# **Data:** IBM Telco Customer Churn CSV. The notebook prompts you to upload the CSV. The analysis uses `tenure` as duration and `Churn` as the event indicator (1 = churned, 0 = right-censored).
# 
# > Exact estimates may vary slightly with the CSV version and software versions. Interpret the Cox hazard ratios cautiously if proportional-hazards diagnostics show violations.
# 


# ## 1. Install and import packages


# Install survival-analysis tools in the current Colab runtime.
%pip -q install lifelines

# Import data, plotting, and survival-analysis libraries.
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from google.colab import files
from IPython.display import display

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test
from lifelines.utils import concordance_index

# Use a clean, readable plotting style for all figures.
plt.style.use("seaborn-v0_8-whitegrid")


# ## 2. Upload and inspect the CSV


# Upload the Telco Customer Churn CSV from your computer.
uploaded = files.upload()

# Read the first uploaded file into a pandas DataFrame.
file_name = next(iter(uploaded))
df = pd.read_csv(io.BytesIO(uploaded[file_name]))

# Clean column names and remove accidental spaces from text values.
df.columns = df.columns.str.strip()
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# Convert TotalCharges to numeric; the source file may contain blank strings.
if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Show the dataset size and a few rows so the input can be checked.
print(f"Rows: {len(df):,} | Columns: {df.shape[1]}")
display(df.head())


# ## 3. Prepare survival variables


# Check that the columns required for this analysis exist.
required_columns = {"tenure", "Churn", "Contract", "MonthlyCharges"}
missing_columns = required_columns - set(df.columns)
if missing_columns:
    raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

# Keep records with valid duration, event status, contract, and monthly charge.
analysis = df.dropna(subset=["tenure", "Churn", "Contract", "MonthlyCharges"]).copy()

# Convert churn status to an event indicator: 1 = churn, 0 = still active/censored.
analysis["event"] = analysis["Churn"].map({"Yes": 1, "No": 0})
analysis = analysis.dropna(subset=["event"])
analysis["event"] = analysis["event"].astype(int)

# Tenure should be positive for the survival models; report and remove zero-month rows.
zero_tenure = (analysis["tenure"] <= 0).sum()
print(f"Rows removed for non-positive tenure: {zero_tenure}")
analysis = analysis[analysis["tenure"] > 0].copy()

# Display counts that should be comparable to the presentation's dataset summary.
print(f"Usable records: {len(analysis):,}")
print(f"Churn events: {analysis['event'].sum():,}")
print(f"Right-censored customers: {(analysis['event'] == 0).sum():,}")
print(f"Event rate: {analysis['event'].mean():.1%}")
print("Contract types:", sorted(analysis["Contract"].unique()))


# ## 4. Kaplan–Meier retention curves by contract


# Fit one Kaplan–Meier estimator for each contract group.
kmf = KaplanMeierFitter()
fig, ax = plt.subplots(figsize=(8, 5))

contract_order = ["Month-to-month", "One year", "Two year"]
for contract in contract_order:
    group = analysis[analysis["Contract"] == contract]
    if len(group) == 0:
        continue

    # Fit and draw the group's estimated probability of remaining a customer.
    kmf.fit(
        durations=group["tenure"],
        event_observed=group["event"],
        label=f"{contract} (n={len(group):,})"
    )
    kmf.plot_survival_function(ax=ax, ci_show=True, linewidth=2)

# Label the plot in plain language.
ax.set(
    title="Customer retention by contract type",
    xlabel="Tenure (months)",
    ylabel="Estimated probability of remaining a customer",
    ylim=(0, 1.02)
)
ax.legend(title="Contract")
plt.tight_layout()
plt.show()

# Calculate and display each group's median survival time, when estimable.
median_rows = []
for contract in contract_order:
    group = analysis[analysis["Contract"] == contract]
    if len(group) == 0:
        continue
    estimator = KaplanMeierFitter().fit(group["tenure"], group["event"])
    median_rows.append({
        "Contract": contract,
        "Customers": len(group),
        "Median retention (months)": estimator.median_survival_time_
    })

display(pd.DataFrame(median_rows))


# ## 5. Compare the survival curves with a log-rank test


# The multivariate log-rank test checks whether survival curves differ across contracts.
logrank = multivariate_logrank_test(
    event_durations=analysis["tenure"],
    groups=analysis["Contract"],
    event_observed=analysis["event"]
)

print(f"Log-rank chi-square: {logrank.test_statistic:.2f}")
print(f"Degrees of freedom: {len(analysis['Contract'].unique()) - 1}")
print(f"p-value: {logrank.p_value:.3g}")


# ## 6. Cox proportional-hazards models
# The crude charge model estimates the monthly-charge association without contract adjustment. The adjusted model includes contract type and monthly charges together. Monthly charges are expressed per **$10** increase for easier interpretation. Month-to-month is the contract reference group.


# Create contract indicator columns; month-to-month is the reference category.
cox_data = analysis[["tenure", "event", "Contract", "MonthlyCharges"]].copy()
contract_dummies = pd.get_dummies(
    cox_data["Contract"],
    prefix="Contract",
    drop_first=True,
    dtype=int
)

# Scale monthly charges so the coefficient represents a $10 increase.
cox_data["Charges_per_10"] = cox_data["MonthlyCharges"] / 10

# Prepare the adjusted model data with duration, event, and predictors.
adjusted_data = pd.concat(
    [cox_data[["tenure", "event", "Charges_per_10"]], contract_dummies],
    axis=1
)

# Fit a crude model using monthly charges alone.
crude_data = cox_data[["tenure", "event", "Charges_per_10"]].copy()
crude_model = CoxPHFitter()
crude_model.fit(crude_data, duration_col="tenure", event_col="event")

# Fit an adjusted model with contract type and monthly charges.
adjusted_model = CoxPHFitter()
adjusted_model.fit(adjusted_data, duration_col="tenure", event_col="event")

# Display the adjusted-model coefficients, hazard ratios, confidence intervals, and p-values.
display(adjusted_model.summary[[
    "coef", "exp(coef)", "exp(coef) lower 95%",
    "exp(coef) upper 95%", "p"
]].rename(columns={
    "coef": "Coefficient",
    "exp(coef)": "Hazard ratio",
    "exp(coef) lower 95%": "95% CI lower",
    "exp(coef) upper 95%": "95% CI upper",
    "p": "p-value"
}).round(4))


# ### Simple hazard-ratio plot


# Plot adjusted hazard ratios and their 95% confidence intervals on a log scale.
summary = adjusted_model.summary.copy()
plot_rows = summary.reset_index().rename(columns={"covariate": "Predictor"})
plot_rows = plot_rows.sort_values("exp(coef)")

fig, ax = plt.subplots(figsize=(8, 4.5))
y_positions = np.arange(len(plot_rows))
hazards = plot_rows["exp(coef)"].to_numpy()
lower = plot_rows["exp(coef) lower 95%"].to_numpy()
upper = plot_rows["exp(coef) upper 95%"].to_numpy()

# Horizontal error bars show the confidence interval for each hazard ratio.
ax.errorbar(
    hazards,
    y_positions,
    xerr=[hazards - lower, upper - hazards],
    fmt="o",
    color="#168C8C",
    ecolor="#777777",
    capsize=3
)

# A hazard ratio of 1 represents no association with the event rate.
ax.axvline(1, color="#B8860B", linestyle="--", linewidth=1)
ax.set_xscale("log")
ax.set_yticks(y_positions)
ax.set_yticklabels(plot_rows["Predictor"])
ax.set_xlabel("Adjusted hazard ratio (log scale)")
ax.set_title("Cox model: contract type and monthly charges")
plt.tight_layout()
plt.show()

# Print the crude monthly-charge effect next to the adjusted result.
print("Monthly charges, crude model — HR per $10:")
print(crude_model.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].round(4))
print("\nMonthly charges, adjusted model — HR per $10:")
print(adjusted_model.summary.loc["Charges_per_10", [
    "exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"
]].round(4))


# ## 7. Check the proportional-hazards assumption


# Test whether each Cox-model coefficient appears to vary over time.
# Small p-values can indicate a violation of the proportional-hazards assumption.
ph_test = proportional_hazard_test(adjusted_model, adjusted_data, time_transform="rank")
display(ph_test.summary.round(4))

# Compute scaled Schoenfeld residuals once and plot a simple trend diagnostic.
residuals = adjusted_model.compute_residuals(adjusted_data, kind="scaled_schoenfeld")
variables = list(residuals.columns)
fig, axes = plt.subplots(
    nrows=len(variables),
    ncols=1,
    figsize=(8, 3 * len(variables)),
    squeeze=False
)

for ax, variable in zip(axes.ravel(), variables):
    # Scatter residuals against observed event time and add a zero reference line.
    ax.scatter(
        residuals.index,
        residuals[variable],
        s=10,
        alpha=0.35,
        color="#168C8C"
    )
    ax.axhline(0, color="#B8860B", linestyle="--", linewidth=1)
    ax.set_title(f"Scaled Schoenfeld residuals: {variable}")
    ax.set_xlabel("Observed event time (row index)")
    ax.set_ylabel("Residual")

plt.tight_layout()
plt.show()


# ## 8. Held-out concordance (C-index)


# Split customers into training and test sets using a fixed seed for reproducibility.
from sklearn.model_selection import train_test_split

train_data, test_data = train_test_split(
    adjusted_data,
    test_size=0.25,
    random_state=42,
    stratify=adjusted_data["event"]
)

# Fit the adjusted Cox model on training data only.
validation_model = CoxPHFitter()
validation_model.fit(train_data, duration_col="tenure", event_col="event")

# Higher Cox partial hazard means higher churn risk; negate it for lifelines' C-index convention.
test_risk = validation_model.predict_partial_hazard(test_data).values.ravel()
held_out_c_index = concordance_index(
    test_data["tenure"],
    -test_risk,
    test_data["event"]
)

# Also report the in-sample concordance for comparison.
in_sample_c_index = validation_model.concordance_index_

print(f"In-sample C-index: {in_sample_c_index:.3f}")
print(f"Held-out C-index:  {held_out_c_index:.3f}")
