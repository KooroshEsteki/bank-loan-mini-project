import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 
# 1. READ THE DATASET
# 

df = pd.read_excel("Bank_Personal_Loan_Modelling.xlsx", sheet_name="Data")

print("First five rows of the dataset:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns)


# 
# 2. QUICK STATISTICAL MEASURES
# 

print("\nQuick statistics for Age, Income, and CCAvg:")
print(df[["Age", "Income", "CCAvg"]].describe())

print("""
Conclusion:
The average age is around 45 years.
The average income is around 73 thousand dollars.
Most customers have income below about 98 thousand dollars.
The average credit card spending is around 1.9 thousand dollars per month.
""")


# 
# 3. FILTER CUSTOMERS WHO ACCEPTED PERSONAL LOAN
# 

loan_customers = df[df["Personal Loan"] == 1]

print("\nStatistics for customers who accepted the personal loan:")
print(loan_customers[["Age", "Income", "CCAvg"]].describe())

print("""
Conclusion:
Customers who accepted the personal loan have a higher average income
and higher average credit card spending.
This suggests that Income and CCAvg may be important factors for loan acceptance.
""")


# 
# 4. CHECK MISSING VALUES
# 

print("\nMissing values before cleaning:")
print(df.isna().sum())


# 
# 5. DEAL WITH MISSING VALUES
# 

# Fill Family and Mortgage missing values with 0
for col in ["Family", "Mortgage"]:
    df[col] = df[col].fillna(0)

# Fill Age and Income missing values with the mean value
for col in ["Age", "Income"]:
    df[col] = df[col].fillna(df[col].mean())

print("\nMissing values after cleaning:")
print(df.isna().sum())


# 
# 6. CHECK DUPLICATE VALUES
# 

duplicate_count = df.duplicated(subset=["ID"]).sum()
print("\nNumber of duplicate ID values before removing:", duplicate_count)


# 
# 7. REMOVE DUPLICATE VALUES
# 

df = df.drop_duplicates(subset=["ID"])

duplicate_count_after = df.duplicated(subset=["ID"]).sum()
print("Number of duplicate ID values after removing:", duplicate_count_after)


# 
# 8. DROP UNNEEDED ID COLUMN
# 

df = df.drop("ID", axis=1)

print("\nDataset after dropping ID column:")
print(df.head())


# 
# 9. READ ZIP COUNTY DATA
# 

df_county = pd.read_csv("ZIP_County.csv")

print("\nZIP County data:")
print(df_county.head())


# 
# 10. MERGE COUNTY NAME WITH MAIN DATASET
# 

df = pd.merge(df, df_county, how="inner", on="ZIP Code")

print("\nDataset after merging county names:")
print(df.head())

print("\nShape after merging:")
print(df.shape)


# 
# 11. REMOVE NEGATIVE EXPERIENCE VALUES
# 

print("\nShape before removing negative Experience values:", df.shape)

df = df[df["Experience"] > 0]

print("Shape after removing negative Experience values:", df.shape)


# 
# 12. EDA ON NUMERICAL COLUMNS
# 

numerical_columns = ["Age", "Income", "Experience", "CCAvg"]

# Histograms
for col in numerical_columns:
    plt.figure(figsize=(6, 5))
    plt.hist(df[col], bins=30, edgecolor="black")
    plt.title(f"{col} Histogram")
    plt.xlabel(col)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{col}_histogram.png", dpi=300)
    plt.show()

# Box plots
for col in numerical_columns:
    plt.figure(figsize=(6, 5))
    sns.boxplot(x=df[col])
    plt.title(f"{col} Box Plot")
    plt.xlabel(col)
    plt.tight_layout()
    plt.savefig(f"{col}_boxplot.png", dpi=300)
    plt.show()

# Violin plots
for col in numerical_columns:
    plt.figure(figsize=(6, 5))
    sns.violinplot(x=df[col])
    plt.title(f"{col} Violin Plot")
    plt.xlabel(col)
    plt.ylabel("Distribution")
    plt.tight_layout()
    plt.savefig(f"{col}_violinplot.png", dpi=300)
    plt.show()

print("""
Violin Plot Explanation:
A violin plot shows the distribution of a numerical variable.
It combines a box plot and a density plot.
The wider parts show where more data points are concentrated.

Outlier Comment:
Some financial features such as Income and CCAvg may have outliers.
These outliers may represent high-income or high-spending customers.
""")


# 
# 13. EDA ON CATEGORICAL COLUMN: EDUCATION
# 

plt.figure(figsize=(6, 5))
sns.countplot(x="Education", data=df)
plt.title("Education Counts")
plt.xlabel("Education")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("education_counts.png", dpi=300)
plt.show()


# 
# 14. EDUCATION COUNT FOR LOAN CUSTOMERS
# 

plt.figure(figsize=(6, 5))
sns.countplot(x="Education", data=df[df["Personal Loan"] == 1])
plt.title("Education Counts for Customers Who Accepted Personal Loan")
plt.xlabel("Education")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("education_counts_loan_customers.png", dpi=300)
plt.show()

print("""
Education Comment:
The education distribution among customers who accepted the personal loan
helps the bank understand which education groups are more likely to respond
to a loan campaign.
""")


# 
# 15. CROSSTAB BETWEEN EDUCATION AND PERSONAL LOAN
# 

education_loan_table = pd.crosstab(df["Education"], df["Personal Loan"])

print("\nCrosstab between Education and Personal Loan:")
print(education_loan_table)

education_loan_table.plot(kind="bar", figsize=(7, 5))
plt.xlabel("Education")
plt.ylabel("Number of Occurrences")
plt.title("Relationship Between Education and Personal Loan")
plt.legend(["No Loan", "Loan"])
plt.tight_layout()
plt.savefig("education_personal_loan_crosstab.png", dpi=300)
plt.show()


# 
# 16. CORRELATION HEATMAP
# 

df_encoded = df.copy()

# Convert categorical columns to numerical codes for correlation
df_encoded["Education"] = df_encoded["Education"].astype("category").cat.codes
df_encoded["County Name"] = df_encoded["County Name"].astype("category").cat.codes

plt.figure(figsize=(12, 10))
sns.heatmap(df_encoded.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Between Features")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=300)
plt.show()

print("""
Correlation Comment:
The correlation matrix shows relationships between numerical features.
Age and Experience have a very strong positive relationship.
Income and CCAvg also appear related to Personal Loan acceptance.
""")


# 
# 17. PAIRPLOT FOR NUMERICAL COLUMNS
# 

sns.pairplot(df[["Age", "Income", "Experience", "CCAvg"]])
plt.savefig("numerical_pairplot.png", dpi=300)
plt.show()

print("""
Pairplot Comment:
The diagonal plots are histograms.
The other plots are scatter plots showing relationships between variables.
There is a strong direct relationship between Age and Experience.
""")


# 
# 18. PREPARE FINAL REFINED DATASET
# 

data_refined = df.copy()

# One-hot encode categorical columns
data_refined = pd.get_dummies(
    data_refined,
    columns=["Education", "County Name"],
    drop_first=False
)

print("\nFinal refined dataset:")
print(data_refined.head())

print("\nFinal refined dataset shape:")
print(data_refined.shape)


# 
# 19. SAVE FINAL CLEANED DATASET
# 

data_refined.to_csv("data_refined.csv", index=False)

print("\ndata_refined.csv has been saved successfully.")


# 
# 20. FINAL CONCLUSION
# 

print("""
Final Conclusion:
This analysis shows that customers who accepted personal loans tend to have
higher income and higher credit card spending.

Education also appears useful for understanding personal loan acceptance.
The correlation and pairplot analysis show a strong relationship between
Age and Experience.

The cleaned and prepared dataset has been saved as data_refined.csv
and can be used for future analysis or machine learning.
""")
