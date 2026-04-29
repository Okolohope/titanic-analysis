# ===========================
# STEP 1: LOAD DATA
# ============================

import matplotlib.pyplot as plt
import pandas as pd
# Load Titanic dataset
df = pd.read_csv("train.csv")

# View first 5 rows
print("FIRST 5 ROWS:")
print(df.head())

# Cheak dataset shape(rows, columns)
print("\nDATASET SHAPE:")
print(df.shape)

# View column names
print("\nCOLUMN NAMES:")
print(df.columns)

# Get summary info (data types + missing values overview)
print("\nDATASET INFO:")
print(df.info())

# ========================
# STEP 2: DATA CLEANING
# ========================

# Check missing values in each column
print("MISSING VALUES BEFORE CLEANING:")
print(df.isna().sum())

# -----------------------------------
# Fill missing Age values with median
# -----------------------------------

median_age = df["Age"].median()
print("\nmedian Age used fill missing values", median_age)

df["Age"] = df["Age"].fillna(median_age)

# ----------------------------------
# Fill missing Embarked values with mode(most frequent value)
# ----------------------------------
mode_embarked = df["Embarked"].mode()[0]
print("Most frequent Embarked value used:", mode_embarked)

df["Embarked"] = df["Embarked"].fillna(mode_embarked)

# --------------------------
# Drop Cabin column (too many missing values)

df = df.drop(columns=["Cabin"])

# ----------------------------
# Verify cleaning results
# ----------------------------

print("\nMISSING VALUES AFTER CLEANING: ")
print("\nMISSING VALUES AFTER CLEANING: ")
print(df.isnull().sum())

print("\nCLEANED DATA SAMPLE: ")
print(df.head())

# ============================
# STEP 3: EXPLORATORY DATA ANALYSIS
# ============================

# ----------------------------
# Survival count
# ----------------------------
print("SURVIVAL COUNT: ")
print(df["Survived"].value_counts())

# ---------------------------
# Survival rate by gender
# ---------------------------

print("\nSURVIVAL RATE BY GENDER: ")
print(df.groupby("Sex")["Survived"].mean())

# ---------------------------
# Survival rate by passenger class
# ---------------------------
print("\nSURVIVAL RATE BY CLASS: ")
print(df.groupby("Pclass")["Survived"].mean())

# ===========================
# STEP 4: DATA VISUALIZATION (MATPLOTLIB)
# ===========================

# --- Survival Count ---

counts = df['Survived'].value_counts()
plt.bar(counts.index, counts.values)
plt.title("Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.show()

# --- Survival by Gender ---
gender = df.groupby("Sex")["Survived"].mean()
plt.bar(gender.index, gender.values)
plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.show()

# --- Survival by Class ---
pclass = df.groupby("Pclass")["Survived"].mean()
plt.bar(pclass.index, pclass.values)
plt.title("SUrvival Rate by Class")
plt.xlabel("Class")
plt.ylabel("Survival Rate")
plt.show()

# =========================
# STEP 5: FEATURE ENGINEERING (AGE GROUPS)
# =========================

# Funtion to group ages


def age_group(age):
    if age < 18:
        return "Child"
    elif age < 50:
        return "Adult"
    else:
        return "Senior"

# Applpy function to new column


df["AgeGroup"] = df["Age"].apply(age_group)

print("AGE AND AGE GROUP:")
print(df[["Age", "AgeGroup"]].head())

# ================================
# STEP 5.2 SURVIVAL  BY AGE GROUP
# ================================

age_survival = df.groupby("AgeGroup")["Survived"].mean()

print("SURVIVAL RATE BY AGE GROUP:")
print(age_survival)

# Survival by AgeGroup

plt.bar(age_survival.index, age_survival.values)
plt.title("Survival Rate by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Survival Rate")
plt.show()
