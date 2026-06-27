import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="darkgrid")

df = pd.read_csv("IMDB Dataset.csv")

print("First Three Rows")
print(df.head(3))

print("\nLast Three Rows")
print(df.tail(3))

print("\nDataset Information")
print(df.info())

print("\nStatistical Summary")
print(df.describe())

print("\nSummary Including Object Columns")
print(df.describe(include='all'))

print("\nNull Values in Each Column")
print(df.isnull().sum())

if df.isnull().values.any():
    print("\nThe dataset contains missing values.")
else:
    print("\nThe dataset does not contain any missing values.")

plt.figure(figsize=(10, 6))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Missing Values Heatmap")
plt.show()

subset = df.iloc[40:75]
print("\nSubset (Rows 41 to 75)")
print(subset)

highest_vote = df['No_of_Votes'].idxmax()

print("\nMovie with Highest Number of Votes")
print(df.loc[highest_vote])

if df['Runtime'].dtype == object:
    df['Runtime'] = (
        df['Runtime']
        .astype(str)
        .str.replace(" min", "", regex=False)
        .astype(int)
    )

plt.figure(figsize=(8, 5))
sns.boxplot(data=df[['IMDB_Rating', 'Runtime']])
plt.title("Boxplot of IMDB Rating and Runtime")
plt.show()

plt.figure(figsize=(8, 5))
plt.scatter(df['IMDB_Rating'], df['Runtime'])

plt.xlabel("IMDB Rating")
plt.ylabel("Runtime (minutes)")
plt.title("Relationship between IMDB Rating and Runtime")

plt.show()

sns.jointplot(
    x='IMDB_Rating',
    y='Runtime',
    data=df,
    kind='scatter',
    height=6
)

plt.show()

plt.figure(figsize=(12, 5))
sns.countplot(x='IMDB_Rating', data=df)

plt.xticks(rotation=90)
plt.xlabel("IMDB Rating")
plt.ylabel("Number of Movies")
plt.title("Count of Movies by IMDB Rating")

plt.show()