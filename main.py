import pandas as pd

# Changing basic settings
pd.set_option('display.max_columns',100)
pd.set_option('display.max_rows',30000)
pd.set_option('display.width',0)

# Reading data
df = pd.read_csv('Datasets/anime_entries.csv')

# Removing unwanted columns
columns_to_delete = ['japanese_name','german_name','french_name','spanish_name','background','premier_date','broadcast_date']

newdf = df.drop(columns_to_delete,axis='columns')

# Dropping duplicate rows
filtered_df = newdf.drop_duplicates()

# Dropping rows where score is NaN
filtered_df = filtered_df.dropna(subset='score')

# Sort based on score and ranked columns
filtered_df = filtered_df.sort_values(by=['score','ranked'],ascending=[False,True])
filtered_df = filtered_df.reset_index(drop=True)

# Now forward fill the ranked column
filtered_df['ranked'] = filtered_df['ranked'].ffill()
print(filtered_df[['score','ranked']])



