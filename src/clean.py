import pandas as pd
import re

# Changing basic settings
pd.set_option('display.max_columns', 100)
pd.set_option('display.max_rows', 30000)
pd.set_option('display.width', 0)


# Place for functions

def remove_square_braces(data):

    if data.strip() == '[]':
        data = '"Unlisted"'
    else:
        data = data.replace('[', '')
        data = data.replace(']', '')
        data = data.strip()

    return data

def duration_to_minutes(duration):

    matches = re.findall(r"(\d+)\s*(hr|min|sec)", duration)
    total_seconds = 0
    for value, unit in matches:
        value = int(value)
        if unit == 'hr':
            total_seconds += value * 3600
        elif unit == 'min':
            total_seconds += value * 60
        else:
            total_seconds += value
    return total_seconds / 60

def remove_inverted_commas(s):
    
    res = re.split(',', s)

    temp_list = []

    for i in range(len(res)):
        val = res[i].strip()
        temp_list.append(val.strip('"'))

    return ','.join(temp_list)


# Reading data
df = pd.read_csv('../Datasets/Raw/anime_entries.csv')

# Removing unwanted columns
columns_to_delete = ['id', 'airing_date', 'synonymns', 'english_name', 'japanese_name', 'german_name', 'french_name',
                     'spanish_name', 'background', 'premier_date', 'broadcast_date', 'demographic']

clean_df = df.drop(columns_to_delete, axis='columns')

# Dropping rows where score is NaN
filtered_df = clean_df.dropna(subset='score')

# Dropping rows with unnecessary item types
item_types_dropped = ['Music','CM','PV','Unknown']

filtered_df = filtered_df[~filtered_df["item_type"].isin(item_types_dropped)]

# Sort based on score and ranked columns
filtered_df = filtered_df.sort_values(by=['score', 'popularity'], ascending=[False, True])
filtered_df = filtered_df.reset_index(drop=True)

# Creating new rank based on score and popularity
filtered_df['ranked'] = pd.Series(range(1,len(filtered_df) + 1))

# columns strings to adjust
columns_to_adjust = ['producers','licensors','studios','genres','themes']

# Replacing [] brackets
for col in columns_to_adjust:
    filtered_df[col] = filtered_df[col].apply(remove_square_braces)

# Removing the inverted commas from the columns
for col in columns_to_adjust:
    filtered_df[col] = filtered_df[col].apply(remove_inverted_commas)

# Retrieving time in minutes from duration column
filtered_df['duration'] = filtered_df['duration'].apply(duration_to_minutes)

# Filling average time of item types in duration column where duration is zero.
# This ensures that average times are segregated by type e.g. TV, Movie, etc.
item_type_median = filtered_df.groupby('item_type')['duration'].agg('median')

for row in range(len(filtered_df)):
    if filtered_df.loc[row,'duration'] == 0:
        filtered_df.loc[row, 'duration'] = item_type_median[filtered_df.loc[row,'item_type']]

# Renaming duration column to duration_in_minutes for better understanding
filtered_df.rename(columns={'duration':'duration_in_minutes'},inplace=True)

# Storing clean file in a csv format
filtered_df.to_csv('../Datasets/Clean/anime_entries_clean.csv', index=False)
