import pandas as pd
import re

# Changing basic settings
pd.set_option('display.max_columns', 100)
pd.set_option('display.max_rows', 30000)
pd.set_option('display.width', 0)


# Place for functions

def remove_square_braces(data, col):

    data[col] = data[col].str.replace('[', '', regex=False)
    data[col] = data[col].str.replace(']', '', regex=False)
    data[col] = data[col].str.strip()

    data.loc[data[col] == '', col] = '"Unlisted"'

def retrieve_time_in_minutes(duration):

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
        temp_list.append(val[1: len(val) - 1])

    return ','.join(temp_list)


# Reading data
df = pd.read_csv('Datasets/Raw/anime_entries.csv')

# Removing unwanted columns
columns_to_delete = ['airing_date', 'synonymns', 'english_name', 'japanese_name', 'german_name', 'french_name',
                     'spanish_name', 'background', 'premier_date', 'broadcast_date', 'demographic']

newdf = df.drop(columns_to_delete, axis='columns')

# Dropping duplicate rows
filtered_df = newdf.drop_duplicates()

# Dropping rows where score is NaN
filtered_df = filtered_df.dropna(subset='score')

# Sort based on score and ranked columns
filtered_df = filtered_df.sort_values(by=['score', 'ranked'], ascending=[False, True])
filtered_df = filtered_df.reset_index(drop=True)

# Now forward fill the ranked column
filtered_df['ranked'] = filtered_df['ranked'].ffill()

# Replacing [] brackets
filtered_df['producers'] = filtered_df['producers'].apply(remove_square_braces)
filtered_df['licensors'] = filtered_df['licensors'].apply(remove_square_braces)
filtered_df['studios'] = filtered_df['studios'].apply(remove_square_braces)
filtered_df['genres'] = filtered_df['genres'].apply(remove_square_braces)
filtered_df['themes'] = filtered_df['themes'].apply(remove_square_braces)

# Removing the inverted commas from the columns
filtered_df['producers'] = filtered_df['producers'].apply(remove_inverted_commas)
filtered_df['licensors'] = filtered_df['licensors'].apply(remove_inverted_commas)
filtered_df['studios'] = filtered_df['studios'].apply(remove_inverted_commas)
filtered_df['genres'] = filtered_df['genres'].apply(remove_inverted_commas)
filtered_df['themes'] = filtered_df['themes'].apply(remove_inverted_commas)


# Retrieving time in minutes from duration column
filtered_df['duration'] = filtered_df['duration'].apply(retrieve_time_in_minutes)

# Renaming duration column to duration_in_minutes for better understanding
filtered_df.rename(columns={'duration':'duration_in_minutes'},inplace=True)

# Storing clean file in a csv format
filtered_df.to_csv('Datasets/Clean/anime_entries_clean.csv', index=False)
