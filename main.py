import pandas as pd
import re

# Changing basic settings
pd.set_option('display.max_columns', 100)
pd.set_option('display.max_rows', 30000)
pd.set_option('display.width', 0)


# Place for functions

def remove_square_braces(data, col):

    data[col] = data[col].str.replace('[', '', regex=True)
    data[col] = data[col].str.replace(']', '', regex=True)
    data[col] = data[col].str.strip()

    data.loc[data[col] == '', col] = '"Unlisted"'

def retrieve_time_in_minutes(duration):

    units = re.findall(r"\d+ [a-z]+", duration)

    total_time_in_minutes = 0

    for i in range(len(units)):
        if 'hr' in units[i]:
            hour = int(units[i][:2].strip())
            total_time_in_minutes += hour * 3600
        elif 'min' in units[i]:
            minute = int(units[i][:2].strip())
            total_time_in_minutes += minute * 60
        else:
            second = int(units[i][:2].strip())
            total_time_in_minutes += second

    return total_time_in_minutes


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
filtered_df['ranked'] = filtered_df['ranked']

# Replacing [] brackets
remove_square_braces(filtered_df, 'themes')
remove_square_braces(filtered_df, 'producers')
remove_square_braces(filtered_df, 'studios')
remove_square_braces(filtered_df, 'genres')
remove_square_braces(filtered_df, 'licensors')

# Retrieving time in minutes from duration column
filtered_df['duration'] = filtered_df['duration'].apply(retrieve_time_in_minutes)

# Renaming duration column to duration_in_minutes for better understanding
filtered_df.rename(columns={'duration':'duration_in_minutes'},inplace=True)

# Storing clean file in a csv format
filtered_df.to_csv('Datasets/Clean/anime_entries_clean.csv', index=False)
