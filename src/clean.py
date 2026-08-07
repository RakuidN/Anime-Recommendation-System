import pandas as pd
import numpy as np
import re

# Changing basic settings
pd.set_option('display.max_columns', 100)
pd.set_option('display.max_rows', 30000)
pd.set_option('display.width', 0)

# Constants
UNKNOWN = 'Unknown'
DURATION_PATTERN = re.compile(r"(\d+)\s*(hr|min|sec)")
ITEM_TYPES_DROPPED  = ['Music','CM','PV','Unknown']
COLUMNS_TO_ADJUST   = ['producers','licensors','studios','genres','themes']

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

    matches = DURATION_PATTERN.findall(duration)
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

def strip_list_quotes(s):
    
    res = str.split(s,',')

    temp_list = []

    for i in range(len(res)):
        val = res[i].strip()
        temp_list.append(val.strip('"'))

    return ','.join(temp_list)

def string_to_integer(s):
    return int(s)


# Reading data
df = pd.read_csv('../Datasets/Raw/anime_entries.csv')

# Removing unwanted columns
columns_to_delete = ['id', 'airing_date', 'synonymns', 'english_name', 'japanese_name', 'german_name', 'french_name',
                     'spanish_name', 'background', 'premier_date', 'broadcast_date', 'demographic']

clean_df = df.drop(columns_to_delete, axis='columns')

# Dropping rows where score is NaN
filtered_df = clean_df.dropna(subset='score').copy()

# Dropping rows with unnecessary item types
filtered_df = filtered_df[~filtered_df["item_type"].isin(ITEM_TYPES_DROPPED)].copy()

# Sort based on score and ranked columns
filtered_df = filtered_df.sort_values(by=['score', 'popularity'], ascending=[False, True])
filtered_df = filtered_df.reset_index(drop=True)

# Creating new rank based on score and popularity
filtered_df['ranked'] = range(1,len(filtered_df) + 1) # Pandas creates series automatically

# Replacing [] brackets
for col in COLUMNS_TO_ADJUST  :
    filtered_df[col] = filtered_df[col].apply(remove_square_braces)

# Removing the inverted commas from the columns
for col in COLUMNS_TO_ADJUST  :
    filtered_df[col] = filtered_df[col].apply(strip_list_quotes)

# Removing 'Unknown' values from the episodes column
# Set all Unknowns in episodes column to NaN
filtered_df.loc[filtered_df['episodes'] == UNKNOWN, 'episodes'] = np.NaN

# For all Non-NaN cells - Convert them to integer
mask = ~(filtered_df['episodes'].isna())

filtered_df.loc[mask,'episodes'] = (filtered_df.loc[mask,'episodes'].map(string_to_integer))

# Create a dictionary using group by which contains median episode numbers for each item type
item_type_episodes_median = filtered_df.groupby('item_type')['episodes'].median()

# Assign the median values to the NaN based on their respective item types
filtered_df.loc[~mask,'episodes'] = (filtered_df.loc[~mask,'item_type'].map(item_type_episodes_median))

# Retrieving time in minutes from duration column
filtered_df['duration'] = filtered_df['duration'].apply(duration_to_minutes)

# Filling average time of item types in duration column where duration is zero.
# This ensures that average times are segregated by type e.g. TV, Movie, etc.
item_type_episode_duration_median = filtered_df.groupby('item_type')['duration'].agg('median')

mask = filtered_df["duration"] == 0

filtered_df.loc[mask, "duration"] = (
    filtered_df.loc[mask, "item_type"].map(item_type_episode_duration_median)
)

# Renaming duration column to duration_in_minutes for better understanding
filtered_df.rename(columns={'duration':'duration_in_minutes'},inplace=True)

# Storing clean file in a csv format
filtered_df.to_csv('../Datasets/Clean/anime_entries_clean.csv', index=False)
