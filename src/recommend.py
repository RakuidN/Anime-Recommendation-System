import pandas as pd
import numpy as np
import re

pd.options.display.width = 0
pd.options.display.max_rows = 18000


df = pd.read_csv('../Datasets/Clean/anime_entries_clean.csv')

# Constants
valid_input = False

# Functions

# Take Valid Input from user
while not valid_input:
    user_input = input('Please enter the name of your recently watched anime: ')

    try:
        float(user_input)
    except ValueError:
        if user_input != '':
            valid_input = True
            break

    print('Please enter a valid input')

print(user_input)

# Find all relevant titles based on user input
list_of_matches = []

anime_name = re.compile(f'{user_input.lower()}')

for i in df['title_name']:
    if anime_name.search(i.lower()):
        list_of_matches.append(i)

print(list_of_matches)