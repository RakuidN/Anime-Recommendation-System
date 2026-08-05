import pandas as pd
import numpy as np

pd.options.display.width = 0
pd.options.display.max_rows = 18000


df = pd.read_csv('../Datasets/Clean/anime_entries_clean.csv')

print(df.info())


# item_type_episode_median = df.groupby('item_type')['episodes'].median()
# print(item_type_episode_median)