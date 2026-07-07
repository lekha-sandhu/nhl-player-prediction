import pandas as pd

old_file = "data/raw/moneypuck_skater_seasons.csv"
new_file = "data/raw/skaters2025.csv"

output = "data/raw/moneypuck_all_seasons.csv"

old = pd.read_csv(old_file)
new = pd.read_csv(new_file)

print("Old shape:", old.shape)
print("New shape:", new.shape)

combined = pd.concat(
    [old, new],
    ignore_index=True
)

combined = combined.drop_duplicates()

combined.to_csv(output, index=False)

print("Combined shape:", combined.shape)
print("Seasons:", sorted(combined["season"].unique()))
