import pandas as pd
import os 


list_name_file = []
list_old = []

dir = 'df/UTKFace/'

for filename in os.listdir(dir):
    file_dir = os.path.join(dir, filename)
    list_name_file.append(file_dir)
    clear_df = file_dir[11:].split('_')[0]
    list_old.append(clear_df)

data = pd.DataFrame({
    'path':list_name_file,
    'years':list_old
})

print(data.head())
data.to_csv('df/df_people.csv')