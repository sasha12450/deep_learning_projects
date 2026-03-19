from sklearn.cluster import DBSCAN
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from itertools import cycle

df = pd.read_csv('checkins.csv')
df = df[:500]
model = DBSCAN(eps=0.9)
model.fit(df[['latitude', 'longitude']])

labels = model.labels_

labels_unique = np.unique(labels)
n_clusters_ = len(labels_unique)

plt.figure(figsize=(16,8))
colors = cycle('bgrcmykbgrcmykbgrcmykbgrcmyk')
for k, col in zip(range(n_clusters_), colors):
    my_members = labels == k
    plt.plot(df.iloc[my_members,0],df.iloc[my_members,1],col + '.' )

plt.show()