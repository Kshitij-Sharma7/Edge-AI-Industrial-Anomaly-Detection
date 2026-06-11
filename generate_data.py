import pandas as pd
import glob
import numpy as np

files = sorted(glob.glob('SKAB/data/valve1/*.csv'))
print(f"Found {len(files)} files")

dfs = [pd.read_csv(f, sep=';', parse_dates=['datetime'], index_col='datetime')
       for f in files]
all_data = pd.concat(dfs)

SENSOR_COL = 'Volume Flow RateRMS'

print(f"Using column : {SENSOR_COL}")
print(f"Total rows   : {len(all_data)}")
print(f"Normal rows  : {(all_data['anomaly']==0).sum()}")
print(f"Anomaly rows : {(all_data['anomaly']==1).sum()}")

normal_data = all_data[all_data['anomaly'] == 0.0]

# 80% of NORMAL data only → train (autoencoder must never see anomalies)
split    = int(len(normal_data) * 0.8)
train_df = pd.DataFrame({'value': normal_data[SENSOR_COL].values[:split]})

# Full dataset (normal + anomaly) → test, with labels
test_df  = pd.DataFrame({
    'value': all_data[SENSOR_COL].values,
    'label': all_data['anomaly'].values.astype(int)
})

train_df.to_csv('train.csv', index=False)
test_df.to_csv('test.csv',   index=False)

print(f"\nTrain rows   : {len(train_df)}  (normal only)")
print(f"Test rows    : {len(test_df)}")
print(f"Anomaly rate : {test_df['label'].mean()*100:.1f}%")
