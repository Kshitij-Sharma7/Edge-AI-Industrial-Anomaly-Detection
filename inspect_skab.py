import pandas as pd
import glob

files = sorted(glob.glob('SKAB/data/valve1/*.csv'))
dfs = [pd.read_csv(f, sep=';', parse_dates=['datetime'], index_col='datetime') 
       for f in files]
all_data = pd.concat(dfs)

sensor_cols = ['Accelerometer1RMS','Accelerometer2RMS','Current',
               'Pressure','Temperature','Thermocouple',
               'Voltage','Volume Flow RateRMS']

print(f"{'Column':<25}  {'Normal mean':>12}  {'Anomaly mean':>13}  {'Separation':>12}")
print("-" * 68)
for col in sensor_cols:
    normal  = all_data[all_data['anomaly']==0.0][col]
    anomaly = all_data[all_data['anomaly']==1.0][col]
    # separation = how many std-devs apart the means are (Cohen's d simplified)
    pooled_std = ((normal.std() + anomaly.std()) / 2) + 1e-9
    separation = abs(normal.mean() - anomaly.mean()) / pooled_std
    print(f"{col:<25}  {normal.mean():>12.4f}  {anomaly.mean():>13.4f}  {separation:>12.3f}")
