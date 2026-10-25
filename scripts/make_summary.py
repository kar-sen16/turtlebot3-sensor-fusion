import json, os, sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
run = sys.argv[1] if len(sys.argv) > 1 else 'run_01'
threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
d = os.path.expanduser(f'~/sensor_data/{run}')
df = pd.read_csv(os.path.join(d, 'sensors.csv'))
meta = json.load(open(os.path.join(d, 'meta.json')))
ZONES = {'left': (14.5, 43.5), 'front': (-14.5, 14.5), 'right': (-43.5, -14.5)}

def zone_min(prefix, key):
    cols = [c for c in df.columns if c.startswith(prefix)]
    ang = np.degrees(meta[key]['angle_min'] + np.arange(len(cols)) * meta[key]['angle_increment'])
    ang = (ang + 180) % 360 - 180
    vals = df[cols].to_numpy(float)
    vals[~np.isfinite(vals)] = np.nan
    return {z: np.nanmin(vals[:, (ang >= lo) & (ang <= hi)], axis=1) for z, (lo, hi) in ZONES.items()}

s = pd.DataFrame({'t': df['t'] - df['t'].iloc[0], 'odom_x': df['odom_x'],
                  'odom_y': df['odom_y'], 'odom_yaw': df['odom_yaw']})
for name, prefix, key in [('lidar', 'lidar_', 'lidar'), ('d435', 'd435_', 'd435_scan'),
                          ('gt_lidar', 'gt_lidar_', 'lidar'), ('gt_d435', 'gt_d435_', 'd435_scan')]:
    if any(c.startswith(prefix) for c in df.columns):
        for z, v in zone_min(prefix, key).items():
            s[f'{name}_{z}'] = v
for c in ['us_left_raw', 'us_left_filt', 'us_right_raw', 'us_right_filt', 'gt_us_left', 'gt_us_right']:
    if c in df.columns:
        s[c] = df[c]

meas = [c for c in s.columns if c.startswith(('lidar_', 'd435_', 'us_'))]
vals = s[meas].to_numpy(float)
vals[~np.isfinite(vals)] = np.nan
s['nearest'] = np.nanmin(vals, axis=1)
s['obstacle'] = (s['nearest'] <= threshold).astype(int)

s = s.round(3)
s.to_csv(os.path.join(d, 'summary.csv'), index=False)
obs = s[s['obstacle'] == 1]
obs.to_csv(os.path.join(d, 'summary_obstacles.csv'), index=False)
print(f'Ground truth in this run: {"YES" if "gt_us_left" in s.columns else "no"}')
print(f'All rows: {len(s)} | obstacle rows (<= {threshold} m): {len(obs)} ({100*len(obs)/max(len(s),1):.0f}%)\n')
print(s.head(5).to_string())
