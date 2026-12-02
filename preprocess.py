import re
import numpy as np
import pandas as pd

TARGET = 'selling_price'
RAW_COLUMNS = ['name','year','km_driven','fuel','seller_type','transmission','owner','mileage','engine','max_power','torque','seats']
NUMERIC = ['year','km_driven','mileage','engine','max_power','torque','max_torque_rpm','seats']

def parse_torque(value):
    if pd.isna(value):
        return np.nan, np.nan
    s = str(value).lower().replace(',', '').strip()
    # First explicitly specified Nm value takes precedence over kgm equivalents.
    nm = re.search(r'(\d+(?:\.\d+)?)\s*n\s*m\b', s)
    first = re.search(r'\d+(?:\.\d+)?', s)
    if not first:
        return np.nan, np.nan
    torque = float(nm.group(1) if nm else first.group())
    if not nm and re.search(r'kg\s*[fm]', s):
        torque *= 9.80665
    parts = re.split(r'@|\bat\b|\s/\s*', s, maxsplit=1)
    if len(parts) == 2:
        tail = parts[1]
    else:
        tail = s[first.end():]
        tail = re.sub(r'\([^)]*kg[^)]*\)', '', tail)
    rpm = re.search(r'(\d+(?:\.\d+)?)\s*(?:-|–|—|~|to)\s*(\d+(?:\.\d+)?)', tail)
    if rpm:
        speed = (float(rpm.group(1)) + float(rpm.group(2))) / 2
    else:
        nums = re.findall(r'\d+(?:\.\d+)?', tail)
        speed = float(nums[0]) if nums else np.nan
    return torque, speed

def parse_frame(df):
    out = df.copy()
    for col in ['mileage','engine','max_power']:
        out[col] = pd.to_numeric(out[col].astype('string').str.extract(r'(\d+(?:\.\d+)?)', expand=False), errors='coerce').astype(float)
    torque = pd.DataFrame([parse_torque(v) for v in out['torque']], index=out.index, columns=['torque','max_torque_rpm'])
    out[['torque','max_torque_rpm']] = torque
    for col in ['year','km_driven','seats']:
        out[col] = pd.to_numeric(out[col], errors='coerce')
    return out

def brand_features(raw):
    df = parse_frame(raw)
    df['name'] = df['name'].astype('string').str.strip().str.split().str[0].str.lower().astype(object)
    df['name'] = df['name'].where(df['name'].notna(), np.nan)
    df['seats'] = df['seats'].map(lambda x: str(int(x)) if pd.notna(x) else np.nan)
    return df

def engineered_features(raw):
    df = brand_features(raw)
    age = 2020 - df['year']  # fixed reference year; not wall-clock dependent
    df['age_squared'] = age ** 2
    df['power_per_liter'] = df['max_power'] / (df['engine'].replace(0, np.nan) / 1000)
    df['log_km'] = np.log1p(df['km_driven'].clip(lower=0))
    df['power_squared'] = df['max_power'] ** 2
    df['brand_model'] = raw['name'].astype('string').str.lower().str.strip().str.split().str[:2].str.join(' ').astype(object)
    df['brand_model'] = df['brand_model'].where(df['brand_model'].notna(), np.nan)
    return df.replace([np.inf,-np.inf], np.nan)
