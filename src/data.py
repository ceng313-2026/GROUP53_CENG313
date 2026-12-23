import numpy as np
import pandas as pd
import holidays

def load_data(data_dir):
    #Reads train, test and sample submission files. 
    train = pd.read_csv(data_dir + 'train.csv', parse_dates=['date'])
    test = pd.read_csv(data_dir + 'test.csv', parse_dates=['date'])
    sample_sub = pd.read_csv(data_dir + 'sample_submission.csv')
    return train, test, sample_sub

def add_date_features(df):
    #Extracts features from the date column.

    df = df.copy()
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['dayofweek'] = df['date'].dt.dayofweek
    df['dayofyear'] = df['date'].dt.dayofyear
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    return df

def add_cyclic_features(df):
    #Encodes the month, day of the week, and day of the year cyclically using sin/cos.

    df = df.copy()
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['dow_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
    df['doy_sin'] = np.sin(2 * np.pi * df['dayofyear'] / 365)
    df['doy_cos'] = np.cos(2 * np.pi * df['dayofyear'] / 365)
    return df

COUNTRY_CODES = {
    'Canada': 'CA', 'Finland': 'FI', 'Italy': 'IT',
    'Kenya': 'KE', 'Norway': 'NO', 'Singapore': 'SG',
}

def add_holiday_features(df):
    #Adds official public holidays of each country as binary (0/1) features.
    
    df = df.copy()
    df['is_holiday'] = 0
    years = range(df['date'].dt.year.min(), df['date'].dt.year.max() + 1)
    for country, code in COUNTRY_CODES.items():
        hol = holidays.country_holidays(code, years=years)
        mask = df['country'] == country
        df.loc[mask, 'is_holiday'] = df.loc[mask, 'date'].dt.date.isin(hol.keys()).astype(int)
    return df