import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def clean_scientific_notation(val):
    try:
        return float(val)
    except:
        return np.nan

def preprocess(file_name):
    df = pd.read_csv(file_name)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%y-%m-%d %H:%M:%S:%f', errors='coerce')
    df.set_index('Timestamp', inplace=True)

    numeric_feature = ['Acc X', 'Acc Y', 'Acc Z', 'Acc Linear X', 'Acc Linear Y', 'Acc Linear Z',
                       'Gyro X', 'Gyro Y', 'Gyro Z', 'Proximity', 'Step', 'Light']
    categorical_feature = ['Screen', 'Sleep']

    numeric_df = df[numeric_feature].copy().apply(lambda col: col.map(clean_scientific_notation))
    categorical_df = df[categorical_feature].copy()

    numeric_df = numeric_df.resample('50ms').mean().resample('1s').mean()
    ## 일단 최빈값으로 Sleep 라벨 설정하면 전처리가 오래걸려서 일단 최댓값으로 해놓음
    ## 아래 한 줄이 최댓값 코드 / 그 아래 주석처리된 두 줄이 최빈값으로 계산하는 코드 (둘 다 써야함!!)
    categorical_df = categorical_df.resample('50ms').max().resample('1s').max()
    # categorical_df = categorical_df.resample('50ms').apply(lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan)
    # categorical_df = categorical_df.resample('1s').apply(lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan)

    numeric_df.interpolate(method='linear', inplace=True)
    categorical_df.ffill(inplace=True)

    z_scaler = StandardScaler()
    z_scaler.fit(numeric_df)
    z_scaled_data = pd.DataFrame(z_scaler.transform(numeric_df), columns=numeric_feature, index=numeric_df.index)

    z_scaled_data['Screen'] = categorical_df['Screen'].values

    return z_scaled_data, categorical_df['Sleep']
