import pandas as pd
import numpy as np
import re
from datetime import datetime
import os
from sklearn.preprocessing import LabelEncoder
import joblib

def time_to_seconds(time_str):
    """01:17.3 형태의 시간을 초 단위로 변환"""
    try:
        if pd.isna(time_str) or time_str == '-':
            return np.nan
        parts = time_str.split(':')
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        return float(time_str)
    except:
        return np.nan

def extract_weight_info(weight_str):
    """449(+7) 형태에서 체중과 증감 추출"""
    try:
        if pd.isna(weight_str) or weight_str == '-':
            return np.nan, np.nan
        match = re.match(r'(\d+)\(([-+]?\d+)\)', str(weight_str))
        if match:
            return float(match.group(1)), float(match.group(2))
        return float(weight_str), 0.0
    except:
        return np.nan, np.nan

def extract_moisture(track_str):
    """양호 (6%) 형태에서 함수율 추출"""
    try:
        if pd.isna(track_str):
            return np.nan
        match = re.search(r'(\d+)%', str(track_str))
        if match:
            return int(match.group(1))
        return np.nan
    except:
        return np.nan

def preprocess_data(df):
    """전체 데이터 전처리 파이프라인"""
    # 1. 초 단위 기록 변환
    df['race_time_sec'] = df['rsutRaceRcd'].apply(time_to_seconds)
    
    # 2. 체중 및 증감 분리
    weight_info = df['pthrWeg'].apply(extract_weight_info)
    df['horse_weight'] = weight_info.apply(lambda x: x[0])
    df['horse_weight_diff_raw'] = weight_info.apply(lambda x: x[1])
    
    # horse_weight_diff_calc가 비어있을 경우 백업으로 사용
    if 'horse_weight_diff_calc' not in df.columns or df['horse_weight_diff_calc'].isna().all():
        df['horse_weight_diff_calc'] = df['horse_weight_diff_raw']
    else:
        df['horse_weight_diff_calc'] = df['horse_weight_diff_calc'].fillna(df['horse_weight_diff_raw'])

    # 3. 함수율 추출
    df['track_moisture_pct'] = df['rsutTrckStus'].apply(extract_moisture)
    
    # 4. 거리 정수화
    df['race_dist_m'] = df['cndRaceDs'].str.replace('M', '').astype(int)
    
    # 5. 마령(개월수) 생성
    df['schdRaceDt'] = pd.to_datetime(df['schdRaceDt'])
    df['pthrBthd'] = pd.to_datetime(df['pthrBthd'])
    df['horse_age_months'] = ((df['schdRaceDt'] - df['pthrBthd']).dt.days / 30.44).fillna(0).astype(int)
    
    # 6. 범주형 변수 처리
    cat_cols = ['pthrGndr', 'cndBurdGb', 'cndRaceClas', 'pthrNtnlty', 'pthrEquip', 'rsutWetr']
    for col in cat_cols:
        df[col] = df[col].fillna('UNK')
        le = LabelEncoder()
        df[f'le_{col}'] = le.fit_transform(df[col].astype(str))
        # LabelEncoder 저장 (나중을 위해)
        os.makedirs('models', exist_ok=True)
        joblib.dump(le, f'models/le_{col}.pkl')
        
    # 7. 결측치 보정 (수치형: 중앙값, 범주형: UNK)
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    
    return df

def split_data(df):
    """시계열 기반 데이터 분할 (80/10/10)"""
    df = df.sort_values('schdRaceDt', ascending=False).reset_index(drop=True)
    
    n_total = len(df)
    n_test = int(n_total * 0.1)
    n_val = int(n_total * 0.1)
    n_train = n_total - n_test - n_val
    
    test_df = df.iloc[:n_test].copy()
    other_df = df.iloc[n_test:].copy()
    
    # Train/Val은 나머지에서 랜덤 split (시드 고정)
    val_df = other_df.sample(n=n_val, random_state=42)
    train_df = other_df.drop(val_df.index)
    
    print(f"Data Split Summary:")
    print(f"- Train: {len(train_df)} ({train_df['schdRaceDt'].min().date()} ~ {train_df['schdRaceDt'].max().date()})")
    print(f"- Val: {len(val_df)} ({val_df['schdRaceDt'].min().date()} ~ {val_df['schdRaceDt'].max().date()})")
    print(f"- Test: {len(test_df)} ({test_df['schdRaceDt'].min().date()} ~ {test_df['schdRaceDt'].max().date()})")
    
    return train_df, val_df, test_df

if __name__ == "__main__":
    # 테스트 실행
    data_path = 'data/race_results_seoul_3years_preprocessed_민수정.csv'
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        df = preprocess_data(df)
        train, val, test = split_data(df)
        print("Preprocessing and Splitting Done.")
    else:
        print(f"File not found: {data_path}")
