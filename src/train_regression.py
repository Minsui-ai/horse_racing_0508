import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import os
from src.feature_engineering import get_feature_columns

def train_regression(train_df, val_df, features, target='race_time_sec'):
    """LightGBM Regressor 학습"""
    X_train = train_df[features]
    y_train = train_df[target]
    X_val = val_df[features]
    y_val = val_df[target]
    
    # NaN 처리 (LightGBM은 내부적으로 처리하지만, 명시적으로 확인)
    y_train = y_train.fillna(y_train.mean())
    y_val = y_val.fillna(y_val.mean())

    model = lgb.LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        importance_type='gain',
        n_jobs=-1
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric='rmse',
        callbacks=[lgb.early_stopping(stopping_rounds=50)]
    )
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/regression_model.pkl')
    return model

def evaluate_hit_rate(df, pred_col='pred_time'):
    """Top1, Top3 적중률 평가"""
    # 각 경주별로 예측 시간 기준 순위 산정
    df['pred_rank'] = df.groupby(['schdRaceDt', 'schdRaceNo'])[pred_col].rank(method='min')
    
    # 1. Top1 적중률 (예측 1위가 실제 1위인 비율)
    top1_matches = df[(df['pred_rank'] == 1) & (df['rsutRk'] == 1)]
    total_races = df.groupby(['schdRaceDt', 'schdRaceNo']).ngroups
    top1_hit_rate = len(top1_matches) / total_races if total_races > 0 else 0
    
    # 2. Top3 적중률 (예측 Top3 중 실제 Top3인 비율)
    actual_top3 = df[df['rsutRk'] <= 3]
    pred_top3 = df[df['pred_rank'] <= 3]
    
    # 경주별 교집합 크기 평균
    common = pd.merge(actual_top3[['schdRaceDt', 'schdRaceNo', 'pthrHrno']], 
                      pred_top3[['schdRaceDt', 'schdRaceNo', 'pthrHrno']], 
                      on=['schdRaceDt', 'schdRaceNo', 'pthrHrno'])
    
    top3_hit_rate = len(common) / (total_races * 3) if total_races > 0 else 0
    
    return top1_hit_rate, top3_hit_rate

if __name__ == "__main__":
    from src.preprocessing import preprocess_data, split_data
    
    data_path = 'data/race_results_seoul_3years_preprocessed_민수정.csv'
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        df = preprocess_data(df)
        train, val, test = split_data(df)
        
        features = get_feature_columns()
        model = train_regression(train, val, features)
        
        test['pred_time'] = model.predict(test[features])
        rmse = np.sqrt(mean_squared_error(test['race_time_sec'], test['pred_time']))
        mae = mean_absolute_error(test['race_time_sec'], test['pred_time'])
        
        top1, top3 = evaluate_hit_rate(test)
        
        print(f"Regression Results:")
        print(f"RMSE: {rmse:.4f}, MAE: {mae:.4f}")
        print(f"Top1 Hit Rate: {top1:.4f}, Top3 Hit Rate: {top3:.4f}")
