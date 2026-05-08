import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss, recall_score
import joblib
import os
from src.feature_engineering import get_feature_columns

def train_classification(train_df, val_df, features, target='is_top3'):
    """LightGBM Classifier 학습"""
    X_train = train_df[features]
    y_train = train_df[target]
    X_val = val_df[features]
    y_val = val_df[target]
    
    # NaN 처리 (타겟은 필수)
    y_train = y_train.fillna(0)
    y_val = y_val.fillna(0)

    model = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        importance_type='gain',
        n_jobs=-1,
        scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1]) # 클래스 불균형 고려
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric='auc',
        callbacks=[lgb.early_stopping(stopping_rounds=50)]
    )
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/classification_model.pkl')
    return model

if __name__ == "__main__":
    from src.preprocessing import preprocess_data, split_data
    
    data_path = 'data/race_results_seoul_3years_preprocessed_민수정.csv'
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        df = preprocess_data(df)
        train, val, test = split_data(df)
        
        features = get_feature_columns()
        model = train_classification(train, val, features)
        
        test['p_top3'] = model.predict_proba(test[features])[:, 1]
        auc = roc_auc_score(test['is_top3'], test['p_top3'])
        loss = log_loss(test['is_top3'], test['p_top3'])
        
        pred_label = (test['p_top3'] > 0.5).astype(int)
        recall = recall_score(test['is_top3'], pred_label)
        
        print(f"Classification Results:")
        print(f"AUC: {auc:.4f}, LogLoss: {loss:.4f}, Recall: {recall:.4f}")
