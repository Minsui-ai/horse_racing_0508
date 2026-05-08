def get_feature_columns():
    """모델 학습에 사용할 피처 리스트 반환"""
    features = [
        # 최근 성적 / 기세
        'avg_rank_last_3', 'top3_rate_last_5', 'avg_gap_last_3',
        # 인적 요인 / 적성
        'jockey_recent_top3_rate', 'trainer_recent_top3_rate', 'top3_rate_same_dist',
        # 피지컬 / 컨디션
        'horse_weight_diff_calc', 'burden_diff_from_last', 'days_since_last_race', 'fe_horse_race_count',
        'horse_weight', 'horse_age_months', 'pthrRatg', 'pthrBurdWgt', 'pthrGtno',
        # 경주 조건
        'race_dist_m', 'track_moisture_pct',
        # 범주형 (인코딩된 버전)
        'le_pthrGndr', 'le_cndBurdGb', 'le_cndRaceClas', 'le_pthrNtnlty', 'le_pthrEquip', 'le_rsutWetr'
    ]
    return features

def add_synergy_features(df):
    """기수와 조교사 시너지 등 추가 피처 생성 (필요 시)"""
    # 예: 기수와 조교사의 최근 성적 합산
    df['human_synergy'] = df['jockey_recent_top3_rate'] + df['trainer_recent_top3_rate']
    return df
