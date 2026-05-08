import pandas as pd
import numpy as np

def calculate_darkhorse_score(df):
    """다크호스 점수 및 가설별 적합도 계산"""
    # 1. 시장 함의 확률 (단승 배당 기준 역수)
    # 0으로 나누기 방지
    df['rsutWinPrice'] = df['rsutWinPrice'].replace(0, 100)
    df['p_market'] = 1 / df['rsutWinPrice']
    
    # 2. 저평가 지수 (Edge)
    df['edge'] = df['p_top3'] - df['p_market']
    
    # 3. Condition Fit (가설별 적합도)
    def get_condition_fit(row):
        score = 0
        # 주로 적합도: 함수율 6~15% 구간
        if 6 <= row['track_moisture_pct'] <= 15:
            score += 0.2
        
        # 인적 시너지: 기수/조교사 모두 상위 20% (임계값은 데이터 기반으로 설정 가능하지만 여기서는 고정)
        # 상위 20%를 0.3 이상의 입상률로 가정
        if row['jockey_recent_top3_rate'] >= 0.3 and row['trainer_recent_top3_rate'] >= 0.3:
            score += 0.3
            
        # 거리 적합도: 해당 거리 입상률 상위 30% (0.4 이상 가정)
        if row['top3_rate_same_dist'] >= 0.4:
            score += 0.2
            
        # 게이트 유리함
        if 1 <= row['pthrGtno'] <= 3:
            score += 0.15
        elif 4 <= row['pthrGtno'] <= 6:
            score += 0.1
            
        # 경험 숙련도: 통산 출전 횟수 상위 30% (20회 이상 가정)
        if row['fe_horse_race_count'] >= 20:
            score += 0.15
            
        return score

    df['condition_fit'] = df.apply(get_condition_fit, axis=1)
    
    # 4. 최종 다크호스 점수
    df['darkhorse_score'] = (0.5 * df['p_top3'] + 
                             0.3 * df['edge'] + 
                             0.2 * df['condition_fit'])
    
    # 5. 다크호스 필터링 및 경고
    df['is_darkhorse_candidate'] = (df['rsutWinPrice'] >= 10) & (df['horse_weight_diff_calc'].abs() <= 7)
    
    def get_warning(row):
        if row['days_since_last_race'] < 7:
            return "조기 출전 주의"
        elif row['days_since_last_race'] > 90:
            return "오랜 휴식 주의"
        return "정상"

    df['condition_warning'] = df.apply(get_warning, axis=1)
    
    return df
