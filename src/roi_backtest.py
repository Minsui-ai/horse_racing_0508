import pandas as pd
import numpy as np

def run_roi_simulation(df, bet_amount=1000):
    """베팅 전략별 ROI 시뮬레이션"""
    # 날짜와 경주별로 정렬
    df = df.sort_values(['schdRaceDt', 'schdRaceNo'])
    races = df.groupby(['schdRaceDt', 'schdRaceNo'])
    
    results = []
    
    # 누적 수익 추적용
    cum_profit_top1 = [0]
    cum_profit_top3 = [0]
    cum_profit_random = [0]
    
    for (dt, no), race in races:
        # 1. 다크호스 필터링 (배당 10배 이상 등)
        candidates = race[race['is_darkhorse_candidate']].sort_values('darkhorse_score', ascending=False)
        
        # 실제 결과 (1위 확인)
        winner = race[race['rsutRk'] == 1]
        
        # 전략 1: 다크호스 Top 1 단승 베팅
        profit1 = -bet_amount
        if not candidates.empty:
            pick1 = candidates.iloc[0]
            if pick1['rsutRk'] == 1:
                profit1 += bet_amount * pick1['rsutWinPrice']
        else:
            profit1 = 0 # 베팅 안함
        cum_profit_top1.append(cum_profit_top1[-1] + profit1)
        
        # 전략 2: 다크호스 Top 3 분산 베팅 (각 1/3씩)
        profit3 = 0
        if not candidates.empty:
            picks3 = candidates.head(3)
            bet_per_horse = bet_amount / len(picks3)
            for _, p in picks3.iterrows():
                profit3 -= bet_per_horse
                if p['rsutRk'] == 1:
                    profit3 += bet_per_horse * p['rsutWinPrice']
        cum_profit_top3.append(cum_profit_top3[-1] + profit3)
        
        # 전략 3: 무작위 베팅 (베이스라인)
        random_pick = race.sample(n=1).iloc[0]
        profit_rand = -bet_amount + (bet_amount * random_pick['rsutWinPrice'] if random_pick['rsutRk'] == 1 else 0)
        cum_profit_random.append(cum_profit_random[-1] + profit_rand)
        
        results.append({
            'date': dt,
            'race_no': no,
            'profit_top1': profit1,
            'profit_top3': profit3,
            'profit_random': profit_rand
        })
        
    sim_df = pd.DataFrame(results)
    
    # 통계 계산
    def get_stats(profits):
        total_bet = len(sim_df[sim_df != 0]) * bet_amount # 실제로 베팅한 경우만
        total_profit = sum(profits)
        roi = (total_profit / total_bet) * 100 if total_bet > 0 else 0
        hit_count = len([p for p in profits if p > 0])
        hit_rate = (hit_count / len(sim_df)) * 100
        
        # MDD (Maximum Drawdown)
        cum_profits = np.cumsum(profits)
        peak = np.maximum.accumulate(cum_profits)
        drawdown = peak - cum_profits
        mdd = np.max(drawdown) if len(drawdown) > 0 else 0
        
        return hit_rate, roi, mdd

    stats = {
        'Top1 Darkhorse': get_stats(sim_df['profit_top1']),
        'Top3 Darkhorse': get_stats(sim_df['profit_top3']),
        'Random': get_stats(sim_df['profit_random'])
    }
    
    return sim_df, stats, (cum_profit_top1, cum_profit_top3, cum_profit_random)
