import os
import json
import urllib.request
import urllib.parse
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()

CLIENT_ID = os.environ.get("NAVER_CLIENT_ID")
CLIENT_SECRET = os.environ.get("NAVER_CLIENT_SECRET")

# 경로 설정
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CHART_DIR = os.path.join(OUTPUT_DIR, "chart")

for d in [DATA_DIR, OUTPUT_DIR, CHART_DIR]:
    if not os.path.exists(d):
        os.makedirs(d)

# 연령대 코드 매핑
AGE_MAP = {
    "1": "0-12", "2": "13-18", "3": "19-24", "4": "25-29", 
    "5": "30-34", "6": "35-39", "7": "40-44", "8": "45-49", 
    "9": "50-54", "10": "55-59", "11": "60+"
}

def call_naver_api(url, method="GET", body=None):
    if not CLIENT_ID:
        print("Error: NAVER_CLIENT_ID not found.")
        return None
        
    request = urllib.request.Request(url)
    request.add_header("X-Naver-Client-Id", CLIENT_ID)
    request.add_header("X-Naver-Client-Secret", CLIENT_SECRET)
    request.add_header("Content-Type", "application/json")
    
    try:
        if body:
            response = urllib.request.urlopen(request, data=json.dumps(body).encode("utf-8"))
        else:
            response = urllib.request.urlopen(request)
        
        if response.getcode() == 200:
            return json.loads(response.read().decode("utf-8"))
        else:
            print(f"Error Code: {response.getcode()}")
            return None
    except Exception as e:
        print(f"Exception: {e}")
        return None

def fetch_trends_by_age(keywords, start_date, end_date, ages=None):
    """
    네이버 데이터랩 검색어 트렌드 API 호출 (연령대 필터 포함)
    """
    url = "https://openapi.naver.com/v1/datalab/search"
    body = {
        "startDate": start_date,
        "endDate": end_date,
        "timeUnit": "date",
        "keywordGroups": [{"groupName": kw, "keywords": [kw]} for kw in keywords]
    }
    if ages:
        body["ages"] = ages
        
    return call_naver_api(url, method="POST", body=body)

def collect_racing_data():
    keywords = ["경마", "한국마사회", "경마결과", "경마예상", "대상경주"]
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=90)
    start_date = start_dt.strftime("%Y-%m-%d")
    end_date = end_dt.strftime("%Y-%m-%d")
    
    all_age_data = []
    
    # 1. 통합 트렌드 수집 (연령 필터 없음)
    print("Fetching total trends...")
    total_data = fetch_trends_by_age(keywords, start_date, end_date)
    if total_data:
        for res in total_data['results']:
            kw = res['title']
            for entry in res['data']:
                all_age_data.append({
                    "date": entry['period'],
                    "keyword": kw,
                    "ratio": entry['ratio'],
                    "age_group": "Total"
                })
    
    # 2. 연령대별 트렌드 수집 (루프 순회)
    for age_code, age_label in AGE_MAP.items():
        print(f"Fetching trends for age group: {age_label}...")
        age_data = fetch_trends_by_age(keywords, start_date, end_date, ages=[age_code])
        if age_data:
            for res in age_data['results']:
                kw = res['title']
                for entry in res['data']:
                    all_age_data.append({
                        "date": entry['period'],
                        "keyword": kw,
                        "ratio": entry['ratio'],
                        "age_group": age_label
                    })
    
    # 데이터프레임 변환 및 저장
    df = pd.DataFrame(all_age_data)
    if not df.empty:
        csv_path = os.path.join(OUTPUT_DIR, "racing_trends_age.csv")
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"Saved trends to {csv_path}")
    
    # 3. 검색 결과 수집 (블로그, 뉴스 등)
    search_results = []
    domains = {"blog": "blog", "news": "news", "cafe": "cafearticle"}
    
    for kw in keywords:
        for domain_label, domain_api in domains.items():
            print(f"Fetching search results for '{kw}' in {domain_label}...")
            url = f"https://openapi.naver.com/v1/search/{domain_api}.json?query={urllib.parse.quote(kw)}&display=50&sort=sim"
            data = call_naver_api(url)
            if data and 'items' in data:
                for item in data['items']:
                    search_results.append({
                        "keyword": kw,
                        "domain": domain_label,
                        "title": item.get('title', '').replace("<b>", "").replace("</b>", ""),
                        "link": item.get('link', ""),
                        "description": item.get('description', '').replace("<b>", "").replace("</b>", ""),
                        "date": item.get('postdate') or item.get('pubDate') or ""
                    })
                    
    search_df = pd.DataFrame(search_results)
    if not search_df.empty:
        search_csv_path = os.path.join(OUTPUT_DIR, "racing_search_results.csv")
        search_df.to_csv(search_csv_path, index=False, encoding='utf-8-sig')
        print(f"Saved search results to {search_csv_path}")

if __name__ == "__main__":
    collect_racing_data()
