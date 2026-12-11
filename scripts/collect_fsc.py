"""금융위원회 주식시세정보·지수시세정보(data.go.kr)를 내려받아 data/ 에 저장한다.

사용법: DATA_GO_KR_KEY=<인증키> python scripts/collect_fsc.py [시작일 YYYYMMDD] [종료일 YYYYMMDD]
- 주식시세: 코스피 전 종목 일별 시세 → data/stock_daily.parquet
- 지수시세: 코스피·코스닥·업종지수 일별 시세 → data/index_daily.parquet
원자료는 공공누리 4유형(변경금지·재배포 제한)이라 저장소에 올리지 않는다(.gitignore).
"""
import os, sys, json, time, datetime as dt, requests, pandas as pd

KEY = os.environ.get('DATA_GO_KR_KEY')
if not KEY:
    sys.exit('환경변수 DATA_GO_KR_KEY 가 없습니다.')
BASE = 'https://apis.data.go.kr/1160100'
# 2026년 기준 V2 주소(예전 service/ 주소는 NO_OPENAPI_SERVICE_ERROR)
STOCK_PATHS = ['GetStockSecuritiesInfoService_V2/getStockPriceInfo_V2']
INDEX_PATHS = ['GetMarketIndexInfoService_V2/getStockMarketIndex_V2']
WHAT = sys.argv[3] if len(sys.argv) > 3 else 'all'   # all | stock | index
START = sys.argv[1] if len(sys.argv) > 1 else '20251230'
END = sys.argv[2] if len(sys.argv) > 2 else dt.date.today().strftime('%Y%m%d')
OUT = 'data'


def call(path, **params):
    q = {'serviceKey': KEY, 'resultType': 'json', 'numOfRows': 5000, **params}
    for attempt in range(15):
        try:
            r = requests.get(f'{BASE}/{path}', params=q, timeout=60)
            j = r.json()
            body = j['response']['body']
            items = body['items']['item'] if body['items'] else []
            return items, int(body['totalCount'])
        except Exception as e:  # 일시 오류는 재시도
            err = e
            time.sleep(min(30, 3 * (attempt + 1)))
    raise RuntimeError(f'{path} 실패: {err}')  # 키가 찍히지 않도록 URL·파라미터는 출력하지 않음


def pick_path(paths, **params):
    for p in paths:
        try:
            call(p, numOfRows=1, **params); return p
        except Exception as e:
            print('경로 실패', p, str(e)[:200])
    sys.exit('사용 가능한 API 경로가 없습니다. 활용신청 여부를 확인하세요.')


def collect_range(path, extra):
    """기간 전체를 페이지 단위로 받는다."""
    rows, page = [], 1
    cache = f'{OUT}/_pages_{path.split("/")[-1]}_{START}_{END}'   # 중간에 끊겨도 받은 페이지부터 이어받기
    os.makedirs(cache, exist_ok=True)
    while True:
        fp = f'{cache}/{page:04d}.json'
        if os.path.exists(fp):
            items, total = json.load(open(fp))
        else:
            items, total = call(path, beginBasDt=START, endBasDt=END, pageNo=page, **extra)
            json.dump([items, total], open(fp, 'w'), ensure_ascii=False)
        rows += items
        print(path.split('/')[-1], page, len(rows), '/', total)
        if len(rows) >= total or not items:
            return pd.DataFrame(rows)
        page += 1


def main():
    os.makedirs(OUT, exist_ok=True)
    if WHAT in ('all', 'stock'):
        collect_stock()
    if WHAT in ('all', 'index'):
        collect_index()


def collect_stock():
    sp = pick_path(STOCK_PATHS, mrktCls='KOSPI')
    stock = collect_range(sp, {'mrktCls': 'KOSPI'})
    num = ['clpr', 'vs', 'fltRt', 'mkp', 'hipr', 'lopr', 'trqu', 'trPrc', 'lstgStCnt', 'mrktTotAmt']
    stock[num] = stock[num].apply(pd.to_numeric, errors='coerce')
    stock.drop_duplicates(['basDt', 'srtnCd']).to_parquet(f'{OUT}/stock_daily.parquet', index=False)
    print('주식시세', stock.shape)


def collect_index():
    ip = pick_path(INDEX_PATHS, idxNm='코스피')
    idx = collect_range(ip, {})
    idx.drop_duplicates().to_parquet(f'{OUT}/index_daily.parquet', index=False)
    print('지수시세', idx.shape)


if __name__ == '__main__':
    main()
