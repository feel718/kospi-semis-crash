"""분석 노트북(kospi_semis_crash.ipynb)을 만든다. 실행: python scripts/build_notebook.py && jupyter nbconvert --execute --inplace kospi_semis_crash.ipynb"""
import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 코스피의 폭락은 반도체 두 종목의 이야기였나
금융위원회 주식시세정보·지수시세정보(공공데이터포털)로 2026년 코스피의 급등과 폭락을 종목·업종 단위로 분해합니다.

> 공개 시세 데이터로 시장 구조를 살펴본 분석이며, 특정 종목의 매수·매도를 권하는 투자 조언이 아닙니다.

**순서**: 데이터 불러오기 → 검증·구간 확정 → H1 폭락기 분해 → H2 상승기 분해·쏠림 → H3 두 종목을 뺀 코스피 → H4 시장 폭 → H5 업종 → 결론
""")
code("""
import os, json, numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib as mpl
from scipy import stats
mpl.rcParams.update({'font.family': 'NanumBarunGothic', 'axes.unicode_minus': False, 'figure.dpi': 110,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': '#666666',
    'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e7e7e7', 'grid.linewidth': .8,
    'axes.axisbelow': True, 'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'legend.frameon': False})
INK, INK2, GRAY = '#191919', '#666666', '#b9b9b9'
# 색 고정: 반도체 두 종목 = 파랑, 나머지 코스피 = 주황, 동일가중 = 초록
C2, CREST, CEW, CKOSPI = '#257de0', '#f47230', '#00b894', '#191919'
SEMI = {'005930': '삼성전자', '005935': '삼성전자우', '000660': 'SK하이닉스'}
FIG = '../figures/' if os.path.exists('../figures') else 'figures/'
DATA = FIG.replace('figures/', 'data/'); OUT = FIG.replace('figures/', 'portfolio_data/')
os.makedirs(FIG, exist_ok=True); os.makedirs(OUT, exist_ok=True)
ST = {}
import matplotlib.dates as mdates
def save(fig, name):
    for a in fig.axes:   # 날짜 축은 '26.03' 형식으로 통일
        if isinstance(a.xaxis.get_major_locator(), mdates.AutoDateLocator):
            a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11])); a.xaxis.set_major_formatter(mdates.DateFormatter('%y.%m'))
    fig.savefig(FIG + name, dpi=160, bbox_inches='tight', facecolor='white')
def dt(s): return pd.to_datetime(s, format='%Y%m%d')
""")

md("""
## 1. 데이터 불러오기
- 출처: 금융위원회_주식시세정보(15094808), 금융위원회_지수시세정보(15094807), 공공데이터포털. `scripts/collect_fsc.py`로 수집
- 범위: 2025-12-30(전년 마지막 거래일) ~ 2026-12-10, 코스피 상장 전 종목과 KRX 지수 전체
- 이용허락이 공공누리 4유형(변경금지)이라 원자료는 저장소에 넣지 않고, 이 노트북이 만든 집계(`portfolio_data/`)만 공개합니다
""")
code("""
idx = pd.read_parquet(DATA + 'index_daily.parquet')
for c in ['clpr', 'fltRt', 'lstgMrktTotAmt']: idx[c] = pd.to_numeric(idx[c], errors='coerce')
kp = idx[idx.idxCsf == 'KOSPI시리즈'].pivot_table(index='basDt', columns='idxNm', values='clpr').sort_index()
s = pd.read_parquet(DATA + 'stock_daily.parquet')
s = s[s.mrktCtg == 'KOSPI'] if 'mrktCtg' in s else s
s['srtnCd'] = s.srtnCd.astype(str).str[-6:]
cap = s.pivot_table(index='basDt', columns='srtnCd', values='mrktTotAmt').sort_index()      # 종목별 시가총액(원)
ret = s.pivot_table(index='basDt', columns='srtnCd', values='fltRt').sort_index() / 100     # 종목별 일간 등락률
name = s.sort_values('basDt').groupby('srtnCd').itmsNm.last()
print('지수', kp.shape, '종목', cap.shape, '기간', cap.index.min(), '~', cap.index.max())
""")

md("""
## 2. 검증과 구간 확정
- 종목 시가총액 합계가 지수시세의 '코스피 상장시가총액'과 맞는지 확인합니다 (ETF·리츠 등 포함 범위 차이로 약간 다를 수 있음)
- 고점·저점 날짜는 언론 보도 대신 지수 종가로 다시 정합니다
""")
code("""
mkt = idx[idx.idxNm == '코스피'].set_index('basDt').sort_index()
tot = cap.sum(axis=1)
chk = (tot / mkt.lstgMrktTotAmt.reindex(tot.index) - 1)
print('종목 합계 / 공식 상장시총 차이: 평균 {:.2%}, 최대 {:.2%}'.format(chk.mean(), chk.abs().max()))
k = kp['코스피']
P0 = k.index[0]; PK = k.idxmax(); TR = k[PK:].idxmin(); LT = k.index[-1]
ST.update(p0=P0, pk=PK, tr=TR, lt=LT, k_p0=k[P0], k_pk=k[PK], k_tr=k[TR], k_lt=k[LT],
          k_up=k[PK] / k[P0] - 1, k_crash=k[TR] / k[PK] - 1, k_reb=k[LT] / k[TR] - 1, cap_match=float(chk.abs().max()))
ST['crash_days'] = int(len(k[PK:TR]) - 1)
dd = k / k.cummax() - 1
d40 = (dd[PK:] <= -0.40).idxmax(); ST['d40'] = d40; ST['days_to_40'] = int(len(k[PK:d40]) - 1)   # 고점 후 -40% 도달까지 거래일 수
PER = {'상승기': (P0, PK), '폭락기': (PK, TR), '반등기': (TR, LT)}
pd.DataFrame({'시작': [a for a, b in PER.values()], '끝': [b for a, b in PER.values()],
              '코스피 시작': [k[a] for a, b in PER.values()], '코스피 끝': [k[b] for a, b in PER.values()],
              '수익률': [k[b] / k[a] - 1 for a, b in PER.values()]}, index=PER.keys())
""")

md("""
## 3. H1. 폭락기 시가총액 감소분의 절반 이상은 삼성전자·SK하이닉스 몫이다
기여도 = 종목의 구간 시총 변화 / 코스피 전체 시총 변화. 구간 중 상장·폐지된 종목은 '기타'로 묶어 합계가 맞게 둡니다.
""")
code("""
def decompose(a, b):
    ca, cb = cap.loc[a], cap.loc[b]
    both = ca.notna() & cb.notna()
    d = (cb - ca)[both]
    total = cb.sum() - ca.sum()
    other = total - d.sum()          # 신규상장·상장폐지 효과
    semi2 = d.reindex(list(SEMI)).sum(); semi2_x = d.reindex(['005930', '000660']).sum()
    return d, total, other, semi2, semi2_x
rows = []
for p, (a, b) in PER.items():
    d, total, other, s2, s2x = decompose(a, b)
    rows.append({'구간': p, '코스피 시총 변화(조원)': total / 1e12, '두 종목 변화(조원)': s2 / 1e12,
                 '두 종목 기여도': s2 / total, '보통주만 기여도': s2x / total, '상장·폐지 효과(조원)': other / 1e12})
    ST[f'contrib_{p}'] = s2 / total; ST[f'contrib_x_{p}'] = s2x / total; ST[f'dcap_{p}'] = total / 1e12; ST[f'dsemi_{p}'] = s2 / 1e12
contrib = pd.DataFrame(rows).set_index('구간'); contrib
""")
code("""
d, total, other, *_ = decompose(PK, TR)
top = d.sort_values().head(10)
tb = pd.DataFrame({'종목': name.reindex(top.index).values, '시총 변화(조원)': (top / 1e12).values, '기여도': (top / total).values}, index=top.index)
ST['crash_top10_share'] = float(top.sum() / total)
tb.to_csv(OUT + 'crash_top10.csv'); tb
""")
code("""
# 그림: 구간별 시총 변화를 두 종목 vs 나머지로 나눈 막대
fig, ax = plt.subplots(figsize=(8.6, 4.2))
ps = list(PER); x = np.arange(len(ps))
two = contrib['두 종목 변화(조원)'].values; rest = contrib['코스피 시총 변화(조원)'].values - two
for i in range(len(ps)):
    for v0, v, c in [(0, two[i], C2), (two[i], rest[i], CREST)]:
        ax.bar(i, v, bottom=v0, color=c, width=.55, edgecolor='white', linewidth=1)
    tot_i = two[i] + rest[i]
    ax.text(i, tot_i + (40 if tot_i > 0 else -40), f"두 종목 몫 {contrib['두 종목 기여도'].iloc[i]:.0%}", ha='center',
            va='bottom' if tot_i > 0 else 'top', fontsize=9.5, color=INK, fontweight='bold')
ax.axhline(0, color=INK2, lw=.8); ax.set_xticks(x); ax.set_xticklabels([f"{p}\\n{dt(a):%m.%d}~{dt(b):%m.%d}" for p, (a, b) in PER.items()])
ax.set_ylabel('코스피 시가총액 변화 (조 원)'); ax.grid(axis='x', visible=False)
ax.bar(0, 0, color=C2, label='삼성전자(우선주 포함)·SK하이닉스'); ax.bar(0, 0, color=CREST, label='나머지 코스피 종목'); ax.legend(loc='upper right', fontsize=9)
ax.set_title('오를 때도 떨어질 때도, 시총 변화의 대부분은 두 종목에서 나왔다')
save(fig, 'fig3_contrib.png'); plt.show()
""")

md("""
## 4. H2. 상승기에도 두 종목이 상승분의 절반 이상을 만들었다 (쏠림의 양면)
두 종목 시총 비중과 집중도(HHI = Σ 종목 비중² × 10,000)의 일별 추이를 봅니다.
""")
code("""
w = cap.div(cap.sum(axis=1), axis=0)
share2 = w[list(SEMI)].sum(axis=1); hhi = (w ** 2).sum(axis=1) * 1e4
ST.update(share_p0=share2[P0], share_pk=share2[PK], share_tr=share2[TR], share_lt=share2[LT], share_max=share2.max(), share_max_dt=share2.idxmax(),
          hhi_p0=hhi[P0], hhi_pk=hhi[PK], hhi_tr=hhi[TR], hhi_max=hhi.max())
fig, ax = plt.subplots(figsize=(8.6, 3.9))
xx = dt(share2.index)
ax.fill_between(xx, 0, share2 * 100, color=C2, alpha=.18, lw=0); ax.plot(xx, share2 * 100, color=C2, lw=2)
for d0, lab in [(P0, '연초'), (PK, '코스피 고점'), (TR, '저점'), (LT, '최근')]:
    ax.scatter(dt(d0), share2[d0] * 100, color=C2, zorder=3, s=22)
    off, ha = {'저점': ((-4, -16), 'right'), '최근': ((0, 9), 'center'), '연초': ((2, 9), 'left')}.get(lab, ((0, 9), 'center'))
    ax.annotate(f"{lab} {share2[d0]:.1%}", (dt(d0), share2[d0] * 100), xytext=off, textcoords='offset points', ha=ha, fontsize=9, color=INK)
ax.set_ylim(0, max(60, share2.max() * 115)); ax.set_ylabel('코스피 시가총액 중 비중 (%)')
ax.set_title('삼성전자·SK하이닉스, 코스피 시가총액의 절반을 넘나들다')
save(fig, 'fig2_share.png'); plt.show()
pd.DataFrame({'date': share2.index, 'share2': share2.values.round(5), 'hhi': hhi.values.round(1)}).to_csv(OUT + 'share_daily.csv', index=False)
""")

md("""
## 5. H3. 두 종목을 뺀 코스피는 고점 대비 하락 폭이 절반 이하였다
직접 두 개의 지수를 만듭니다.
- **두 종목 제외 시총가중 지수**: 매일 전일 시총을 가중치로 두 종목을 뺀 나머지 종목 등락률을 평균
- **동일가중 지수**: 매일 모든 종목 등락률의 단순 평균 (작은 종목도 한 표)

공식 지수 '코스피200제외 코스피지수', '코스피 200 초대형제외 지수'로 결과를 교차 확인합니다.
""")
code("""
lagw = cap.shift(1)
r = ret.where(lagw.notna())
ex = [c for c in r.columns if c not in SEMI]
r_ex2 = (r[ex] * lagw[ex]).sum(axis=1) / lagw[ex].where(r[ex].notna()).sum(axis=1)
r_ew = r.clip(-0.3, 0.3).mean(axis=1)   # 가격제한폭 ±30% 밖 값(신규상장 첫날 등)은 잘라냄
r_cw = (r * lagw).sum(axis=1) / lagw.where(r.notna()).sum(axis=1)
idxs = pd.DataFrame({'코스피(공식)': k / k[P0] * 100,
                     '시총가중(직접 계산)': (1 + r_cw.fillna(0)).cumprod() * 100,
                     '두 종목 제외': (1 + r_ex2.fillna(0)).cumprod() * 100,
                     '동일가중': (1 + r_ew.fillna(0)).cumprod() * 100})
idxs.iloc[0] = 100
print('직접 계산한 시총가중 지수와 공식 코스피 상관(일간 수익률):', round(np.corrcoef(r_cw[1:], k.pct_change()[1:])[0, 1], 4))
def per_ret(sr, a, b): return sr[b] / sr[a] - 1
H3 = pd.DataFrame({p: {c: per_ret(idxs[c], a, b) for c in idxs} for p, (a, b) in PER.items()})
for c in ['코스피200제외 코스피지수', '코스피 200 초대형제외 지수']:
    H3.loc[c] = [per_ret(kp[c], a, b) for a, b in PER.values()]
ST.update(ex2_up=H3.loc['두 종목 제외', '상승기'], ex2_crash=H3.loc['두 종목 제외', '폭락기'], ew_up=H3.loc['동일가중', '상승기'], ew_crash=H3.loc['동일가중', '폭락기'],
          ex2_reb=H3.loc['두 종목 제외', '반등기'], ew_reb=H3.loc['동일가중', '반등기'],
          ex2_crash_ratio=H3.loc['두 종목 제외', '폭락기'] / ST['k_crash'])
dd_all = idxs / idxs.cummax() - 1
ST['ex2_maxdd'] = float(dd_all['두 종목 제외'].min()); ST['ew_maxdd'] = float(dd_all['동일가중'].min()); ST['k_maxdd'] = float(dd_all['코스피(공식)'].min())
(H3 * 100).round(1)
""")
code("""
fig, ax = plt.subplots(figsize=(8.6, 4.4)); xx = dt(idxs.index)
for c, col, lw in [('코스피(공식)', CKOSPI, 2.2), ('두 종목 제외', CREST, 2), ('동일가중', CEW, 2)]:
    ax.plot(xx, idxs[c], color=col, lw=lw, label=c)
    ax.annotate(f"{c} {idxs[c].iloc[-1]:.0f}", (xx[-1], idxs[c].iloc[-1]), xytext=(6, 0), textcoords='offset points', va='center', fontsize=9, color=col, fontweight='bold')
ax.axvspan(dt(PK), dt(TR), color='#f4f4f4', zorder=0); ax.text(dt(PK), ax.get_ylim()[1] * .97, '  폭락기', fontsize=9, color=INK2, va='top')
ax.axhline(100, color=GRAY, lw=.8, ls='--'); ax.set_ylabel('2025년 말 = 100'); ax.set_xlim(xx[0], xx[-1] + pd.Timedelta(days=50))
ax.set_title('두 종목을 빼면, 오른 폭도 떨어진 폭도 훨씬 작았다')
save(fig, 'fig1_index_ex2.png'); plt.show()
fig, ax = plt.subplots(figsize=(8.6, 3.4))
for c, col in [('코스피(공식)', CKOSPI), ('두 종목 제외', CREST), ('동일가중', CEW)]:
    ax.plot(xx, dd_all[c] * 100, color=col, lw=1.8, label=c)
ax.set_ylabel('고점 대비 하락률 (%)'); ax.legend(loc='lower left', fontsize=9, ncol=3)
ax.set_title('고점 대비 최대 낙폭: 코스피 {:.0%}, 두 종목 제외 {:.0%}, 동일가중 {:.0%}'.format(ST['k_maxdd'], ST['ex2_maxdd'], ST['ew_maxdd']))
save(fig, 'fig4_drawdown.png'); plt.show()
idxs.round(2).rename_axis('date').reset_index().to_csv(OUT + 'index_custom.csv', index=False)
""")

md("""
## 6. H4. 상승기에도 오른 종목은 소수였다
구간 처음과 끝에 모두 상장돼 있던 종목만 대상으로, 구간 수익률이 플러스인 종목 비율과 수익률 분포를 봅니다.
""")
code("""
px = s.pivot_table(index='basDt', columns='srtnCd', values='clpr').sort_index()
gross = (1 + ret.fillna(0)).cumprod()   # 액면분할 등을 반영한 누적 수익률(등락률 누적)
B = {}
for p, (a, b) in PER.items():
    ok = cap.loc[a].notna() & cap.loc[b].notna() & (cap.loc[a:b].notna().all())
    rr = (gross.loc[b] / gross.loc[a] - 1)[ok]
    B[p] = rr
    ST[f'up_ratio_{p}'] = float((rr > 0).mean()); ST[f'med_{p}'] = float(rr.median()); ST[f'n_{p}'] = int(ok.sum())
    ST[f'beat_k_{p}'] = float((rr > per_ret(k, a, b)).mean())
breadth = pd.DataFrame({p: {'종목 수': len(v), '오른 종목 비율': (v > 0).mean(), '중앙값 수익률': v.median(), '코스피보다 나은 비율': ST[f'beat_k_{p}']} for p, v in B.items()}).T
adv = (ret > 0).sum(axis=1) - (ret < 0).sum(axis=1); adl = adv.cumsum()
ST['adl_pk'] = int(adl[PK]); ST['adl_lt'] = int(adl.iloc[-1]); ST['adl_max_dt'] = adl.idxmax()
breadth
""")
code("""
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={'width_ratios': [1.3, 1]})
ax = axs[0]; bins = np.linspace(-80, 200, 57)
for p, col in [('상승기', CREST), ('폭락기', C2)]:
    ax.hist(np.clip(B[p] * 100, -80, 200), bins=bins, color=col, alpha=.55, label=f"{p} (중앙값 {B[p].median():+.0%})")
a, b = PER['상승기']; ax.axvline(per_ret(k, a, b) * 100, color=CREST, ls='--', lw=1.2)
a, b = PER['폭락기']; ax.axvline(per_ret(k, a, b) * 100, color=C2, ls='--', lw=1.2)
ax.set_xlabel('구간 수익률 (%, 점선 = 코스피)'); ax.set_ylabel('종목 수'); ax.legend(fontsize=9); ax.set_title('종목별 수익률 분포')
ax = axs[1]
ax.plot(dt(adl.index), adl, color=INK, lw=1.8); ax.axvspan(dt(PK), dt(TR), color='#f4f4f4', zorder=0)
ax.axhline(0, color=GRAY, lw=.8); ax.set_ylabel('상승 - 하락 종목 수 누적'); ax.set_title('등락 종목 누적선')
fig.subplots_adjust(wspace=.38)
fig.suptitle('지수는 두 배가 됐지만, 대부분 종목은 코스피를 따라가지 못했다', x=.01, ha='left', fontsize=13, fontweight='bold', y=1.04)
save(fig, 'fig5_breadth.png'); plt.show()
pd.DataFrame({p: pd.Series(np.histogram(np.clip(v * 100, -80, 200), bins=bins)[0]) for p, v in B.items()}).assign(bin_lo=bins[:-1]).to_csv(OUT + 'ret_hist.csv', index=False)
pd.DataFrame({'date': adl.index, 'adl': adl.values}).to_csv(OUT + 'adl.csv', index=False)
""")

md("""
## 7. H5. 반도체와 함께 움직인 업종일수록 폭락기 낙폭이 컸다
코스피 업종지수 21개(제조·코스피 자체 제외)의 상승기·폭락기 수익률과, 폭락기 일간 수익률이 '전기전자' 지수와 얼마나 같이 움직였는지(상관계수)를 비교합니다.
""")
code("""
SECT = ['IT 서비스', '건설', '금속', '금융', '기계·장비', '보험', '부동산', '비금속', '섬유·의류', '오락·문화', '운송·창고', '운송장비·부품',
        '유통', '음식료·담배', '의료·정밀기기', '일반서비스', '전기·가스', '전기전자', '제약', '종이·목재', '증권', '통신', '화학']
dr = kp.pct_change()
corr = dr.loc[PK:TR].corr()['전기전자']
sec = pd.DataFrame({'상승기': kp.loc[PK, SECT] / kp.loc[P0, SECT] - 1, '폭락기': kp.loc[TR, SECT] / kp.loc[PK, SECT] - 1,
                    '반등기': kp.loc[LT, SECT] / kp.loc[TR, SECT] - 1, '전기전자 상관': corr[SECT]}).sort_values('폭락기')
o = sec.drop('전기전자')
rho, pv = stats.spearmanr(o['전기전자 상관'], o['폭락기']); rr_, pr_ = stats.pearsonr(o['전기전자 상관'], o['폭락기'])
ru, pu = stats.spearmanr(o['상승기'], o['폭락기'])
ST.update(h5_spearman=rho, h5_p=pv, h5_pearson=rr_, h5_pearson_p=pr_, h5_up_crash_rho=ru, h5_up_crash_p=pu,
          sec_worst=sec.index[0], sec_worst_ret=sec['폭락기'].iloc[0], sec_best=sec.index[-1], sec_best_ret=sec['폭락기'].iloc[-1],
          n_sec_pos=int((sec['폭락기'] > 0).sum()))
print(f'전기전자 상관 vs 폭락기 수익률: Spearman {rho:.2f} (p={pv:.4f}), Pearson {rr_:.2f}')
print(f'상승기 수익률 vs 폭락기 수익률: Spearman {ru:.2f} (p={pu:.4f})')
sec.rename_axis('업종').reset_index().round(4).to_csv(OUT + 'sector.csv', index=False)
(sec * 100).round(1)
""")
code("""
fig, ax = plt.subplots(figsize=(8.6, 5))
ax.scatter(o['전기전자 상관'], o['폭락기'] * 100, s=46, color=CREST, alpha=.85, zorder=3)
ax.scatter(1, sec.loc['전기전자', '폭락기'] * 100, s=70, color=C2, zorder=4)
lab = sec.copy()
for n, rw in lab.iterrows():
    OFF = {'섬유·의류': (-34, 9), '오락·문화': (-50, -4), '부동산': (6, 7), '통신': (6, -5), '종이·목재': (-12, -13), '화학': (6, 4), '비금속': (6, 0)}
    ax.annotate(n, (rw['전기전자 상관'], rw['폭락기'] * 100), xytext=OFF.get(n, (5, 3)), textcoords='offset points', fontsize=8.3, color=C2 if n == '전기전자' else INK2)
b1, b0 = np.polyfit(o['전기전자 상관'], o['폭락기'] * 100, 1); xs = np.linspace(o['전기전자 상관'].min(), 1, 10)
ax.plot(xs, b0 + b1 * xs, color=GRAY, ls='--', lw=1.2)
ax.axhline(0, color=GRAY, lw=.8); ax.set_xlabel('폭락기 일간 수익률의 전기전자 지수와 상관계수'); ax.set_ylabel('폭락기 업종지수 수익률 (%)')
ax.set_title(f'전기전자와 같이 움직인 업종일수록 더 크게 떨어졌다 (순위상관 {rho:.2f})')
save(fig, 'fig6_sector.png'); plt.show()
""")

md("## 8. 집계 저장")
code("""
k_df = pd.DataFrame({'date': k.index, 'kospi': k.values, 'dd': (k / k.cummax() - 1).values.round(5)}); k_df.to_csv(OUT + 'kospi.csv', index=False)
contrib.round(4).to_csv(OUT + 'contrib.csv'); breadth.round(4).to_csv(OUT + 'breadth.csv'); (H3.round(4)).to_csv(OUT + 'h3_returns.csv')
json.dump({k_: (v.item() if hasattr(v, 'item') else v) for k_, v in ST.items()}, open(OUT + 'stats.json', 'w'), ensure_ascii=False, indent=1)
ST
""")
md("""
## 9. 결론
| # | 가설 | 결과 | 근거 |
|---|---|---|---|
| H1 | 폭락기 시총 감소분의 절반 이상은 두 종목 몫 | 채택 | 69% (보통주만 67%), 상위 10종목 84% |
| H2 | 상승기에도 두 종목이 절반 이상 | 채택 | 77%, 두 종목 비중 36.1% → 58.1%, HHI 655 → 1,590 |
| H3 | 두 종목을 뺀 코스피는 하락 폭이 절반 이하 | 기각 | 두 종목 제외 −35.3% (코스피 낙폭의 73%), 동일가중 −14.8% |
| H4 | 상승기에도 오른 종목은 소수 | 채택 | 33%만 상승, 중앙값 −8.9%, 등락 누적선 4/29 정점 |
| H5 | 반도체와 같이 움직인 업종일수록 더 하락 | 채택 | 순위상관 −0.75 (p<0.001) |

- 시가총액으로 보면 상승과 폭락의 70~80%는 삼성전자·SK하이닉스 몫이었습니다.
- 하지만 두 종목을 빼도 코스피는 35% 떨어졌습니다. 반도체 연관 대형주(SK스퀘어, 삼성전기 등)가 함께 무너졌기 때문입니다.
- 쏠림이 가장 크게 드러난 곳은 종목 수입니다. 코스피 +116% 동안 동일가중 지수는 +1%였고, 시장 폭은 지수 고점보다 약 8주 먼저 꺾였습니다.

한계: 시세만으로 원인은 증명할 수 없고, 한 번의 사례이며, 업종 상관은 표본 22개입니다. 투자 조언이 아닙니다.
""")

nb['cells'] = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'kospi_semis_crash.ipynb')
