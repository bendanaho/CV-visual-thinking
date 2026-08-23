# -*- coding: utf-8 -*-
"""全量收官检验：4K 五张表 + 8K 五张表的所有对比，统一给聚类 McNemar p 与题级自助法 95% CI。

口径（对应文稿 §六 说明(4)）：
  独立单位 = 题（200 题，每题 4 个选项轮转，index//4 为题号）
  聚类 McNemar：Durkalski 2003，X = (Σd_i)^2 / Σd_i^2 ~ χ²(1)，d_i 为第 i 题内净胜
  自助法：按题重抽 20000 次的百分位区间
"""
import numpy as np
import pandas as pd
from scipy import stats
import os

E = '/root/autodl-tmp/experiments/'
rng = np.random.default_rng(0)

# 表 -> {格号: 相对路径}；8K 按"裁剪块 3100 为基线"的命名
T = {
 '4K T1  (2240 | 960+1280)':   {1:'ecp_abl/hr4K_q25tok2240', 2:'ecp_fix/hr4K_fixFB',
                                3:'scan_t1/t1_c',            4:'tree_w/W2fixFB'},
 '4K T2  (4780 | 3500+1280)':  {1:'scan_t2/t2_1_single_q25', 2:'scan_t2/t2_2_ecp_q25',
                                3:'scan_t2/t2_3_single_tree',4:'scan_t2/t2_4_ecp_tree'},
 '4K T3  (8280 | 7000+1280)':  {1:'scan_t3/t3_1_single_q25', 2:'scan_t3/t3_2_ecp_q25',
                                3:'scan_t3/t3_3_single_tree',4:'scan_t3/t3_4_ecp_tree'},
 '4K T4  (17664| 16384+1280)': {1:'scan_t4/t4_1_single_q25', 2:'scan_t4/t4_2_ecp_q25',
                                3:'scan_t4/t4_3_single_tree',4:'scan_t4/t4_4_ecp_tree'},
 '4K T1-c(  -   | 960+5120)':  {2:'scan_rest/t1c_2_q25',     4:'scan_rest/t1c_4_tree'},
 '8K T1  (4060 | 960+3100)':   {1:'m2/k8_c1_1_single_q25',   2:'scan_rest/r8k_fix_2_q25',
                                3:'m2/k8_c1_3_single_tree',  4:'scan_rest/r8k_fix_4_tree'},
 '8K T2  (10100| 7000+3100)':  {1:'m2/k8_t2_1_single_q25',   2:'m2/k8_t2_2_ecp_q25',
                                3:'m2/k8_t2_3_single_tree',  4:'m2/k8_t2_4_ecp_tree'},
 '8K T3  (19484| 16384+3100)': {1:'m2/k8_t3_1_single_q25',   2:'m2/k8_t3_2_ecp_q25',
                                3:'m2/k8_t3_3_single_tree',  4:'m2/k8_t3_4_ecp_tree'},
 '8K c1  (2240 | 960+1280)':   {1:'ecp_abl/hr8K_q25tok2240', 2:'ecp_fix/hr8K_fixFB',
                                3:'scan_rest/r8k_3_single_tree',4:'scan_rest/r8k_4_ecp_tree'},
 '8K c2  (  -   | 960+6000)':  {2:'m2/k8_c2_2_ecp_q25',      4:'m2/k8_c2_4_ecp_tree'},
}

CACHE = {}
def g(rel):
    if rel not in CACHE:
        p = E + rel + '_scored.csv'
        if not os.path.exists(p):
            CACHE[rel] = None
        else:
            d = pd.read_csv(p).drop_duplicates('index')
            d['q'] = d['index'] // 4
            CACHE[rel] = d
    return CACHE[rel]

def cmp(ra, rb):
    da, db = g(ra), g(rb)
    if da is None or db is None:
        return None
    ga = da.groupby('q')['hit'].sum(); gb = db.groupby('q')['hit'].sum()
    m = pd.concat([ga.rename('a'), gb.rename('b')], axis=1).dropna()
    dv = (m.b - m.a).to_numpy(float) / 4 * 100
    bs = dv[rng.integers(0, len(dv), size=(20000, len(dv)))].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    mm = da[['index','q','hit']].merge(db[['index','hit']], on='index', suffixes=('_a','_b'))
    d_i = (((mm.hit_a==0)&(mm.hit_b==1)).astype(int)-((mm.hit_a==1)&(mm.hit_b==0)).astype(int)
           ).groupby(mm.q).sum().to_numpy(float)
    den = (d_i**2).sum()
    p = 1 - stats.chi2.cdf(d_i.sum()**2/den, 1) if den > 0 else 1.0
    return dv.mean(), lo, hi, p

def line(name, res):
    if res is None:
        print('  %-26s （数据缺失）' % name); return
    d, lo, hi, p = res
    print('  %-26s %+7.2f  [%+6.2f, %+6.2f]  p=%.3f  %s'
          % (name, d, lo, hi, p, '显著' if lo*hi > 0 else '不可区分'))

print('=' * 78)
print('A. 每张表内部：框架增益、底座增益')
print('=' * 78)
for tab, c in T.items():
    print('\n【%s】' % tab)
    if 1 in c and 2 in c: line('框架增益 ①→② (Qwen2.5)', cmp(c[1], c[2]))
    if 3 in c and 4 in c: line('框架增益 ③→④ (TreeVGR)', cmp(c[3], c[4]))
    if 1 in c and 3 in c: line('底座增益 ①→③ (裸跑)',   cmp(c[1], c[3]))
    if 2 in c and 4 in c: line('底座增益 ②→④ (+ECP)',   cmp(c[2], c[4]))

print()
print('=' * 78)
print('B. 跨档比较：分辨率提高是否带来可测收益')
print('=' * 78)
for tag, keys in [('4K', ['4K T1  (2240 | 960+1280)', '4K T2  (4780 | 3500+1280)',
                          '4K T3  (8280 | 7000+1280)', '4K T4  (17664| 16384+1280)']),
                  ('8K', ['8K T1  (4060 | 960+3100)', '8K T2  (10100| 7000+3100)',
                          '8K T3  (19484| 16384+3100)'])]:
    for cell, nm in [(1,'① 裸跑Q2.5'), (2,'② ECP-Q2.5'), (3,'③ 裸跑Tree'), (4,'④ ECP-Tree')]:
        print('\n[%s %s] 逐档递进' % (tag, nm))
        for i in range(len(keys)-1):
            a, b = T[keys[i]].get(cell), T[keys[i+1]].get(cell)
            if a and b:
                line('%s → %s' % (keys[i][3:6].strip(), keys[i+1][3:6].strip()), cmp(a, b))
        a, b = T[keys[0]].get(cell), T[keys[-1]].get(cell)
        if a and b:
            line('%s → %s (首尾)' % (keys[0][3:6].strip(), keys[-1][3:6].strip()), cmp(a, b))

print()
print('=' * 78)
print('C. 裁剪块预算（全图恒定，只变裁剪块）')
print('=' * 78)
print('\n[4K 全图960] 1280 → 5120（已足→超配）')
line('② Qwen2.5', cmp(T['4K T1  (2240 | 960+1280)'][2], T['4K T1-c(  -   | 960+5120)'][2]))
line('④ TreeVGR', cmp(T['4K T1  (2240 | 960+1280)'][4], T['4K T1-c(  -   | 960+5120)'][4]))
print('\n[8K 全图960] 1280 → 3100（不足→无损）')
line('② Qwen2.5', cmp(T['8K c1  (2240 | 960+1280)'][2], T['8K T1  (4060 | 960+3100)'][2]))
line('④ TreeVGR', cmp(T['8K c1  (2240 | 960+1280)'][4], T['8K T1  (4060 | 960+3100)'][4]))
print('\n[8K 全图960] 3100 → 6000（无损→超配）')
line('② Qwen2.5', cmp(T['8K T1  (4060 | 960+3100)'][2], T['8K c2  (  -   | 960+6000)'][2]))
line('④ TreeVGR', cmp(T['8K T1  (4060 | 960+3100)'][4], T['8K c2  (  -   | 960+6000)'][4]))
print()
print('FINAL_ALL_DONE')
