"""Offline paired analysis of the original, frozen and intervened test scores."""
from pathlib import Path
import csv,json,statistics as st,math,html
import argparse
here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--records", type=Path, default=here,
                    help="Directory with the four GraphHead JSON records")
p = parser.parse_args().records
names=['GoogleLocal','ML-20M','YouTube','Flickr']
labels='候选累计入度 候选累计出度 近7天入度 近90天入度 距最近入边天数 距最近活动天数 距首次活动天数 近90天入度占比 源节点总度数 源节点交互间隔 曾正向交互 曾反向交互 距最近反向交互天数 路径匹配次数 匹配权重之和 最大匹配权重 正向两跳匹配 反向两跳匹配'.split()
def read(f):
    return json.loads(f.read_text(encoding='utf8'))
def write(name,rows):
    with (p/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def pm(v):
    return f'{st.mean(v):.6f} ± {st.stdev(v):.6f}'
def diff(x,y):
    return [a-b for a,b in zip(x,y)]
def table(cols,rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [cols,['---']*len(cols),*rows])
raw=[]
effects=[]
summary=[]
delta={}
for n in names:
    g=read(p/(n+'.json'))
    assert g['dataset']==n and len(g['mrr'])==19
    a,b=[],[]
    pure=g['mrr'][0]
    for s in range(3):
        old=read(here.parent/'course_full'/'measurements'/f'{n}-seed{s}.json')
        assert (g['n'],g['sha256'],g['weights'][s])==(old['count'],old['query_fingerprint'],old['weights']['32'])
        a.append(old['results']['Baseline']['test_mrr'])
        b.append(old['results']['A']['test_mrr'])
        raw.append(dict(dataset=n,seed=s,N=g['n'],CRAFT=a[s],GraphHead=pure[s],sum_alpha1=b[s],
                        extraction_s=g['extract_s'],head_rank_s=g['score_s'][s]))
    summary.append([n,pm(a),pm(pure),pm(b),f'{st.mean(diff(pure,a)):+.6f}',f'{st.mean(diff(b,a)):+.6f}'])
    delta[n]=[]
    for i,key in enumerate(g['features']):
        v=g['mrr'][i+1]
        z=diff(pure,v)
        changed=g['changed'][i]
        if not changed:
            assert max(map(abs,z))<1e-12
            z=[0.]*3
        delta[n].append(st.mean(z))
        effects.append(dict(dataset=n,id=i+1,feature=key,label=labels[i],method='zero' if i in (8,9) else 'permute',
            changed_queries=changed,changed_fraction=changed/g['n'],mrr0=v[0],mrr1=v[1],mrr2=v[2],
            delta0=z[0],delta1=z[1],delta2=z[2],delta_mean=st.mean(z),delta_sd=st.stdev(z),positive_seeds=sum(x>0 for x in z)))
write('scores.csv',raw)
write('effects.csv',effects)
macro=[[st.mean(r[k] for r in raw if r['seed']==s) for s in range(3)] for k in ('CRAFT','GraphHead','sum_alpha1')]
a,h,b=macro
summary.append(['四集等权',*map(pm,macro),f'{st.mean(diff(h,a)):+.6f}',f'{st.mean(diff(b,a)):+.6f}'])
cols=['数据集','CRAFT','仅 GraphHead','直接相加','单用相对 CRAFT','相加相对 CRAFT']
rows=[[str(i+1),label+(' *' if i in (8,9) else ''),g['features'][i],*[f'{delta[n][i]:+.6f}' if effects[j*18+i]['changed_queries'] else '—' for j,n in enumerate(names)]] for i,label in enumerate(labels)]
headers=['维度','含义','代码字段',*names]
text=['# GraphHead 单独打分与 18 维特征分析','## 完整测试集 MRR',table(cols,summary),
'每个种子复用 exp01 的 32 负例权重。输入 18 维历史特征，经过 48 和 24 个神经元的两个 ReLU 隐藏层、一个线性输出层，直接按原始分排名。纯 GraphHead 全程不调用 CRAFT。直接相加使用 α = 1，关闭混合采样和时间衰减。对照取自 course_full，逐种子核对权重哈希及完整测试查询和候选指纹。每条查询使用 1 正 100 个官方负例，历史严格早于查询时刻。表中为种子 0、1、2 的均值和样本标准差。',
'## 如何读特征表',
'数值为原始 MRR 减干预后的 MRR。正值越大，模型越依赖该维的正确取值。负值表示干预后得分上升。横线表示输入没有改变。显示值保留六位小数，接近零的结果请结合 effects.csv 中的改变比例和三种子差异判断。',
'对每条查询，在 101 个候选内部随机重排一列，保持其余列和候选标签固定。同一查询各列和三个模型使用同一组置换，随机种子 261216。标 * 的两维在查询内恒定，改用整列置零，衡量改变源节点上下文的影响，不能直接和置换量比较。多数计数和天数输入使用 log(1+x)，零值有时也表示缺失。',
table(headers,rows),'## 分数据集解读']
for n in names:
    if n==names[0]:
        text.append('纯 GraphHead 四集平均比 CRAFT 高 0.010182。它在两个二部图上落后，在两张社交图上领先。直接融合在四个数据集上都超过 CRAFT，尤其在 ML-20M 上，单用落后 0.041331，融合却提升 0.080321。说明单独排序较弱的信号也能补充主干。每类只有两个数据集，不能据此推广到所有图。')
        text.append('在这两个二部图里，候选物品没有出边，反向关系也不会出现，代码仅在社交图中计算两种有向两跳匹配。因此第 2、12、13、17、18 维无法区分二部图候选。')
    order=sorted([i for i in range(18) if i not in (8,9)],key=lambda i:-delta[n][i])
    def describe(ids):
        return '、'.join(f'{labels[i]}（{delta[n][i]:+.6f}）' for i in ids)
    text.append('### '+n)
    if n=='GoogleLocal':
        text.append('路径匹配次数在三个种子上的降幅均超过 0.10。以共同物品找到相似用户后，这些用户与候选物品发生过多少次交互，比单看候选有多热门更能影响当前模型的排序。曾正向交互这一列只在 867 条查询上被改变，全局影响会被稀释。')
    if n=='ML-20M':
        text.append('与 GoogleLocal 不同，加权匹配比单纯计数更敏感。项目对热门中间节点降权，这可能帮助区分兴趣相近的用户。打乱曾正向交互也会大幅降分，但该特征可能帮助模型排除已经交互过的负候选，不能由此推出重复交互应获得更高分。源节点总度数置零的影响在三个种子间变号，平均值不能代表稳定收益。')
    if n=='Flickr':
        text.append('是否发生过反向交互的置换降幅达到 0.124359，而在 YouTube 仅为 0.000121。Flickr 对“对方是否先联系过我”非常敏感，但反向交互距今多久的降幅只有 0.001759。互惠关系是一个值得验证的解释，分数本身不能证明行为动机。')
    if n=='YouTube':
        text.append('纯 GraphHead 的平均 MRR 略高于 α = 1 的直接融合。两者差距很小。近 7 天入度在三个种子上都有约 0.06 的降幅，说明短期人气和图路径都影响排序。正向两跳匹配单独打乱后略有改善，其信息也可能已由其他路径特征覆盖。')
    text.append('候选特征中，打乱后降幅最大的是'+describe(order[:3])+'。')
    neg=[i for i in reversed(order) if delta[n][i]<-0.0001]
    if neg:
        text.append('打乱后反而改善超过 0.0001 的有'+describe(neg)+'。')
text+=['## 局限与复核','单列置换会打破相关特征间的关系，例如累计入度和近期入度。分数下降衡量当前权重对该列的依赖，不能当作只用该列的收益，也不能把各列相加。一次置换的随机性未计入三种子的标准差。测试结果只作事后解释，没有用来选参数或删特征。',
'二部图中的路径通过共同物品到达其他用户，再连接候选物品。社交图中统计两跳路径，另分正反方向。不同图类型的同名特征含义有差别。路径计数保留重复记录。源节点特征能通过 ReLU 改变其他特征的作用，即使查询内取值相同也可能影响排序。',
'原始 JSON 的 mrr 第 0 行为原始分，其后依特征顺序存放 18 次干预结果，每行三列对应三个种子。scores.csv 中候选与特征提取秒数三种子共享，打分秒数包含排名，排除预热与干预。复核与全量推理见仓库根目录的 EXPERIMENTS.md。']
(p/'REPORT.md').write_text('\n\n'.join(text),encoding='utf8')
out=['<meta charset="utf-8"><title>GraphHead 独立评测与特征分析</title><style>body{font:16px/1.6 system-ui;max-width:1160px;margin:40px auto;color:#163247;padding:0 24px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:7px;border-bottom:1px solid #dae2e9;text-align:right;white-space:nowrap}th{background:#17384c;color:white}td:first-child{text-align:left}div{overflow:auto}h2{margin-top:36px}</style>']
for block in text:
    if block.startswith('|'):
        out.append('<div><table>')
        for i,line in enumerate(block.splitlines()):
            if i==1:continue
            tag='th' if i==0 else 'td'
            out.append('<tr>')
            for cell in line.strip('|').split('|'):
                cell=cell.strip()
                style=''
                if cell.startswith(('+','-')):
                    x=float(cell)
                    rgb='50,169,147' if x>0 else '244,131,65'
                    style=f' style="background:rgba({rgb},{min(.65,abs(x)**.4*1.6)})"'
                out.append(f'<{tag}{style}>{html.escape(cell)}</{tag}>')
            out.append('</tr>')
        out.append('</table></div>')
    else:
        tag='h'+str(block.count('#')) if block.startswith('#') else 'p'
        out.append(f'<{tag}>{html.escape(block.lstrip("# "))}</{tag}>')
(p/'REPORT.html').write_text(''.join(out),encoding='utf8')
print(table(cols,summary),table(headers,rows),sep='\n')
