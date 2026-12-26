"""Render original training logs and separately measured validation curves."""
import sys, math, csv
from stats import root, improved, names
sys.path.insert(0,str(improved/'course_full'))
from plots import Figure,chrome_path,write_png,INK,TEXT,CURVE,MUTED,GRID
with (root/'summary.csv').open(encoding='utf-8-sig') as file:
    rows=list(csv.DictReader(file))
assert len(rows)==48
fig=Figure("GraphHead 的训练损失和验证表现","exp01  ·  每个数据集取 3 个种子的平均值  ·  每轮在相同的 16,384 条验证查询上独立评估 GraphHead，未融合 CRAFT")
# Columns denote datasets. Each panel has its own scale.
for j,n in enumerate(names):
    x0=272+j*395
    if j>0: fig.line(x0-9,193,x0-9,927,GRID,1)
    fig.text(x0+181,219,n,30,'middle',INK,True)
for i,(key,label,desc,source,color) in enumerate([
    ('original_train_loss','训练损失','1 正 32 负','原训练日志','#145570'),
    ('val_loss','验证损失','1 正 100 负','GPU 补跑','#B34C13'),
    ('val_mrr','验证 MRR','1 正 100 负','GPU 补跑','#087460')]):
    ytop=244+i*235
    if i: fig.line(83,ytop-12,1835,ytop-12,GRID,1.4)
    fig.text(86,ytop+72,label,27,color=color,bold=True)
    fig.text(86,ytop+113,desc,22,color=TEXT)
    fig.text(86,ytop+149,source,22,color=MUTED)
    for j,n in enumerate(names):
        x0=272+395*j
        xx=x0+91
        data=[float(r[key]) for r in rows if r['dataset']==n]
        assert len(data)==12
        fig.text(xx+129,ytop+22,f'{data[0]:.4f}   →   {data[-1]:.4f}',24,'middle',color,True)
        a,b=min(data),max(data)
        step=.001 if b-a<.05 else .01
        lo=math.floor((a-(b-a)*.08)/step)*step
        hi=math.ceil((b+(b-a)*.08)/step)*step
        if round((hi-lo)/step)%2==1: hi+=step
        y0=ytop+50
        def X(k):return xx+k*24
        def Y(v):return y0+124*(hi-v)/(hi-lo)
        for val in (lo,(hi+lo)/2,hi):
            fig.text(xx-15,Y(val)+6,f'{val:.3f}' if step==.001 else f'{val:.2f}',19,'end',MUTED)
            fig.line(X(0),Y(val),X(11),Y(val),GRID,1.3)
        for k in (0,2,5,8,11):
            fig.text(X(k),ytop+202,str(k+1),18,'middle',MUTED)
        fig.node('polyline',points=' '.join(f'{X(k)},{Y(v):.2f}' for k,v in enumerate(data)),stroke=color,fill='none',stroke_width=3.7,stroke_linejoin='round')
        for k,v in enumerate(data):
            fig.node('circle',cx=X(k),cy=Y(v),r=5 if k in (0,11) else 3.4,fill=color)
fig.line(84,946,1836,946,GRID,2)
fig.text(86,986,'横轴为训练轮次，箭头连接第 1 轮和第 12 轮的均值。各图纵轴刻度独立，损失越低越好，MRR 越高越好。',22,color=TEXT)
fig.text(86,1024,'原实验只保存最终权重。下两行来自相同设置的独立复跑，训练与验证的候选数不同，两种交叉熵的绝对值不能直接比较。',22,color=MUTED)
path=root/'GraphHead.svg'
fig.save(path)
if '--png' in sys.argv:
    write_png(chrome_path(None),path,2)
