"""Render the fixed-parameter test table. Uses only audited values from ablation.csv."""
from argparse import ArgumentParser
from export_data import read_csv
from plots import Figure, ROOT, CURVE, TEXT, MARK, GRID, INK, MUTED, chrome_path, write_png
from protocol import GROUPS, DATASETS, require


def main():
    parser=ArgumentParser()
    parser.add_argument("--png", action="store_true")
    parser.add_argument("--chrome")
    args=parser.parse_args()
    rows=read_csv("ablation")
    require([r["Group"] for r in rows]==list(GROUPS),"Group mismatch")
    title="八组消融实验中，GraphHead 带来了主要提升"
    sub="A  为 GraphHead（α = 1）        B  为混合采样（近期占 2/3）        C  为时间衰减（λ = 0.25）"
    fig=Figure(title,sub)
    names=[*DATASETS,"Macro"]
    xvalues=[645,857,1066,1264,1474]
    switches=[283,365,447]
    fig.text(112,229,"实验组",27,bold=True)
    for x,name in zip([*switches,*xvalues,1719],["A","B","C",*DATASETS,"等权平均","相对原版 Δ"]):
        fig.text(x,229,name,27,"middle",bold=True)
    fig.line(90,254,1830,254,GRID,2)
    for i,row in enumerate(rows):
        y=255+i*77
        if i in (1,7):
            fig.rect(90,y,1740,77,"#EFF6F8" if i==1 else "#E2F1F4")
        fig.text(112,y+49,row["Group"],28,color=CURVE if i in (1,7) else INK,bold=True)
        for x,k in zip(switches,["A_GraphHead","B_MixedSampling","C_TimeDecay"]):
            if row[k]:
                fig.node("path",d=f"M{x-12} {y+38} l8 8 l17 -18",fill="none",
                         stroke=CURVE,stroke_width=5,stroke_linecap="round",stroke_linejoin="round")
            else:
                fig.line(x-10,y+39,x+10,y+39,"#91A4AE",3)
        for x,name in zip(xvalues,names):
            value=row[name+"_MRR_mean"]
            lead=value==max(r[name+"_MRR_mean"] for r in rows)
            fig.text(x,y+49,f"{value:.6f}",29,"middle",CURVE if lead else INK,bold=lead)
        diff=row["Macro_delta_mean"]
        fig.text(1719,y+49,f"{diff:+.6f}" if i else "—",29,"middle",
                 MARK if diff<0 else CURVE if i in (1,7) else TEXT,bold=i in (1,7))
        fig.line(90,y+77,1830,y+77,GRID,1)
    for x in (530,1364,1584):
        fig.line(x,191,x,871,GRID,1)
    gain=rows[-1]["Macro_MRR_mean"]-rows[1]["Macro_MRR_mean"]
    fig.text(100,939,f"单独加入 A 使平均 MRR 提高 {rows[1]['Macro_delta_mean']:.6f}，在此基础上同时加入 B 和 C 再提高 {gain:.6f}。",31,color=CURVE,bold=True)
    fig.text(100,1000,"完整测试集   /   每次查询 1 正 100 负   /   各列取 3 个种子的均值   /   加粗数字标出该列最高 MRR   /   差值用未舍入分数计算",23,color=MUTED)
    path=ROOT/"figures"/"ablation.svg"
    path.parent.mkdir(exist_ok=True)
    fig.save(path)
    if args.png:
        write_png(chrome_path(args.chrome),path,2)


if __name__=="__main__":
    main()
