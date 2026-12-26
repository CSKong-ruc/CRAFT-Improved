"""Generate the Chinese coursework report from audited test and validation records."""
from collections import Counter
from statistics import mean
from protocol import ROOT,DATASETS,SEEDS,KEYS,ALPHAS,DECAYS,GROUPS,OLD,read,sha,require
from summarize import merge_validation,grid_interactions,results,csvout,ALL,numberstats

def table(header,lines):
    return "\n".join(["| "+" | ".join(header)+" |","|---"+"|---:"*(len(header)-1)+"|"]+
                     ["| "+" | ".join(map(str,row))+" |" for row in lines])


def pm(r,field="test_mrr",digits=6,scale=1):
    return f"{r[field+'_mean']/scale:.{digits}f} ± {r[field+'_sd']/scale:.{digits}f}"


def cfg(c):
    a,d,m=c
    return f"{a:g} / {d:g} / {'开' if m else '关'}"


def make_report(rows,agg,fx,cmp,err,stats,inter):
    names=list(DATASETS)
    agg={(x["dataset"],x["group"]):x for x in agg}
    effect={r["dataset"]:r for r in fx}
    macro=effect["平均"]
    score=lambda tag:agg["平均",tag]["test_mrr_mean"]
    delta=lambda t:macro[t+"_mean"]
    counts=Counter(x["source"] for x in rows if x["group"]=="Joint176")
    new=counts["new_locked_test"]
    report=[
        "# CRAFT 时序图交互预测实验报告",
        "## 主要发现",
        f"四个数据集等权平均，原版 CRAFT 的完整测试 MRR 为 **{score('Baseline'):.6f}**。只加 GraphHead 后达到 **{score('A'):.6f}**，三项同时开启达到 **{score('ABC'):.6f}**，比原版提高 {delta('ABC-base'):.6f}（相对提高 {delta('ABC-base')/score('Baseline')*100:.2f}%）。固定参数下，额外加入混合采样和时间衰减使 GraphHead 版本再提高 {delta('ABC-A'):.6f}。",
        f"本次 176 种配置按验证集选优后的平均测试 MRR 为 **{score('Joint176'):.6f}**，相对原先 216 种配置选优结果变化 {score('Joint176')-score('Joint216'):+.6f}。两次网格的取值有交叉，彼此并不包含。选优结果和固定开关消融分别报告。",
        "## 1. 模型、数据与复用依据",
        "- **A 为 GraphHead**。从严格早于查询时刻的历史图提取 18 维特征，复用 exp01 的 1 正 32 负打分网络。总分为 CRAFT 分数加 α 倍的结构分。消融时 A 开启取 α = 1，关闭取 0。",
        "- **B 为混合历史采样**。历史超过窗口长度时，保留最近三分之二，较早的事件分段后取各段中点填入其余三分之一。短历史全部保留。关闭时只取最近窗口。",
        "- **C 为时间衰减**。交叉注意力在 softmax 前减去 λ × ln(1 + 距离查询时刻的天数)。消融时 C 开启取 λ = 0.25，关闭取 0。",
        "沿用 TGB-Seq 原始划分。四个数据集均使用种子 0、1、2。每个数据集沿用同一批 16,384 条验证查询（抽样种子 25843），验证负例种子沿用原始主干配置 24601。测试依次使用 GoogleLocal 43,546、ML-20M 129,291、YouTube 232,865、Flickr 609,679 条完整查询，共 1,015,381 条。所有方法在相同查询上使用 1 个正例和相同的 100 个官方测试负例。并列时按平均名次计算名次倒数。先预测、后更新，同一时间戳的真实交互互不可见。",
        f"模型前向仅使用 Jittor {read(ROOT/'locked.json')['jittor']} 和 JittorGeometric（版本 {read(ROOT/'locked.json')['jittor_geometric']}）。保留项目原有的 NumPy、Numba 历史索引与排名统计。运行前核对主干、GraphHead 权重及候选指纹。所有旧文件原样保留，新产物位于 improved/course_full。旧消融编号 A、B、C 分别对应本报告 B、C、A。按实际开关匹配后的 96 条固定测试记录全部复用。",
        f"新网格在每次运行中有 140 个旧分数和 36 个缺失分数。合计复用 1,680 个，补算 432 个。新增的是 α = 0.0625 或 λ = 0.01 涉及的组合。先锁定全部 12 组验证最优配置，写入 locked.json，再评测。新网格选出的配置中 {12-new} 组命中已有测试记录，{new} 组需首次完整测试。历史仅保存多组合总计时，因此逐阶段补测资源时也校验了已有分数，最大绝对偏差为 {err:.3g}。",
        "所有“均值 ± 样本标准差”都来自 3 个种子（分母 2）。总体先对同种子的 4 个数据集等权平均，再计算种子均值和样本标准差。差值按同种子配对后计算，保留未舍入值参与运算。测试集此前已用于课程项目，本次结果属于补充实验。",
        "## 2. 八组全因子实验",
        "下表为完整测试集 MRR。各行共用 CRAFT 主干，只有 A、B、C 的开关不同。末列为相对同种子基线的绝对增量。",
        table(["组","A","B","C","平均测试 MRR ± SD","ΔMRR"],[
            [t,*["✓" if tag in t and t!="Baseline" else "—" for tag in "ABC"],pm(agg["平均",t]),
             f"{score(t)-score('Baseline'):+.6f}"] for t in GROUPS]),
        table(["组",*names],[[t,*[pm(agg[n,t]) for n in names]] for t in GROUPS]),
        "### 单独加入与逐项移除",
        "前三行用单项模型减去 Baseline，后三行用移除后的模型减去 ABC。移除后为负表示该模块在其他两项开启时带来正收益。",
        table(["对比",*names,"等权平均 ΔMRR ± SD"],[
            [label,*[f"{effect[n][field+'_mean']:+.6f}" for n in names],pm(macro,field)] for label,field in
            [("加入 A","A-base"),("加入 B","B-base"),("加入 C","C-base"),("移除 A（BC−ABC）","remove_A"),
             ("移除 B（AC−ABC）","remove_B"),("移除 C（AB−ABC）","remove_C")]]),
        f"结构分是主增益来源。单独加 B 和 C 的平均变化分别为 {delta('B-base'):+.6f} 和 {delta('C-base'):+.6f}。B 在 ML-20M 上下降，C 只有 GoogleLocal 上升。BC 的平均表现低于原版 {abs(delta('BC-base')):.6f}。当 A 和 B 已经开启，在 ML-20M 和 YouTube 上关掉 C 反而分别提高 {effect['ML-20M']['remove_C_mean']:.6f} 和 {effect['YouTube']['remove_C_mean']:.6f}。这说明 C 不宜无条件开启。",
        "### 协同作用与图类型",
        "令 F(X) 表示对应开关下的平均 MRR。第三项关闭时，AB 的两项交互量为 F(AB) − F(A) − F(B) + F(原版)，其他两项同理。总超额为三项全开增量减去三个单项增量之和。再减去三个两项交互量即为纯三项交互。正值表示该对比在 MRR 尺度上超过加性预期。",
        table(["数据集","AB 交互","AC 交互","BC 交互","纯三项交互","总超额"],
             [[n,*[f"{effect[n][col+'_mean']:+.6f}" for col in ("interaction_AB","interaction_AC","interaction_BC","interaction_ABC","extra_vs_additive")]]
              for n in names+["平均"]]),
        "AB、AC 的总体交互为正，BC 为负。整体超额主要来自结构分与时序模块的两两配合。GoogleLocal 的总超额为负，主要来自 AC 交互（−0.002044）。该数据集单独加入时间衰减能提高 0.008226，但在 GraphHead 上叠加衰减只提高 0.006182。YouTube 和 Flickr 的 BC 交互均为负，一种可能是混合采样保留了远期行为，衰减又降低了这些行为的权重。MRR 也受名次变化的非线性影响，单凭这些差分不能确认因果机制。",
        table(["图类型","只加 A","只加 B","只加 C","三项全开","总超额"],
            [[n,*[f"{effect[n][c+'_mean']:+.6f}" for c in ("A-base","B-base","C-base","ABC-base","extra_vs_additive")]]
             for n in ("二部图","非二部图")]),
        "这里二部图包括 GoogleLocal、ML-20M，非二部图包括 YouTube、Flickr。本组社交图更受益于 GraphHead 和混合采样，而固定衰减使两张社交图都降分。二部图的衰减收益由 GoogleLocal 拉动，ML-20M 同样降分。每类只有两个数据集，不能将差异推广到所有同类图。",
    ]
    # Single-parameter slices use validation data, fixed recent sampling.
    slices=[]
    for n in names:
        line=[n]
        for vary,control in (("alpha","decay"),("decay","alpha")):
            subset=[r for r in stats if r["dataset"]==n and not r["mix"] and r[control]==0.]
            subset.sort(key=lambda r:-r["validation_mrr_mean"])
            x,y=subset[:2]
            line.extend([f"{x[vary]:g}",pm(x,"validation_mrr"),f"{y[vary]:g}",f"{x['validation_mrr_mean']-y['validation_mrr_mean']:.6f}"])
        slices.append(line)
    shapes=[i for i in inter if i["dataset"]=="平均"]
    count_net=sum(r["extra_vs_additive_mean"]>0 for r in shapes)
    count_triple=sum(r["interaction_ABC_mean"]>0 for r in shapes)
    example=next(i for i in shapes if i["alpha"]==1 and i["decay"]==.25)
    report.extend([
        "## 3. 超参数敏感性与联合搜索",
        "以下各图均使用相同验证子集。每个点或格子对应同一配置在三个种子的平均 MRR。α 曲线固定 B 关闭、λ = 0，λ 曲线固定 B 关闭、α = 0。横轴按离散实验档位排列。单参数峰值反映平均曲线上的最优观测点，每个种子的实际联合选参见下一节。",
        "### GraphHead 融合权重 α",
        "![固定原版采样与零衰减时的 α 敏感性](figures/alpha.svg)",
        table(["数据集","峰值 α","验证 MRR ± SD","次优 α","均值差"],[r[:5] for r in slices]),
        "三个数据集在本次网格的 α = 2 处最高，ML-20M 在 0.75 最高，但与 0.5 只差约 0.000031。GoogleLocal 的 2 与 1 也只相差约 0.000240。不同模型原始分数的尺度会影响 α，不能将它解释为图结构的贡献比例。把 α 提高到 16 时，GoogleLocal 与 ML-20M 的验证分数都低于 α = 0。",
        "### 时间衰减 λ",
        "![关闭混合采样和结构分时的时间衰减敏感性](figures/lambda.svg)",
        table(["数据集","峰值 λ","验证 MRR ± SD","次优 λ","均值差"],[[r[0]]+r[5:] for r in slices]),
        "GoogleLocal 在中度衰减下受益，ML-20M 和 Flickr 的峰值在 0.05，YouTube 在关闭衰减时最高。λ = 2 时四个数据集均低于零衰减。过强的时间偏置可能削弱有用的远期信息，尤其是最近活动较少的用户。是否集中发生在这类用户身上还需要按历史长度分组核验。",
        "### 联合网格",
        "α 取 0、0.0625、0.125、0.25、0.5、0.75、1、2、4、8、16。λ 取 0、0.01、0.05、0.1、0.25、0.5、1、2。每个数据集和种子穷举两种采样方式，共 176 组。热力图中固定采样方式，逐格比较 α 与 λ 的组合。",
        "![原版采样下的验证 MRR 热力图](figures/heatmap_recent.svg)",
        "![混合采样下的验证 MRR 热力图](figures/heatmap_mix.svg)",
        f"在 70 对非零 α、λ 上，验证集等权平均的总超额有 {count_net} 对为正，纯三项交互只有 {count_triple} 对为正。以 α = 1 且 λ = 0.25 为例，验证集的总超额为 {example['extra_vs_additive_mean']:+.6f}，纯三项交互为 {example['interaction_ABC_mean']:+.6f}。该点的纯三项交互在验证集和测试集（{delta('interaction_ABC'):+.6f}）上均为小幅正值，但其符号随参数变化，不能说明三项改进能稳定地相互增强。图中强衰减下的正交互也可能来自 GraphHead 缓解了衰减带来的损失，不能据此推断绝对性能更高。全部差分保存在 validation_interactions.csv。",
        "## 4. 只按验证集选参的独立对照",
        "为每个数据集和种子独立选择验证 MRR 最高的配置。完全并列时先取原版采样，再取较小的 λ 和较小的 α。先将所有选定的参数与文件摘要写入 locked.json，再进行完整测试。Joint36 是最早的 36 组合，Joint216 是上一次的 216 组合，Joint176 是本次指定的网格。三套规则都保留，不根据测试表现替换或重选参数。",
        table(["独立对照",*names,"四集平均 ± SD"],[[t,*[pm(agg[n,t]) for n in names+["平均"]]] for t in ("Joint36","Joint216","Joint176")]),
        table(["数据集","种子","α / λ / 混合采样","验证 MRR","完整测试 MRR","相对 Joint216"],[
            [x["dataset"],x["seed"],cfg([x["alpha"],x["decay"],x["mix"]]),f"{x['validation_mrr']:.6f}",
             f"{x['test_mrr']:.6f}",f"{x['test_mrr']-next(r['test_mrr'] for r in rows if r['dataset']==x['dataset'] and r['seed']==x['seed'] and r['group']=='Joint216'):+.6f}"]
            for x in rows if x["group"]=="Joint176"]),
        "联合配置中的混合采样和衰减可以关闭。它们衡量选参规则的效果，不能直接作为 ABC 的消融分数。比如 YouTube 有两个种子关闭了衰减。历史 216 组合包含 α = 1.5、3 和 λ = 0.025、0.15，本轮删去这些取值，同时增加 α = 0.0625 和 λ = 0.01。",
        "与 Joint216 相比，12 组中有 8 组锁定参数相同。YouTube 的种子 1 和 Flickr 的种子 0 都选了新增的 λ = 0.01，验证 MRR 分别提高约 0.000043 和 0.000024，完整测试却分别下降约 0.000024 和 0.000036。GoogleLocal 的种子 0 和 YouTube 的种子 2 则是验证下降、测试上升。测试均值的小幅提高不能归因于新增的衰减档位。",
        "## 5. 训练、完整推理与显存",
        "训练时间引用既有日志。本轮每组新增训练时间均为 0。表中训练小时数包含原主干训练，启用 A 时再加训练特征提取和 GraphHead 训练。结构耗时列是其中的增量，单位为秒。沿用 exp01 将训练特征准备费计入每次独立复现的口径，同一数据集多个种子复用特征时不可简单累加。",
        "推理时间覆盖整套官方测试查询，单位为秒。先在 128 条验证查询上预热。按最多 4,096 条查询分块，复用候选、结构特征、GraphHead 与每种时序设置的 CRAFT 前向。按各组使用的阶段相加，包含候选读取、最近活跃时间查询或完整特征提取、网络前向及返回 CPU、融合和排名，排除模型加载、公共索引构建、验证选参和审计。时间是共享运行中的阶段和，不能把各组相加作为实际墙钟时间。",
        "显存列是各组涉及阶段的进程级采样峰值（MiB），采用 NVML 约每 25 毫秒采样及阶段结束抽样。共享进程包含已加载的两个网络和 Jittor 缓存，峰值相近不能说明模块额外显存为零。另以 nvidia-smi 约每 0.25 秒抽样核对进程总峰值。全流程观察峰值是历史主干、所用结构头及当前推理阶段三者的最大值。它包含不同运行的测量，不是单独进程的精确瞬时峰值。",
    ])
    for n in names:
        report.extend(["### "+n,
           table(["组","继承训练 h","其中结构 s","完整推理 s","推理峰值 MiB","全流程峰值 MiB"],
              [[t,pm(agg[n,t],"inherited_train_s",4,3600),pm(agg[n,t],"inherited_extra_s",2),
                pm(agg[n,t],"inference_s",2),pm(agg[n,t],"peak_mib",1),pm(agg[n,t],"overall_observed_peak_mib",1)] for t in ALL])])
    report.extend([
        "从原版到 ABC，四个数据集的完整推理耗时依次变为原来的 " + "、".join(f"{agg[n,'ABC']['inference_s_mean']/agg[n,'Baseline']['inference_s_mean']:.2f} 倍" for n in names) + "。以 Flickr 为例，原版、仅加 A、三项全开分别用时 19.30、51.52、51.85 秒。主要新增开销已经出现在 A 组，包含提取候选结构特征和打分。B、C 带来的额外耗时较小，能否保留应结合各数据集的验证表现判断。",
        "## 6. 数据追溯与复现",
        "本次只对缺失的验证格子做融合与排名。由于旧记录只有 MRR，没有逐候选分数，新增 α 仍需恢复对应时序分数。每个分块只计算一份 GraphHead 分和每个时序配置的一份 CRAFT 分。测试时从匹配的历史记录取分，缺失时使用锁定参数的新结果。test_runs.csv 的 source 表示分数来源，mrr_check 是资源补测时顺带计算的复核值。",
        "validation.csv 和 validation_stats.csv 包含完整验证网格与三种子统计，alpha_curve.csv 和 lambda_curve.csv 对应两条曲线。test_summary.csv 含所有组的均值及样本标准差。effects_runs.csv 和 effects_summary.csv 记录单项、移除与交互差分。controls_comparison.csv 记录选参策略间的配对差异。validation_cost.csv 为补齐缺失验证项的开销。measurements/ 中的 JSON 保留各阶段秒数、采样次数、权重哈希及查询指纹。",
        "ablation.csv 为八行宽表，运行 export_data.py 生成的 experiment.json 汇总完整网格、测试、差分和计时。复核及重新推理命令见 README.md。主报告中的数据是描述性结果。只有三个随机种子，且四个数据集具有不同规模与交互分布，不能将极小的差异直接解读为统计显著提升。"
    ])
    (ROOT/"REPORT.md").write_text("\n\n".join(report)+"\n",encoding="utf8",newline="\n")
    print([(tag,score(tag)) for tag in ALL])


if __name__=="__main__":
    grids,stats=merge_validation()
    inter=grid_interactions(grids)
    make_report(*results(grids),stats,inter)
