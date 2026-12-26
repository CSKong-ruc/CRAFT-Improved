# CRAFT 时序图交互预测项目报告

在 Overleaf 选择 New Project → Upload Project，直接上传本工程 ZIP。主文档为根目录 main.tex。编译器选择 XeLaTeX，推荐 TeX Live 2025。参考文献使用 BibTeX，Overleaf 会自动处理交叉引用。无需外部下载或 shell-escape。

- 在 main.tex 顶部填写 StudentName、StudentID、StudentClass。留空时自动隐藏。需要改标题可编辑 ReportTitle。
- sections/ 按报告顺序存放正文与附录。main.tex 中的 clearpage 控制章节起页，正文变长时可自行调整。
- tables/ 中的 t01.tex 至 t18.tex 对应 18 张可编辑表格。每个文件都包含表题、数值、标签和说明。
- figures/ 存放本次实验生成的 5 张 4K 图，编辑正文里的 includegraphics 即可替换。
- references.bib 存放 4 条参考资料。style.tex 控制中文字体、页面、表格颜色和标题格式。
- 作者字段未预填。报告表格是已有结果的静态记录，修改表格不会自动改变正文中的数字。

本地编译可从项目根目录执行以下命令。

```bash
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

实验记录、原始 CSV、复核命令和模型实现见 https://github.com/CSKong-ruc/CRAFT-Improved 。如果从 GitHub 仓库下载整套代码，请将 latex 目录内的内容压缩到 ZIP 根层上传。
