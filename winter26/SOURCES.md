# 资料来源与许可

## 课程沿革

- [colizz/ml-tutorial · v2025-01-nku](https://github.com/colizz/ml-tutorial/tree/v2025-01-nku) 为本教程的前一版。第一章保留了 PyTorch 基础示例，第二章沿用语言模型中的 Transformer 拆解，第三章延续从手写模块到内建模块的训练流程。
- [prbbing/FastMLTutorial](https://github.com/prbbing/FastMLTutorial) 的[离线算法实验](https://github.com/prbbing/FastMLTutorial/blob/main/notebook/FastML_Tutorial_PartI_Offline_Algorithms.ipynb) 提供了第一章的 21 项特征定义。全量实验将两个隐藏层扩展到各 256 个神经元。本教程分开 b、c 和 light 三类，将输出层改为三个节点。
- PyTorch 示例还参考 [PyTorch 60 分钟教程](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html) 与 [UvA Deep Learning Tutorials](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial2/Introduction_to_PyTorch.html)。
- 第二章参考 Lewis Tunstall、Leandro von Werra 和 Thomas Wolf 的 [Natural Language Processing with Transformers，第 3 章](https://github.com/nlp-with-transformers/notebooks/blob/main/03_transformer-anatomy.ipynb)。该书配套 Notebook 仓库采用 [Apache 2.0](https://github.com/nlp-with-transformers/notebooks/blob/main/LICENSE)。

## 数据与模型

**JetSet**　ATLAS Collaboration (2025), [ATLAS tt̄ simulation for ML-based jet flavour tagging (JetSet)](https://opendata.cern.ch/record/93940), CERN Open Data Portal. [DOI 10.7483/OPENDATA.ATLAS.QG8W.TO8P](https://doi.org/10.7483/OPENDATA.ATLAS.QG8W.TO8P). 数据按 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) 发布。

- 两章都从 [CERN 镜像下载完整 small 文件](https://coli.web.cern.ch/coli/share/ml-data/JetSet/mc-flavtag-ttbar-small.h5)，按相同条件筛选喷注，以事件号分组划分训练、验证和测试集。训练时分块迭代本地 H5 缓存。标准化统计量在完整训练集上分块拟合，分位数估计和第三章的输入分布图用 100,000 个随机抽取的训练喷注。
- [Playground 数据](playground/jets.json) 来自训练集的 4,500 个不同事件，每类 1,500 个喷注。每行依次存放有效径迹数、带符号 d₀ 显著度的算术平均值和类别编号。0、1、2 依次代表 b、c、light。
- [三维示例](assets/vis/jet.json) 取自事件 31590324 的一个喷注。圆锥、曲线和放大的偏移用于教学示意。[张量数据](assets/vis/flow.json) 来自第三章六层手写版 Transformer 对这一喷注的前向计算，使用第 9 轮的权重。
- 第一章的[衰变与重建对照图](assets/vis/decay.html) 补充了[同一喷注的真值与重建数据](assets/vis/decay.json)。强子飞行距离由 `truth_hadrons` 中的衰变顶点坐标计算。径迹按 `ftagTruthParentBarcode` 和真值顶点编号关联到各自的来源，左图虚线使用重建径迹的方向示意。变量定义见 [JetSet 字段说明](https://gitlab.cern.ch/atlas/open-data/transforming-jet-flavor/-/blob/main/vars_open.md)。

**GN2**　第三章参照 ATLAS Collaboration 的 [Transforming jet flavour tagging at ATLAS](https://www.nature.com/articles/s41467-025-65059-6)、[JetSet 数据说明](https://gitlab.cern.ch/atlas/open-data/transforming-jet-flavor) 及[公开训练配置](https://gitlab.cern.ch/atlas/open-data/transforming-jet-flavor/-/blob/main/pretrained_model/GN2_open_data_20250429-T173113/config.yaml)。每条径迹采用 19 个径迹变量和 2 个喷注变量。课堂模型使用六层编码器，每层 8 个注意力头，模型宽度为 256。训练目标只有喷注三分类。

**JetClass**　Ex 使用 Huilin Qu、Congqiao Li 和 Sitian Qian 的 [JetClass 数据集](https://doi.org/10.5281/zenodo.6619768) 的[课程子集](https://coli.web.cern.ch/coli/share/ml-data/JetClass/)。大半径喷注的物理背景见 [Particle Transformer for Jet Tagging](https://arxiv.org/abs/2202.03772) 第 2 节。粒子输入参考 [JetClass_full.yaml](https://github.com/jet-universe/particle_transformer/blob/main/data/JetClass/JetClass_full.yaml) 中的 `pf_features`。喷注标记示意图和十类喷注的粒子分布图取自 [Particle Transformer 官方仓库](https://github.com/jet-universe/particle_transformer/tree/main/figures) 的 `jet-tagging.png` 和 `dataset.png`（[MIT 许可](assets/figures/particle-transformer-LICENSE.txt)）。

**BERT**　第二章通过 [Transformers](https://github.com/huggingface/transformers) 运行 [BERT base uncased](https://huggingface.co/google-bert/bert-base-uncased)（Apache 2.0），使用 Jesse Vig 的 [BertViz](https://github.com/jessevig/bertviz)（[Apache 2.0](https://github.com/jessevig/bertviz/blob/master/LICENSE)）展示注意力。网页中的中文视图读取预先计算的注意力张量，仓库没有打包完整的 BERT 权重。

## 图示、交互与软件

- 第一章的[框架使用统计图](assets/figures/frameworks-2025.jpg) 来自 Papers with Code Trends，取自 Ji’an Zhou 和 Lishuo Song 的 [Black Hat USA 2025 讲义第 8 页](https://i.blackhat.com/BH-USA-25/Presentations/US-25-Jian-Lishuo-Safe-Harbor-or-Hostile-Waters.pdf#page=8)。图中按代码仓库的创建季度统计各框架在论文实现中的占比，时间范围为 2021 年 6 月至 2025 年 6 月。
- 第二章的 CMS 性能图、文本与图像的 token 示意图、两张课堂插图和注意力计算图取自 [CMSDAS CERN 教程](https://github.com/colizz/ml-tutorial/blob/v2026-10-cmsdas-cern/part3_transformer.ipynb)，保留[该版本的原图](https://github.com/colizz/ml-tutorial/tree/v2026-10-cmsdas-cern/figures)。喷注标记性能图来自 [CMS-DP-2024-066](https://cds.cern.ch/record/2904702)。编码器、上下文嵌入、注意力运算、多头注意力和层归一化的五张配图沿用[原教程图集](https://github.com/colizz/ml-tutorial/tree/v2025-01-nku/figures)。
- [原版截图](assets/playground.png) 来自 Daniel Smilkov 和 Shan Carter 的 [TensorFlow Playground](https://playground.tensorflow.org/)。本教程的 [Jet Tagging Playground](playground/) 改编自[原版界面](https://github.com/tensorflow/playground)，保留 Google Inc. 2016 版权声明及 [Apache 2.0 许可证](playground/LICENSE)，改用真实喷注样本、三分类训练和中文控件。[三分类截图](assets/jet-playground.png) 来自本教程的浏览器实验。
- 第三章的 TensorBoard 截图使用第一章的 DNN 和第三章六层手写版 Transformer 的训练记录。随附的 [DNN 日志包](data/DNN.zip) 供跨章节比较。训练代码使用 [PyTorch](https://pytorch.org/)、[Lightning](https://github.com/Lightning-AI/pytorch-lightning) 和 [TensorBoard](https://github.com/tensorflow/tensorboard)。
- 讲义的公式由 [KaTeX](https://katex.org/) 排版，采用 [MIT 许可证](assets/math/LICENSE)，版权归 Khan Academy 及其他贡献者。构建讲义时使用 [Marked](https://github.com/markedjs/marked) 处理 Markdown、[highlight.js](https://github.com/highlightjs/highlight.js) 高亮代码。两者分别采用 [MIT](https://github.com/markedjs/marked/blob/v15.0.12/LICENSE.md) 和 [BSD 3-Clause](https://github.com/highlightjs/highlight.js/blob/main/LICENSE) 许可，网页直接呈现构建结果。

以上许可分别适用于对应的资料、数据或软件。引用公开数据时，请保留 JetSet 数据集的 DOI 和 GN2 论文信息。
