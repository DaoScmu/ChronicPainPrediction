# 术后慢性疼痛（CPSP）预测模型

[English](README.md) | 简体中文

本仓库是术后慢性疼痛（CPSP）建模流程的参考实现：基于 SHAP 的特征筛选、
超参数调优、带概率校准的 XGBoost 分类器，以及在固定特异度工作点上的
交叉验证评估。

仓库只包含**训练与评估**代码，不含任何临床数据，也不提供部署界面。
它面向拿不到研究队列数据的人：把脚本指向一份结构相同的自有数据，整条流程
即可原样跑通。仓库内附一个结构兼容的合成数据生成器，便于在没有真实数据时
先端到端完整跑一遍。

## 1. 流程做了什么

1. **加载** —— 特征表与标签表共用同一病人索引；若含 `CPSPF` 直接使用，否则
   由 `PCS`、`PITS`、`PRO` 三个子评分按 `PCS >= 3 and PITS >= 2 and PRO >= 3`
   派生。
2. **在全部候选变量上做五个分类器的对比** —— 逻辑回归、随机森林、多层感知机、
   RBF 支持向量机与 XGBoost，在同一份切分列表上逐折重建并调参，输入为全部
   61 个变量。这次基线对比发生在任何候选表存在之前。
3. **按 SHAP 给候选变量排序** —— 每个交叉验证折在全部 61 个变量（仅该折训练
   部分）上拟合一个参考 XGBoost；TreeSHAP 值按变量求和取 `|SHAP|`，跨五折
   累加成一份排名；top-k（默认 20）**只取一次**，此后所有环节固定使用，因此
   候选表不依赖某一次数据划分。
4. **在筛出的变量上拟合并评估分类器** —— 在保留变量上做 5 折分层交叉验证，
   可按需在每折内部做网格搜索，随后做概率校准。
5. **导出** —— 用全量数据拟合，导出包含分类器、预处理器与特征列表的自包含
   bundle；后续评估或打分时套用的变换与特征顺序与训练时完全一致。

## 2. 方法

| 环节 | 实现 |
|---|---|
| 候选预测变量 | 61 个围术期变量（术前、术中、术后第 1 天）—— `painmodel/columns.txt` |
| 模型对比 | LR、RF、MLP、SVM、XGBoost，在全部候选变量上用同一套切分（`painmodel/models.py`、`scripts/run_compare.py`） |
| 特征筛选 | 用参考 XGBoost（每折在全部 61 个候选变量、该折训练部分上拟合）计算 TreeSHAP；按变量累加 \|SHAP\| 并跨折汇总成一份排名；top 20 只取一次（`painmodel/features.py`） |
| 分类器（候选变量子集上） | XGBoost，`learning_rate=0.01`、`max_depth=3`、`subsample=0.5`、`gamma=1`、`alpha=1`、`n_estimators=500`、`random_state=42` |
| 超参数调优 | 外层每折内部做网格搜索，范围为常规候选值 —— `painmodel/config.py::PARAM_GRID`，由 `painmodel/models.py::make_search` 施加 |
| 概率校准 | `CalibratedClassifierCV(cv="prefit")`，默认 Platt 缩放，可选保序回归 |
| 评估 | 5 折分层交叉验证：AUROC、ACC、F1、精确率、灵敏度、特异度 |

## 3. 安装

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                                    # optional, for the painmodel package
```

Python >= 3.10。已验证版本：numpy 1.26.4、pandas 2.1.4、scipy 1.11.4、
scikit-learn 1.3.2、xgboost 1.7.6、shap 0.42.1。

## 4. 数据约定

输入为两个共用同一索引（`Line` 列）的 CSV：

* **特征表** —— 每行一个病人，61 列的列名必须与 `painmodel/columns.txt`
  完全一致。`SurgeryType` 取 0–6（`painmodel.config.SURGERY_MAP`）。
* **标签表** —— 必须包含 `CPSPF`，或包含 `PCS`、`PITS`、`PRO` 三个子评分由
  其派生 `CPSPF`。

预处理顺序是"先标准化、再用均值填充"。`StandardScaler` 计算均值方差时忽略
NaN，填充器则在标准化后的尺度上拟合；顺序固定在
`painmodel.data.Preprocessor` 里，训练与推理一致，因此对 bundle 打分时新病人
走的是与训练完全相同的变换。

## 5. 快速开始

```bash
python scripts/make_synthetic.py --n 600      # writes datas/synth_X.csv, datas/synth_y.csv
python scripts/run_compare.py                 # five classifiers  -> out/model_comparison.csv
python scripts/run_cv.py                      # shortlist + CV    -> out/cv_metrics.csv
python scripts/run_final.py                   # full fit          -> models/model.pkl
pytest -q                                     # pipeline tests
```

给 `run_cv.py` 或 `run_final.py` 加 `--tune`，分类器就从配置里的固定超参数切换
为内层网格搜索；`run_compare.py` 默认对每个模型调参，可用 `--no-tune` 关闭。
它默认在全部候选变量上对比；加 `--top-k 20` 则改用 SHAP 候选表。

使用自己的数据时，把 `--x/--y` 指向你的文件，其余不变：

```bash
python scripts/run_cv.py --x datas/my.csv --y datas/myy.csv --target CPSPF --tune
python scripts/run_final.py --x datas/my.csv --y datas/myy.csv --out models/model.pkl --tune
```

## 6. 输出

| 产物 | 内容 |
|---|---|
| `out/shap_ranking.csv` | 每个候选预测变量一行，单列 `importance`（跨折累加的 \|SHAP\|），降序排列 |
| `out/selected_features.txt` | 入选变量名，按排名顺序每行一个；可用 `--features-file` 传回 |
| `out/cv_metrics.csv` | 每折一行，列为 `AUROC`、`ACC`、`F1`、`Precision`、`Sensitivity`、`Specificity` |
| `out/model_comparison.csv` | 同样的指标列，索引为 `(fold, model)`——各分类器在共享切分上各占一块；默认用全部候选变量，给出 `--top-k` 时用 SHAP 候选表 |
| `out/best_params.csv` | 每 `(fold, model)` 一行，给出内层搜索选中的超参数 |
| `models/model.pkl` | bundle：`model`（校准后的分类器）、`preprocessor`、`features`；用 `painmodel.model.load_bundle` 读回 |

指标脚本还会把跨折均值与 95% 置信区间打印到标准输出，区间按逐折数值用 t
分布计算。

要对新病人打分，从 bundle 里取回变换并调用评估时用的同一个预测函数：

```python
from painmodel.model import load_bundle, predict_proba

bundle = load_bundle("models/model.pkl")
X_new = my_frame[bundle["features"]]
prob = predict_proba(bundle["model"], bundle["preprocessor"].transform(X_new))
```

## 7. 目录结构

```
painmodel/
  config.py      常量、手术类型编码、XGBoost 超参数、PARAM_GRID
  data.py        数据加载、CPSP 表型规则、Preprocessor
  features.py    SHAP 排序与 top-k 选择
  model.py       分类器、概率校准、bundle 存取
  models.py      LR / RF / MLP / SVM / XGBoost 及调参封装
  evaluate.py    逐折指标、模型对比、带置信区间的汇总
  synthetic.py   结构兼容的合成数据生成器
scripts/         run_cv.py, run_compare.py, run_final.py, make_synthetic.py
tests/           合成数据上的流程测试
datas/           数据目录（内容不纳入版本管理）
```

## 8. 报告口径

灵敏度与特异度在**固定特异度 95%** 的 ROC 点上报告：取假阳性率最接近 0.05
的那个点，而不是 0.5 概率阈值。因此这些数值不能与无阈值指标直接比较；
全仓库（包括分类器之间的对比）统一使用
`painmodel.evaluate.point_metrics` 这一份实现。

## 9. 可复现性

全程 `random_state=42`。交叉验证切分、预处理、网格搜索与概率校准都在每折
内部拟合，测试折的信息不会进入训练或模型选择。SHAP 排名只生成一次，由五个
参考模型累加 `|SHAP|` 得到，因此候选表不依附于某一次划分。只用 CPU：
XGBoost 在 CPU 上构建直方图，结果不依赖 GPU 是否可用。

## 10. 数据可得性与伦理

仓库不随附任何患者级数据。`painmodel.synthetic` 生成的数据与真实数据同结构、
同缺失模式、同患病率，仅用于让流程能端到端执行；它不含任何临床信息，不得
用于推断。获取研究队列数据需通过伦理审批并签署数据使用协议。

单中心队列报告的效能不能不加外部验证就迁移到其他医院；本仓库的输出描述的是
模型"如何构建与评估"，而不是"在床旁该如何使用"。

## 11. 许可与引用

按 **MIT 许可**发布（见 `LICENSE`）：允许学术与商业复用，需署名；软件按
原样提供，不含任何担保。它是研究实现，不是医疗器械，不得作为临床决策的
唯一依据。

引用元数据在 `CITATION.cff`，GitHub 会据此渲染 "Cite this repository" 按钮：

```bibtex
@software{cpsp_prediction_2026,
  title   = {CPSP Prediction: SHAP-based Feature Selection with a Calibrated XGBoost Model},
  author  = {Dao},
  year    = {2026},
  version = {1.0.0},
  license = {MIT}
}
```
