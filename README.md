# Project 2 · 分类器可视化（Iris）

用 Matplotlib 展示已拟合分类器在 Iris 数据集上的预测行为。训练、划分、标准化与网格预测由 `main.py` 完成，`tasks.py` 实现四个必做绘图函数，`extension.py` 用保存的模型状态做学习回放。

- 仓库地址：https://github.com/wuyanzhang51/project2-visualization
- 完整报告：`report.pdf`（深大实验报告模板编译版），Markdown 版见 `report.md`

## 目录结构

```
main.py                 数据加载、模型训练、网格预测与绘图调用
tasks.py                四个必做绘图函数 + draw_frame() 回放钩子
extension.py            Task 4 学习回放，生成学习过程图
requirements.txt        依赖
data/
  learning_states.npz   301 组保存的 (W, b)
  learning_history.csv  对应 epoch 的验证准确率
outputs/                7 张结果图
report.pdf              编译好的实验报告
report.md               报告 Markdown 版
```

## 复现

```bash
python -m pip install -r requirements.txt
python main.py --completed     # 严格检查：应输出 Unfinished plotting calls: 0
python extension.py            # 生成 outputs/learning_replay.png
```

## 主要结果

| 项目 | 结果 |
| --- | --- |
| 逻辑回归 | 41/45 = 91.1%，决策边界平滑 |
| 随机森林 | 43/45 = 95.6%，决策边界呈阶梯状 |
| 合成探针 A = (5.0, 1.2) cm | 逻辑回归判 versicolor，随机森林判 virginica |
| Task 4 学习回放 | 验证准确率 26.7% → 68.9% → 91.1% |

## 输出图览

- `outputs/logistic_regions.png` / `outputs/forest_regions.png`：2D 决策区域
- `outputs/logistic_probabilities.png` / `outputs/forest_probabilities.png`：三类别概率图（统一 0–1 色标）
- `outputs/boundary_3d.png`：P(virginica) = 0.5 决策平面
- `outputs/probability_3d.png`：3D 概率探针
- `outputs/learning_replay.png`：学习回放
