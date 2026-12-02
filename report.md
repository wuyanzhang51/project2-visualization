# Project 2 报告：分类器可视化

## 1. 做了什么

本作业把 `main.py` 已经拟合好的模型结果画成图。训练、划分、缩放和网格预测都由 `main.py` 完成；我在 `tasks.py` 中实现了四个必做绘图函数，并额外实现了 `draw_frame()` 与 `extension.py`，用保存的模型状态做了一次学习回放。

运行严格检查：

```bash
python main.py --completed
```

输出显示 `Unfinished plotting calls: 0`，六张必做图全部生成。随后运行：

```bash
python extension.py
```

生成 Task 4 扩展图。

## 2. 输出文件

| 文件 | 内容 |
| --- | --- |
| `outputs/logistic_regions.png` | 逻辑回归的三类别决策区域 |
| `outputs/logistic_probabilities.png` | 逻辑回归的三张类别概率图 |
| `outputs/forest_regions.png` | 随机森林的三类别决策区域 |
| `outputs/forest_probabilities.png` | 随机森林的三张类别概率图 |
| `outputs/boundary_3d.png` | 二分类模型的 0.5 决策平面 |
| `outputs/probability_3d.png` | 二分类模型的三维概率探针 |
| `outputs/learning_replay.png` | Task 4 扩展：三个 epoch 的决策区域与准确率曲线 |

## 3. 坐标轴、单位与颜色

### 2D 图（Task 1）

- 横轴：花瓣长 `x₃`，单位 cm；纵轴：花瓣宽 `x₄`，单位 cm。
- 三类别固定配色：山鸢尾 setosa 蓝色，变色鸢尾 versicolor 橙色，维吉尼亚鸢尾 virginica 绿色。
- 决策区域用 `contourf` 填充，实测花用 `scatter` 叠加；两者共用同一套颜色，方便直接比较“真实类别”和“模型预测区域”。
- 黑色星号是合成探针 A = (5.0, 1.2) cm。它不是真实采集的花，只是用来向模型提问的坐标。
- 三张概率图分别显示 `P(setosa)`、`P(versicolor)`、`P(virginica)`。色标统一为 0–1，颜色条标注 `Probability`，因此三张图可以横向比较。A 点上还标注了对应概率读数。

### 3D 图（Task 2 / Task 3）

- 三个轴依次是花萼宽 `x₂`、花瓣长 `x₃`、花瓣宽 `x₄`，单位均为 cm。
- `boundary_3d.png` 中灰色平面是 `P(virginica) = 0.5` 的决策面，橙色点是变色鸢尾，绿色点是维吉尼亚鸢尾；实测点用黑边突出以便和半透明平面区分。
- `probability_3d.png` 用 11 × 15 × 11 = 1815 个三维探针给空间着色，颜色表示 `P(virginica)`，色标固定 0–1；黑色空心圆是 100 朵实测非山鸢尾花。

## 4. 评估设置

2D 部分使用 scikit-learn 自带的 Iris 数据集，共 150 朵花。划分方式为：

```python
train_test_split(test_size=0.3, stratify=y, random_state=42)
```

因此得到 **105 朵训练花 + 45 朵验证花**。`StandardScaler` 只在 105 朵训练花上 `fit`，训练集、验证集和探针坐标都只做 `transform`。这样做避免把验证集信息泄漏进训练流程。

3D 部分换成二分类问题：只保留 50 朵变色鸢尾和 50 朵维吉尼亚鸢尾，共 100 朵，用 `x₂, x₃, x₄` 三个**原始厘米值**拟合逻辑回归。它不使用缩放器，所以平面方程的系数直接对应 cm。

Task 4 的回放沿用同样的 105/45 划分和缩放器；状态文件只是给出 301 组已训练好的 `(W, b)`，回放时没有重新训练。

## 5. Task 1：两个分类器的比较

| 模型 | 验证准确率 | 区域形态 | A 点概率（setosa / versicolor / virginica） | A 点预测 |
| --- | --- | --- | --- | --- |
| 逻辑回归 | 41/45 = 91.1% | 平滑的线性边界 | 0.0131 / 0.8471 / 0.1398 | versicolor |
| 随机森林 | 43/45 = 95.6% | 阶梯状、轴对齐的边界 | 0.0000 / 0.3800 / 0.6200 | virginica |

同样的 A = (5.0, 1.2) cm，在两个模型下得到不同结论，这是因为它们学到的决策函数不同：逻辑回归给出一条线性分界，随机森林由多棵树的局部划分投票，边界呈台阶状。

两张区域图使用相同的训练/验证划分、特征坐标和坐标范围，因此可以直接比较。随机森林在这批验证花上更高（95.6% vs 91.1%），但它的边界也更锯齿化；逻辑回归的边界更平滑、更容易用方程解释。

## 6. 重叠与误判

两类鸢尾在花瓣长 5.0–5.6 cm、花瓣宽 1.4–1.7 cm 附近明显重叠。验证集中：

- 样本 77：真实 versicolor，`x₃=5.0, x₄=1.7`，两个模型都判成 virginica；
- 样本 106：真实 virginica，`x₃=4.5, x₄=1.7`，两个模型都判成 versicolor；
- 逻辑回归另外误判样本 133、134；随机森林没有误判这两朵。

这解释了为什么区域内会出现“背景色与散点颜色不一致”的位置：背景是模型预测，散点是真实标签。可视化把这种重叠变成了可以直接指出的空间位置。

## 7. 3D 视图的含义

二分类逻辑回归的线性打分为：

```text
s = w₂x₂ + w₃x₃ + w₄x₄ + b
q = P(virginica) = 1 / (1 + exp(-s))
```

实测系数为 `w₂≈-0.6069, w₃≈2.7950, w₄≈2.4374, b≈-15.9804`。`s=0` 就是 `q=0.5` 的决策平面，例如固定 `x₂=3.00, x₃=5.00` 时，分界处的 `x₄≈1.57 cm`。平面上方（打分更大）倾向 virginica，下方倾向 versicolor。

`probability_3d.png` 进一步把“离边界多远、把握多大”显影出来：探针颜色越接近黄色，`q` 越接近 1；越接近深紫，`q` 越接近 0。二分类模型的 `classes_` 是 `[1, 2]`，所以 virginica 的概率在 `p[:, 1]`，不是三分类时的 `p[:, 2]`。

## 8. Task 4 扩展：学习回放

我选择“replaying saved classifier states”这个扩展，回答的问题是：**同一批花、同一张探针网格，随着模型参数更新，预测区域怎样变化？**

实现位于 `tasks.py` 的 `draw_frame()` 和 `extension.py`：

- 从 `learning_states.npz` 读取 301 组 `(W, b)`；
- 固定探针网格和 150 朵花的位置；
- 只替换 `(W, b)`，用 `(grid @ W + b).argmax(axis=1)` 重算每个网格点的类别；
- 选择 epoch 0、15、300 并排画区域，同时读取 `learning_history.csv` 画准确率曲线。

扩展图让“学习”变得可见：epoch 0 的区域几乎乱分，epoch 15 开始出现三块区域，epoch 300 形成与最终模型接近的三分区。验证准确率同步从 **26.7% → 68.9% → 91.1%**（41/45）。

## 9. 我的贡献

- 实现 `plot_regions()`：用离散 class colormap 画预测区域，叠加真实散点、A 点、图例和类别 colorbar。
- 实现 `plot_probabilities()`：把 `(120, 160, 3)` 概率数组拆成三张图，统一 0–1 色标，并标出 A 点读数。
- 实现 `plot_boundary_3d()`：从 `model.coef_` 解出 `s=0` 平面，叠加两类实测点和图例。
- 实现 `plot_probability_3d()`：构造 1815 个三维探针，按 `P(virginica)` 着色，并用固定 0–1 colorbar 标注。
- 实现 `draw_frame()` 与 `extension.py`：用保存状态做学习回放，没有重新训练模型。
- 撰写本报告的坐标轴、颜色、评估设置、模型比较、误判分析和 3D 解释。

## 10. 复现命令

```bash
git clone https://github.com/wuyanzhang51/project2-visualization.git
cd project2-visualization-student
python -m pip install -r requirements.txt
python main.py --completed
python extension.py
```

## 11. 代码仓库

完整源码、数据与结果图已提交至 GitHub：

- 仓库地址：https://github.com/wuyanzhang51/project2-visualization
- 克隆地址：https://github.com/wuyanzhang51/project2-visualization.git
