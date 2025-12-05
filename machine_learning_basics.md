# 机器学习入门指南

## 目录

- [1. 基本概念](#1-基本概念)
- [2. 常用缩写](#2-常用缩写)
- [3. 符号约定](#3-符号约定)
- [4. 核心公式](#4-核心公式)
- [5. 学习路线](#5-学习路线)

---

## 1. 基本概念

### 1.1 什么是机器学习

机器学习是人工智能的一个分支，通过从数据中学习规律，使计算机能够在没有明确编程的情况下做出预测或决策。

### 1.2 三大学习范式

| 类型 | 英文 | 描述 | 典型应用 |
|------|------|------|----------|
| 监督学习 | Supervised Learning | 从标注数据中学习 | 分类、回归 |
| 无监督学习 | Unsupervised Learning | 从无标注数据中发现模式 | 聚类、降维 |
| 强化学习 | Reinforcement Learning | 通过与环境交互学习 | 游戏AI、机器人控制 |

### 1.3 常见任务类型

- **分类 (Classification)**: 预测离散类别标签
- **回归 (Regression)**: 预测连续数值
- **聚类 (Clustering)**: 将数据分组
- **降维 (Dimensionality Reduction)**: 减少特征数量

---

## 2. 常用缩写

| 缩写 | 全称 | 中文 |
|------|------|------|
| ML | Machine Learning | 机器学习 |
| DL | Deep Learning | 深度学习 |
| NN | Neural Network | 神经网络 |
| CNN | Convolutional Neural Network | 卷积神经网络 |
| RNN | Recurrent Neural Network | 循环神经网络 |
| LSTM | Long Short-Term Memory | 长短期记忆网络 |
| GAN | Generative Adversarial Network | 生成对抗网络 |
| SVM | Support Vector Machine | 支持向量机 |
| KNN | K-Nearest Neighbors | K近邻算法 |
| PCA | Principal Component Analysis | 主成分分析 |
| SGD | Stochastic Gradient Descent | 随机梯度下降 |
| MSE | Mean Squared Error | 均方误差 |
| MAE | Mean Absolute Error | 平均绝对误差 |
| BCE | Binary Cross-Entropy | 二元交叉熵 |
| CE | Cross-Entropy | 交叉熵 |
| ROC | Receiver Operating Characteristic | 受试者工作特征曲线 |
| AUC | Area Under Curve | 曲线下面积 |
| NLP | Natural Language Processing | 自然语言处理 |
| CV | Computer Vision | 计算机视觉 |
| MLP | Multi-Layer Perceptron | 多层感知机 |
| LR | Learning Rate / Logistic Regression | 学习率 / 逻辑回归 |
| RL | Reinforcement Learning | 强化学习 |

---

## 3. 符号约定

### 3.1 数据与变量

| 符号 | 含义 |
|------|------|
| $x$ | 输入特征（标量） |
| $\mathbf{x}$ | 输入特征向量 |
| $\mathbf{X}$ | 输入特征矩阵（数据集） |
| $y$ | 目标值/标签（标量） |
| $\mathbf{y}$ | 目标值向量 |
| $\hat{y}$ | 预测值 |
| $n$ | 样本数量 |
| $m$ 或 $d$ | 特征维度 |
| $k$ | 类别数量 |

### 3.2 模型参数

| 符号 | 含义 |
|------|------|
| $\mathbf{w}$ 或 $\boldsymbol{\theta}$ | 权重参数向量 |
| $b$ | 偏置项 (bias) |
| $\mathbf{W}$ | 权重矩阵 |
| $\alpha$ 或 $\eta$ | 学习率 (learning rate) |
| $\lambda$ | 正则化系数 |

### 3.3 函数与运算

| 符号 | 含义 |
|------|------|
| $f(x)$ 或 $h(x)$ | 假设函数/模型 |
| $L$ 或 $J$ | 损失函数/代价函数 |
| $\nabla$ | 梯度算子 |
| $\frac{\partial}{\partial x}$ | 偏导数 |
| $\sigma$ | Sigmoid 函数 |
| $\mathbb{E}[\cdot]$ | 期望 |
| $P(\cdot)$ | 概率 |
| $\|\mathbf{x}\|$ | 向量范数 |
| $\mathbf{x}^T$ | 向量/矩阵转置 |

---

## 4. 核心公式

### 4.1 线性回归 (Linear Regression)

**模型:**

$$\hat{y} = \mathbf{w}^T \mathbf{x} + b = \sum_{i=1}^{d} w_i x_i + b$$

**损失函数 (MSE):**

$$L = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

**解析解 (Normal Equation):**

$$\mathbf{w} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$

---

### 4.2 逻辑回归 (Logistic Regression)

**Sigmoid 函数:**

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

**模型:**

$$P(y=1|\mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x} + b)$$

**二元交叉熵损失:**

$$L = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log(\hat{y}_i) + (1-y_i) \log(1-\hat{y}_i) \right]$$

---

### 4.3 梯度下降 (Gradient Descent)

**参数更新:**

$$\theta := \theta - \alpha \nabla_\theta L(\theta)$$

**变体:**

- **批量梯度下降 (BGD)**: 使用全部数据计算梯度
- **随机梯度下降 (SGD)**: 每次使用一个样本
- **小批量梯度下降 (Mini-batch GD)**: 使用一小批样本

---

### 4.4 激活函数 (Activation Functions)

| 名称 | 公式 | 特点 |
|------|------|------|
| Sigmoid | $\sigma(x) = \frac{1}{1+e^{-x}}$ | 输出 (0,1)，易梯度消失 |
| Tanh | $\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$ | 输出 (-1,1)，零中心化 |
| ReLU | $\text{ReLU}(x) = \max(0, x)$ | 计算高效，缓解梯度消失 |
| Leaky ReLU | $f(x) = \max(\alpha x, x)$ | 解决 ReLU 死亡问题 |
| Softmax | $\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}$ | 多分类输出概率分布 |

---

### 4.5 正则化 (Regularization)

**L1 正则化 (Lasso):**

$$L_{reg} = L + \lambda \sum_{i} |w_i|$$

**L2 正则化 (Ridge):**

$$L_{reg} = L + \lambda \sum_{i} w_i^2$$

**Dropout:** 训练时随机丢弃神经元，比例为 $p$

---

### 4.6 评估指标

**分类指标:**

| 指标 | 公式 |
|------|------|
| 准确率 (Accuracy) | $\frac{TP + TN}{TP + TN + FP + FN}$ |
| 精确率 (Precision) | $\frac{TP}{TP + FP}$ |
| 召回率 (Recall) | $\frac{TP}{TP + FN}$ |
| F1 分数 | $2 \cdot \frac{Precision \cdot Recall}{Precision + Recall}$ |

> **TP** = True Positive, **TN** = True Negative, **FP** = False Positive, **FN** = False Negative

**回归指标:**

| 指标 | 公式 |
|------|------|
| MSE | $\frac{1}{n}\sum(y-\hat{y})^2$ |
| RMSE | $\sqrt{\frac{1}{n}\sum(y-\hat{y})^2}$ |
| MAE | $\frac{1}{n}\sum\|y-\hat{y}\|$ |
| $R^2$ | $1 - \frac{\sum(y-\hat{y})^2}{\sum(y-\bar{y})^2}$ |

---

### 4.7 神经网络基础

**前向传播:**

$$\mathbf{z}^{[l]} = \mathbf{W}^{[l]} \mathbf{a}^{[l-1]} + \mathbf{b}^{[l]}$$

$$\mathbf{a}^{[l]} = g(\mathbf{z}^{[l]})$$

**反向传播 (链式法则):**

$$\frac{\partial L}{\partial \mathbf{W}^{[l]}} = \frac{\partial L}{\partial \mathbf{z}^{[l]}} \cdot \frac{\partial \mathbf{z}^{[l]}}{\partial \mathbf{W}^{[l]}}$$

---

### 4.8 优化器

| 优化器 | 更新规则 |
|--------|----------|
| SGD | $\theta = \theta - \alpha \nabla L$ |
| Momentum | $v = \beta v + \alpha \nabla L$, $\theta = \theta - v$ |
| Adam | 结合 Momentum 和 RMSprop，自适应学习率 |

**Adam 更新公式:**

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$$

$$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$

$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1-\beta_2^t}$$

$$\theta = \theta - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

---

## 5. 学习路线

```text
1. 数学基础
   ├── 线性代数（矩阵运算、特征值）
   ├── 微积分（导数、梯度）
   └── 概率统计（概率分布、贝叶斯）
   
2. 传统机器学习
   ├── 线性回归、逻辑回归
   ├── 决策树、随机森林
   ├── SVM、KNN
   └── 聚类（K-means）、降维（PCA）
   
3. 深度学习
   ├── 神经网络基础（MLP）
   ├── CNN（图像处理）
   ├── RNN/LSTM（序列数据）
   └── Transformer（NLP）
   
4. 实践工具
   ├── Python (NumPy, Pandas, Matplotlib)
   ├── Scikit-learn（传统ML）
   └── PyTorch / TensorFlow（深度学习）
```

---

## 参考资源

- **书籍**: 《统计学习方法》、《机器学习》(周志华)、《Deep Learning》(Goodfellow)
- **课程**: Andrew Ng 机器学习课程、CS231n、CS224n
- **框架文档**: PyTorch、TensorFlow、Scikit-learn 官方文档
