# config.py
import numpy as np

# 数据集URL
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"

# 随机种子，确保实验可复现
RANDOM_STATE = 42

# 标签离散化规则 (依据实验手册)
BINS = [-np.inf, 0.9, 2.9, 4.9, 5.9, 7.9, 8.9, 10.0]
LABELS = ['very bad', 'bad', 'below average', 'average', 'above average', 'good', 'very good']

# 交叉验证折数
CV_FOLDS = 5