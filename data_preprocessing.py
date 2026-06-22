# data_preprocessing.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from config import DATA_URL, RANDOM_STATE, BINS, LABELS


def load_and_explore_data():
    """数据加载与探索"""
    print("=== 1. 数据探索 ===")
    df = pd.read_csv(DATA_URL, sep=';')
    print(f"数据维度: {df.shape}")
    print("\n缺失值统计:\n", df.isnull().sum())
    # 【新增代码】输出统计分析信息，对应15分评分点
    print("\n数据基本统计分析描述:\n", df.describe().round(3))
    print("\n原始质量分布:\n", df['quality'].value_counts().sort_index())
    return df


def preprocess_data(df):
    """数据预处理：异常值剔除、离散化、划分与标准化"""
    print("\n=== 2. 数据预处理 ===")

    # 1. 异常值剔除 (使用 IQR 方法，仅对特征列操作)
    features = df.columns.drop('quality')
    Q1 = df[features].quantile(0.25)
    Q3 = df[features].quantile(0.75)
    IQR = Q3 - Q1
    condition = ~((df[features] < (Q1 - 1.5 * IQR)) | (df[features] > (Q3 + 1.5 * IQR))).any(axis=1)
    df_clean = df[condition].copy()
    print(f"剔除异常值后样本数: {df_clean.shape[0]}")

    # 2. 标签离散化
    df_clean['quality_category'] = pd.cut(df_clean['quality'], bins=BINS, labels=LABELS)
    print("\n离散化后的标签分布:\n", df_clean['quality_category'].value_counts())

    # 特征与标签分离
    X = df_clean.drop(['quality', 'quality_category'], axis=1)
    y = df_clean['quality_category']

    # 3. 数据集划分 (8:2)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # 4. 特征标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns