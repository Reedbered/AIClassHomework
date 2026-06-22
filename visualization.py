# visualization.py
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import pandas as pd
from config import LABELS

# 设置绘图风格
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['SimHei']  # 兼容中文标题
plt.rcParams['axes.unicode_minus'] = False


def plot_confusion_matrices(y_test, results_dict):
    """绘制所有模型的混淆矩阵热力图"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (model_name, res) in zip(axes, results_dict.items()):
        # 提取数据集中实际存在的标签
        existing_labels = np.unique(np.concatenate((y_test, res['Preds'])))
        cm = confusion_matrix(y_test, res['Preds'], labels=existing_labels)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=existing_labels, yticklabels=existing_labels)
        ax.set_title(f'{model_name} 混淆矩阵')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')

    plt.tight_layout()
    plt.show()


def plot_metrics_comparison(results_dict):
    """绘制准确率对比图"""
    plt.figure(figsize=(8, 5))
    names = list(results_dict.keys())
    accs = [res['Accuracy'] for res in results_dict.values()]

    ax = sns.barplot(x=names, y=accs, palette="viridis")
    plt.title("算法准确率对比")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.0)

    for i, v in enumerate(accs):
        ax.text(i, v + 0.01, f"{v * 100:.2f}%", ha='center')
    plt.show()


def plot_feature_importance(rf_model, feature_names):
    """绘制随机森林特征重要性"""
    plt.figure(figsize=(10, 6))
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]

    sns.barplot(x=importances[indices], y=feature_names[indices], palette="magma")
    plt.title("特征重要性图 (Random Forest)")
    plt.xlabel("Relative Importance")
    plt.show()



def plot_glm_feature_importance(glm_model, feature_names):
    """绘制广义线性模型(GLM)的特征重要性（基于系数绝对值）"""
    plt.figure(figsize=(10, 6))
    # 取所有类别系数绝对值的平均值作为综合重要性
    importances = np.mean(np.abs(glm_model.coef_), axis=0)
    indices = np.argsort(importances)[::-1]

    # 使用 hue 替代旧版 seaborn 的单纯 palette 用法以消除 FutureWarning
    sns.barplot(x=importances[indices], y=feature_names[indices], hue=feature_names[indices], palette="mako",
                legend=False)
    plt.title("特征权重绝对值图 (GLM - 多项逻辑回归)")
    plt.xlabel("平均绝对系数 (Mean Absolute Coefficient)")
    plt.show()


def plot_comprehensive_metrics(results_dict):
    """绘制所有模型的 准确率、精确率、召回率、F1分数 对比图"""
    # 将字典数据转换为 Pandas DataFrame 格式，方便 Seaborn 绘图
    data = []
    metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1 Score']

    for model_name, res in results_dict.items():
        for metric in metrics_to_plot:
            data.append({
                'Model': model_name,
                'Metric': metric,
                'Score': res[metric]
            })

    df_metrics = pd.DataFrame(data)

    plt.figure(figsize=(10, 6))
    # 使用 seaborn 的 barplot，通过 hue 进行指标分组
    ax = sns.barplot(data=df_metrics, x='Model', y='Score', hue='Metric', palette='viridis')

    plt.title("各算法综合性能指标对比 (加权平均)", fontsize=14)
    plt.ylabel("分数 (Score)")
    plt.xlabel("算法模型")
    plt.ylim(0, 1.0)

    # 在每个柱子上添加具体数值标签
    for p in ax.patches:
        height = p.get_height()
        if height > 0:  # 过滤掉高度为0的空柱子
            ax.annotate(f"{height:.2f}",
                        (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom', fontsize=9, color='black', xytext=(0, 2),
                        textcoords='offset points')

    # 将图例移到图表外侧避免遮挡数据
    plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
    plt.tight_layout()
    plt.show()
