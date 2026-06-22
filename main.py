# main.py
from data_preprocessing import load_and_explore_data, preprocess_data
from models import train_evaluate_models
# 引入我们刚才新写的 plot_comprehensive_metrics 函数
from visualization import plot_confusion_matrices, plot_comprehensive_metrics, plot_feature_importance, \
    plot_glm_feature_importance


def main():
    # 1. & 2. 数据探索与预处理
    df = load_and_explore_data()
    X_train, X_test, y_train, y_test, feature_names = preprocess_data(df)

    # 3. 模型构建与调优
    results_dict, models_dict = train_evaluate_models(X_train, X_test, y_train, y_test)

    print("\n=== 各算法最终评估对比 ===")
    for model_name, res in results_dict.items():
        print(
            f"{model_name} -> 准确率: {res['Accuracy'] * 100:.2f}%, F1分数: {res['F1 Score']:.4f} (最优参数: {res['Best Params']})")

    # 4. 可视化
    print("\n=== 4. 结果可视化 ===")

    # 绘制四大指标对比图
    plot_comprehensive_metrics(results_dict)

    # 绘制混淆矩阵
    plot_confusion_matrices(y_test, results_dict)

    # 绘制特征重要性（随机森林 + GLM）
    plot_feature_importance(models_dict['Random Forest'], feature_names)
    plot_glm_feature_importance(models_dict['GLM'], feature_names)


if __name__ == "__main__":
    main()