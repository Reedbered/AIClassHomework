# models.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
# 新增引入 precision_score, recall_score, f1_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, \
    f1_score
from config import RANDOM_STATE, CV_FOLDS


def train_evaluate_models(X_train, X_test, y_train, y_test):
    print("\n=== 3. 模型构建与评估 ===")
    results_dict = {}
    models_dict = {}

    # 定义一个辅助函数，用于统一计算四个加权评估指标
    def get_metrics(y_true, y_pred):
        return {
            'Accuracy': accuracy_score(y_true, y_pred),
            'Precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'Recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'F1 Score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }

    # --- 1. 随机森林 (Random Forest) ---
    print("\n[训练中] 随机森林...")
    rf_param_grid = {'n_estimators': [10, 50, 100], 'max_depth': [None, 10, 20]}
    rf_grid = GridSearchCV(RandomForestClassifier(random_state=RANDOM_STATE),
                           rf_param_grid, cv=CV_FOLDS, n_jobs=-1)
    rf_grid.fit(X_train, y_train)
    rf_pred = rf_grid.predict(X_test)

    # 保存指标与预测结果
    results_dict['Random Forest'] = get_metrics(y_test, rf_pred)
    results_dict['Random Forest']['Best Params'] = rf_grid.best_params_
    results_dict['Random Forest']['Preds'] = rf_pred
    models_dict['Random Forest'] = rf_grid.best_estimator_

    print("\n[Random Forest 分类报告]")
    print(classification_report(y_test, rf_pred, zero_division=0))

    # --- 2. 朴素贝叶斯 (Naive Bayes) ---
    print("\n[训练中] 朴素贝叶斯...")
    nb_param_grid = {'var_smoothing': [1e-9, 1e-8, 1e-7]}
    nb_grid = GridSearchCV(GaussianNB(), nb_param_grid, cv=CV_FOLDS)
    nb_grid.fit(X_train, y_train)
    nb_pred = nb_grid.predict(X_test)

    results_dict['Naive Bayes'] = get_metrics(y_test, nb_pred)
    results_dict['Naive Bayes']['Best Params'] = nb_grid.best_params_
    results_dict['Naive Bayes']['Preds'] = nb_pred
    models_dict['Naive Bayes'] = nb_grid.best_estimator_

    print("\n[Naive Bayes 分类报告]")
    print(classification_report(y_test, nb_pred, zero_division=0))

    # --- 3. 广义线性模型 (GLM - 多项逻辑回归) ---
    print("\n[训练中] 广义线性模型 (GLM)...")
    glm_param_grid = {'C': [0.1, 1.0, 10.0]}
    glm_grid = GridSearchCV(
        LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=2000, random_state=RANDOM_STATE),
        glm_param_grid, cv=CV_FOLDS)
    glm_grid.fit(X_train, y_train)
    glm_pred = glm_grid.predict(X_test)

    results_dict['GLM'] = get_metrics(y_test, glm_pred)
    results_dict['GLM']['Best Params'] = glm_grid.best_params_
    results_dict['GLM']['Preds'] = glm_pred
    models_dict['GLM'] = glm_grid.best_estimator_

    print("\n[GLM 分类报告]")
    print(classification_report(y_test, glm_pred, zero_division=0))

    return results_dict, models_dict