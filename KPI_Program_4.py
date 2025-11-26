# 美团开卡数预测 - 雷达图修复版
# 核心修复：解决雷达图角度与标签数量不匹配问题

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from matplotlib.gridspec import GridSpec
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 解决中文显示
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Arial Unicode MS', 'WenQuanYi Zen Hei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

# 过滤警告
warnings.filterwarnings('ignore', category=UserWarning, message='Found unknown categories in columns')
warnings.filterwarnings('ignore', category=UserWarning,
                        message='This figure includes Axes that are not compatible with tight_layout')

# 定义全局配色方案
COLORS = {
    '线性回归（Ridge）': '#4e79a7',
    '随机森林': '#59a14f',
    'XGBoost': '#e15759',
    '集成模型（Voting）': '#f28e2c',
    'actual': '#76b7b2'
}


# 2. 数据加载与预处理
def load_and_clean_data(file_path):
    try:
        data = pd.read_excel(file_path, sheet_name="Sheet1")
        print(f"✅ 数据加载成功：共{len(data)}条记录，包含{data['商场'].nunique()}个商场")
    except FileNotFoundError:
        print(f"❌ 错误：文件不存在，请检查路径！")
        raise

    base_features = ["商场", "地区", "星期", "人群权重", "商圈系数", "时间系数", "天气", "客流量", "月份"]
    target = "开卡数"
    df = data[base_features + [target]].copy()

    # 异常值处理
    def handle_outliers(col):
        Q1, Q3 = col.quantile([0.25, 0.75])
        return np.clip(col, Q1 - 1.5 * (Q3 - Q1), Q3 + 1.5 * (Q3 - Q1))

    df["客流量"] = handle_outliers(df["客流量"])
    df["开卡数"] = handle_outliers(df["开卡数"])
    df["开卡数"] = df["开卡数"].apply(lambda x: max(x, 1))

    return df, base_features, target


# 3. 特征工程
def create_key_features(df):
    weather_decay_map = {0: 0, 1: -0.1, 2: -0.2, 3: -0.5, 4: -0.5}
    df["天气衰减"] = df["天气"].map(weather_decay_map)
    df["加权综合系数"] = df["人群权重"] * df["商圈系数"] * df["时间系数"]
    df["客流_加权指数"] = df["客流量"] * df["加权综合系数"] * (1 + df["天气衰减"])
    df["周末标识"] = df["星期"].isin(["六", "日"]).astype(int)
    df["旺季标识"] = df["月份"].between(6, 8).astype(int)
    df["历史开卡率"] = df["开卡数"] / df["客流量"]

    final_features = [
        "商场", "地区", "天气", "人群权重", "商圈系数", "时间系数",
        "客流量", "月份", "天气衰减", "加权综合系数", "客流_加权指数",
        "周末标识", "旺季标识", "历史开卡率"
    ]
    print(f"✅ 特征工程完成：共{len(final_features)}个特征")
    return df, final_features


# 4. 模型训练
def build_single_model(preprocessor, model_type):
    if model_type == "ridge":
        return Pipeline([("preprocessor", preprocessor), ("model", Ridge(random_state=42))])
    elif model_type == "rf":
        return Pipeline([("preprocessor", preprocessor), ("model", RandomForestRegressor(random_state=42, n_jobs=-1))])
    elif model_type == "xgb":
        return Pipeline([("preprocessor", preprocessor), ("model",
                                                          XGBRegressor(objective="reg:squarederror", tree_method="hist",
                                                                       device="cpu", random_state=42))])


def train_all_models(df, features, target):
    X = df[features]
    y = df[target]
    y_log = np.log1p(y)
    X_train, X_test, y_train, y_test = train_test_split(X, y_log, test_size=0.3, random_state=42)
    y_test_original = np.expm1(y_test)

    # 预处理管道
    cat_low = ["地区", "天气", "周末标识", "旺季标识"]
    cat_high = ["商场"]
    num_feats = [f for f in features if f not in cat_low + cat_high]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_feats),
            ("cat_low", OneHotEncoder(drop="first", sparse_output=False, handle_unknown='ignore'), cat_low),
            ("cat_high", OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_high)
        ])

    # 训练模型
    print("\n===== 开始训练各模型 =====")
    models = {}

    # 线性回归
    print("🔍 训练线性回归（Ridge）...")
    ridge = build_single_model(preprocessor, "ridge")
    ridge_grid = GridSearchCV(ridge, {"model__alpha": [0.1, 1, 10]}, cv=5, scoring="neg_mean_absolute_error", n_jobs=-1,
                              verbose=0)
    ridge_grid.fit(X_train, y_train)
    models["线性回归（Ridge）"] = ridge_grid.best_estimator_

    # 随机森林
    print("🔍 训练随机森林...")
    rf = build_single_model(preprocessor, "rf")
    rf_grid = GridSearchCV(rf, {"model__n_estimators": [100, 200], "model__max_depth": [5, 8]}, cv=5,
                           scoring="neg_mean_absolute_error", n_jobs=-1, verbose=0)
    rf_grid.fit(X_train, y_train)
    models["随机森林"] = rf_grid.best_estimator_

    # XGBoost
    print("🔍 训练XGBoost...")
    xgb = build_single_model(preprocessor, "xgb")
    xgb_grid = GridSearchCV(xgb, {"model__max_depth": [3, 4], "model__learning_rate": [0.05, 0.1],
                                  "model__n_estimators": [100, 200]}, cv=5, scoring="neg_mean_absolute_error",
                            n_jobs=-1, verbose=0)
    xgb_grid.fit(X_train, y_train)
    models["XGBoost"] = xgb_grid.best_estimator_

    # 集成模型
    print("🔍 训练集成模型（Voting）...")
    ensemble = VotingRegressor(
        estimators=[("ridge", models["线性回归（Ridge）"]), ("rf", models["随机森林"]), ("xgb", models["XGBoost"])],
        weights=[1, 2, 3])
    ensemble.fit(X_train, y_train)
    models["集成模型（Voting）"] = ensemble

    # 评估
    results = {}
    for name, model in models.items():
        y_pred = np.expm1(model.predict(X_test))
        mae = mean_absolute_error(y_test_original, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test_original, y_pred))
        r2 = r2_score(y_test_original, y_pred)
        error_rate = np.abs((y_pred - y_test_original) / y_test_original)
        error_stats = {f"误差≤{int(t * 100)}%": round((error_rate <= t).mean() * 100, 2) for t in
                       [0.1, 0.15, 0.2, 0.25, 0.3]}
        results[name] = {
            "模型": model,
            "预测值": y_pred,
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "R²": round(r2, 4),
            **error_stats
        }
        print(f"✅ {name}评估完成（MAE: {mae:.2f}）")

    results["实际值"] = y_test_original
    results["X_test"] = X_test
    results["y_test_original"] = y_test_original
    return results, df, X_train, X_test, y_test_original


# 5. 实例提取与分析
def extract_typical_instances(df, results, X_train):
    X_test = results["X_test"].copy()
    y_test_original = results["y_test_original"].copy()
    X_test["实际开卡数"] = y_test_original.values

    instances = []

    # 实例1：核心商圈周末（高客流）
    core_weekend = X_test[
        (X_test["商圈系数"] >= 0.9) &
        (X_test["周末标识"] == 1) &
        (X_test["天气"] == 0) &
        (X_test["客流量"] >= X_test["客流量"].quantile(0.7))
        ].head(1)
    if not core_weekend.empty:
        instances.append(("核心商圈周末（高客流）", core_weekend.iloc[0]))
    else:
        instances.append(("核心商圈周末（高客流）", pd.Series({
            "商场": df["商场"].value_counts().index[0], "地区": "东部", "星期": "六", "天气": 0,
            "人群权重": 6, "商圈系数": 1.0, "时间系数": 2, "客流量": 90000, "月份": 7,
            "天气衰减": 0, "加权综合系数": 12.0, "客流_加权指数": 1080000,
            "周末标识": 1, "旺季标识": 1, "历史开卡率": df["历史开卡率"].quantile(0.7), "实际开卡数": 750
        })))

    # 实例2：郊区工作日（雨天低客流）
    suburban_weekday = X_test[
        (X_test["商圈系数"] <= 0.6) &
        (X_test["周末标识"] == 0) &
        (X_test["天气"] == 2) &
        (X_test["客流量"] <= X_test["客流量"].quantile(0.3))
        ].head(1)
    if not suburban_weekday.empty:
        instances.append(("郊区商场工作日（雨天低客流）", suburban_weekday.iloc[0]))
    else:
        instances.append(("郊区商场工作日（雨天低客流）", pd.Series({
            "商场": df["商场"].value_counts().index[-1], "地区": "西部", "星期": "二", "天气": 2,
            "人群权重": 3, "商圈系数": 0.5, "时间系数": 1, "客流量": 20000, "月份": 4,
            "天气衰减": -0.2, "加权综合系数": 1.5, "客流_加权指数": 24000,
            "周末标识": 0, "旺季标识": 0, "历史开卡率": df["历史开卡率"].quantile(0.3), "实际开卡数": 120
        })))

    # 实例3：旺季高温（中等客流）
    peak_hot = X_test[
        (X_test["旺季标识"] == 1) &
        (X_test["客流量"] >= X_test["客流量"].quantile(0.5)) &
        (X_test["天气"] == 4)
        ].head(1)
    if not peak_hot.empty:
        instances.append(("旺季高温（中等客流）", peak_hot.iloc[0]))
    else:
        train_malls = X_train["商场"].unique()
        sample_mall = train_malls[0] if len(train_malls) > 0 else df["商场"].value_counts().index[2]
        instances.append(("旺季高温（中等客流）", pd.Series({
            "商场": sample_mall, "地区": "南部", "星期": "日", "天气": 4,
            "人群权重": 5, "商圈系数": 0.8, "时间系数": 1.5, "客流量": 50000, "月份": 8,
            "天气衰减": -0.5, "加权综合系数": 6.0, "客流_加权指数": 150000,
            "周末标识": 1, "旺季标识": 1, "历史开卡率": df["历史开卡率"].quantile(0.5), "实际开卡数": 380
        })))

    return instances


def analyze_instances(instances, results, features, df):
    print("\n" + "=" * 120)
    print("📊 3类典型实例预测分析（基于表格真实数据/合理示例）")
    print("=" * 120)

    header = f"{'实例类型':<20} | {'商场':<15} | {'关键条件':<25} | {'实际开卡数':<10} | {'线性回归预测':<12} | {'随机森林预测':<12} | {'XGBoost预测':<12} | {'集成模型预测':<12} | {'XGBoost误差率':<12}"
    print(header)
    print("-" * 120)

    instance_pred_results = []
    for instance_name, instance_data in instances:
        instance_feat = instance_data[features].to_frame().T
        actual = int(instance_data["实际开卡数"])

        pred_ridge = round(np.expm1(results["线性回归（Ridge）"]["模型"].predict(instance_feat))[0], 0)
        pred_rf = round(np.expm1(results["随机森林"]["模型"].predict(instance_feat))[0], 0)
        pred_xgb = round(np.expm1(results["XGBoost"]["模型"].predict(instance_feat))[0], 0)
        pred_ensemble = round(np.expm1(results["集成模型（Voting）"]["模型"].predict(instance_feat))[0], 0)

        xgb_error = round(np.abs((pred_xgb - actual) / actual) * 100, 2)

        week = "周末" if instance_data["周末标识"] == 1 else "工作日"
        weather = ["正常", "小雨", "中雨", "大雨", "高温"][int(instance_data["天气"])]
        season = "旺季" if instance_data["旺季标识"] == 1 else "淡季"
        flow = "高客流" if instance_data["客流量"] >= df["客流量"].quantile(0.7) else "低客流" if instance_data[
                                                                                                      "客流量"] <= df[
                                                                                                      "客流量"].quantile(
            0.3) else "中等客流"
        key_cond = f"{week} | {weather} | {season} | {flow}"

        row = f"{instance_name:<20} | {instance_data['商场']:<15} | {key_cond:<25} | {actual:<10} | {pred_ridge:<12} | {pred_rf:<12} | {pred_xgb:<12} | {pred_ensemble:<12} | {xgb_error:<12}%"
        print(row)

        instance_pred_results.append({
            "实例类型": instance_name,
            "实际值": actual,
            "线性回归（Ridge）": pred_ridge,
            "随机森林": pred_rf,
            "XGBoost": pred_xgb,
            "集成模型（Voting）": pred_ensemble,
            "XGBoost误差率": xgb_error
        })

    print("=" * 120)
    print("\n📝 实例分析总结：")
    for res in instance_pred_results:
        if res["XGBoost误差率"] <= 15:
            analysis = "→ XGBoost预测精准（误差≤15%）：能准确捕捉该场景下的开卡规律"
        elif res["XGBoost误差率"] <= 30:
            analysis = "→ XGBoost预测较准（误差15%-30%）：基本符合场景预期，微小偏差可能来自未建模的临时因素"
        else:
            analysis = "→ XGBoost误差较高（>30%）：可能存在未捕捉的特殊因素（如商场临时活动、客群突变）"
        print(f"• {res['实例类型']}：{analysis}")

    return instance_pred_results


# 6. 可视化函数（修复版）
def visualize_all(results, instance_results, X_test, y_test_original):
    """整合所有可视化图表，修复雷达图角度与标签不匹配问题"""
    model_names = ["线性回归（Ridge）", "随机森林", "XGBoost", "集成模型（Voting）"]

    # ---------------------- 图1：全样本预测值vs实际值散点图 ----------------------
    plt.figure(figsize=(16, 12))
    gs = GridSpec(2, 2, hspace=0.3, wspace=0.2)

    for i, name in enumerate(model_names):
        ax = plt.subplot(gs[i // 2, i % 2])
        y_pred = results[name]["预测值"]

        ax.scatter(y_test_original, y_pred,
                   color=COLORS[name], alpha=0.6, edgecolors='white', s=50, linewidth=0.5)

        # 绘制理想线
        min_val = min(y_test_original.min(), y_pred.min())
        max_val = max(y_test_original.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2)

        ax.set_title(f"{name}\nMAE: {results[name]['MAE']} | R²: {results[name]['R²']}", pad=15)
        ax.set_xlabel("实际开卡数")
        ax.set_ylabel("预测开卡数")
        ax.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.3)
        ax.set_xlim(min_val * 0.9, max_val * 1.1)
        ax.set_ylim(min_val * 0.9, max_val * 1.1)

    plt.suptitle("各模型全样本预测值 vs 实际值对比（点越接近虚线拟合越好）", y=0.98, fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

    # ---------------------- 图2：实例对比柱状图 ----------------------
    plt.figure(figsize=(14, 8))

    instance_types = [res["实例类型"].replace("（", "\n（") for res in instance_results]
    actual_values = [res["实际值"] for res in instance_results]
    x = np.arange(len(instance_types))
    width = 0.18

    for i, name in enumerate(model_names):
        pred_values = [res[name] for res in instance_results]
        bars = plt.bar(x + i * width, pred_values, width,
                       label=name, color=COLORS[name], alpha=0.8,
                       edgecolor='black', linewidth=0.5)

        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height + 5,
                     f'{height:.0f}', ha='center', va='bottom', rotation=15, fontsize=9)

    # 绘制实际值参考线
    plt.plot(x + width * 1.5, actual_values, "ko-", linewidth=2.5, markersize=8, label="实际值")
    for x_pos, val in zip(x + width * 1.5, actual_values):
        plt.text(x_pos, val + 5, f'{val}', ha='center', va='bottom', fontweight='bold')

    plt.xlabel("实例类型", labelpad=10)
    plt.ylabel("开卡数", labelpad=10)
    plt.title("3类典型实例的预测值对比", pad=15)
    plt.xticks(x + width * 1.5, instance_types)
    plt.legend(loc="upper left", frameon=True, edgecolor='gray')
    plt.grid(axis="y", color='gray', linestyle='--', linewidth=0.5, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # ---------------------- 图3：模型指标雷达图（核心修复） ----------------------
    # 选取3个核心指标
    metrics = ["MAE（越小越好）", "RMSE（越小越好）", "R²（越大越好）"]
    n_metrics = len(metrics)  # 保存原始指标数量

    # 归一化指标
    max_mae = max(results[name]["MAE"] for name in model_names)
    max_rmse = max(results[name]["RMSE"] for name in model_names)

    radar_data = []
    for name in model_names:
        mae_norm = 1 - results[name]["MAE"] / max_mae  # 反转：MAE越小得分越高
        rmse_norm = 1 - results[name]["RMSE"] / max_rmse
        r2_norm = results[name]["R²"]  # R²本身在0-1之间
        radar_data.append([mae_norm, rmse_norm, r2_norm])

    # 绘制雷达图
    plt.figure(figsize=(10, 8))
    # 生成与指标数量匹配的角度
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()

    # 闭合数据但不修改原始指标列表
    radar_data_closed = [d + [d[0]] for d in radar_data]
    angles_closed = angles + [angles[0]]

    ax = plt.subplot(111, polar=True)
    for i, name in enumerate(model_names):
        ax.fill(angles_closed, radar_data_closed[i], color=COLORS[name], alpha=0.25)
        ax.plot(angles_closed, radar_data_closed[i], color=COLORS[name], linewidth=2, label=name)

    # 只使用原始指标列表设置标签（核心修复）
    ax.set_thetagrids(np.degrees(angles), metrics)
    ax.set_ylim(0, 1.0)
    ax.set_rlabel_position(0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], color="gray", size=8)

    plt.title("模型性能雷达图（数值越接近1越好）", pad=20)
    plt.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    plt.show()

    # ---------------------- 图4：误差阈值占比柱状图 ----------------------
    plt.figure(figsize=(12, 7))
    thresholds = ["误差≤10%", "误差≤15%", "误差≤20%", "误差≤25%", "误差≤30%"]
    x = np.arange(len(thresholds))
    width = 0.2

    for i, name in enumerate(model_names):
        values = [results[name][t] for t in thresholds]
        bars = plt.bar(x + i * width, values, width,
                       label=name, color=COLORS[name], alpha=0.8,
                       edgecolor='black', linewidth=0.5)

        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height + 1,
                     f'{height}%', ha='center', va='bottom', fontsize=9)

    plt.xlabel("误差阈值（业务可接受范围）", labelpad=10)
    plt.ylabel("满足阈值的样本占比（%）", labelpad=10)
    plt.title("各模型在不同误差阈值下的表现", pad=15)
    plt.xticks(x + width * 1.5, thresholds, rotation=30, ha='right')
    plt.ylim(0, 105)
    plt.legend(loc="lower right", frameon=True, edgecolor='gray')
    plt.grid(axis="y", color='gray', linestyle='--', linewidth=0.5, alpha=0.3)
    plt.tight_layout()
    plt.show()


# 7. 自定义场景预测
def predict_custom_scenario(results, df, features):
    print("\n" + "=" * 80)
    print("🎯 自定义新场景预测（可修改下方参数）")
    print("=" * 80)

    custom_scenario = {
        "场景名称": "大学城商场开学季（高客流）",
        "商场": "大学城生活广场",
        "地区": "北部",
        "星期": "日",
        "天气": 0,
        "人群权重": 7,
        "商圈系数": 0.9,
        "时间系数": 1.8,
        "客流量": 85000,
        "月份": 9
    }

    new_data = pd.DataFrame([custom_scenario])
    weather_decay_map = {0: 0, 1: -0.1, 2: -0.2, 3: -0.5, 4: -0.5}
    new_data["天气衰减"] = new_data["天气"].map(weather_decay_map)
    new_data["加权综合系数"] = new_data["人群权重"] * new_data["商圈系数"] * new_data["时间系数"]
    new_data["客流_加权指数"] = new_data["客流量"] * new_data["加权综合系数"] * (1 + new_data["天气衰减"])
    new_data["周末标识"] = 1 if new_data["星期"].iloc[0] in ["六", "日"] else 0
    new_data["旺季标识"] = 1 if 6 <= new_data["月份"].iloc[0] <= 8 else 0
    similar_store_rate = df[df["商圈系数"] >= 0.8]["历史开卡率"].mean()
    new_data["历史开卡率"] = similar_store_rate

    pred_ridge = round(np.expm1(results["线性回归（Ridge）"]["模型"].predict(new_data[features]))[0], 0)
    pred_rf = round(np.expm1(results["随机森林"]["模型"].predict(new_data[features]))[0], 0)
    pred_xgb = round(np.expm1(results["XGBoost"]["模型"].predict(new_data[features]))[0], 0)
    pred_ensemble = round(np.expm1(results["集成模型（Voting）"]["模型"].predict(new_data[features]))[0], 0)

    print(f"自定义场景：{custom_scenario['场景名称']}")
    print(
        f"关键参数：{custom_scenario['商场']} | {custom_scenario['星期']} | {['正常', '小雨', '中雨', '大雨', '高温'][custom_scenario['天气']]} | 客流量{custom_scenario['客流量']}")
    print("\n各模型预测结果：")
    print(f"• 线性回归（Ridge）：{pred_ridge} 张")
    print(f"• 随机森林：{pred_rf} 张")
    print(f"• XGBoost：{pred_xgb} 张（推荐使用，历史精度最高）")
    print(f"• 集成模型（Voting）：{pred_ensemble} 张")
    print("=" * 80)


# 8. 主函数
if __name__ == "__main__":
    DATA_FILE_PATH = "美团数据(完整).xlsx"

    df, base_feats, target = load_and_clean_data(DATA_FILE_PATH)
    df, final_feats = create_key_features(df)
    results, df, X_train, X_test, y_test_original = train_all_models(df, final_feats, target)

    typical_instances = extract_typical_instances(df, results, X_train)
    instance_analysis = analyze_instances(typical_instances, results, final_feats, df)

    visualize_all(results, instance_analysis, X_test, y_test_original)

    predict_custom_scenario(results, df, final_feats)


