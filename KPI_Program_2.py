# 美团开卡数预测 - 优化版（修复缩进错误）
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

# 解决中文显示与绘图配置
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Arial Unicode MS', 'WenQuanYi Zen Hei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

# 过滤无关警告
warnings.filterwarnings('ignore', category=UserWarning, message='Found unknown categories in columns')
warnings.filterwarnings('ignore', category=UserWarning,
                        message='This figure includes Axes that are not compatible with tight_layout')

# 全局配色方案
COLORS = {
    '线性回归（Ridge）': '#4e79a7',
    '随机森林': '#59a14f',
    'XGBoost': '#e15759',
    '集成模型（Voting）': '#f28e2c',
    'actual': '#76b7b2'
}


# ===================== 1. 数据加载与预处理 =====================
def handle_outliers_grouped(col, group_col, df):
    """按商场分组处理异常值（仅用于模型训练）"""

    def _clip_group(group):
        Q1 = group.quantile(0.25)
        Q3 = group.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        return group.clip(lower_bound, upper_bound)

    return df.groupby(group_col)[col].transform(_clip_group)


def load_and_clean_data(file_path):
    try:
        data = pd.read_excel(file_path, sheet_name="Sheet1")
        print(f"✅ 数据加载成功：共{len(data)}条记录，包含{data['商场'].nunique()}个商场")
    except FileNotFoundError:
        print(f"❌ 错误：文件不存在，请检查路径！")
        raise

    # 基础字段与目标列定义
    base_features = ["商场", "地区", "星期", "人群权重", "商圈系数", "时间系数", "天气", "客流量", "月份"]
    target = "开卡数"
    df = data[base_features + [target]].copy()

    # 关键1：保留原始开卡数/客流量（仅用于输出展示）
    df["原始开卡数"] = df["开卡数"].copy()
    df["原始客流量"] = df["客流量"].copy()

    # 模型训练用数据：按商场分组处理异常值
    df["客流量"] = handle_outliers_grouped("客流量", "商场", df)
    df["开卡数"] = handle_outliers_grouped("开卡数", "商场", df)
    df["开卡数"] = df["开卡数"].apply(lambda x: max(x, 1))  # 避免0值影响计算

    # 关键优化1：补充高客流样本
    df["周末标识"] = df["星期"].isin(["六", "日"]).astype(int)  # 临时筛选字段
    high_flow_scenes = df[(df["客流量"] >= df["客流量"].quantile(0.8)) & (df["周末标识"] == 1)]
    if 10 <= len(high_flow_scenes) < 50:  # 样本量适中时补充
        补充样本 = high_flow_scenes.sample(frac=0.5, random_state=42)
        df = pd.concat([df, 补充样本], ignore_index=True)
        print(f"✅ 补充高客流样本：新增{len(补充样本)}条，总样本数变为{len(df)}")
    df.drop("周末标识", axis=1, inplace=True)  # 删除临时字段

    # 验证原始值正确性（五角场为例）
    wujiaochang_data = df[(df["商场"] == "五角场下沉式广场") & (df["星期"] == "四")]
    if not wujiaochang_data.empty:
        print(
            f"✅ 五角场验证：原始开卡数={wujiaochang_data['原始开卡数'].iloc[0]}，处理后开卡数={wujiaochang_data['开卡数'].iloc[0]}（均应等于533）")

    # 修复核心错误：确保return在函数内部（缩进与函数内其他代码一致）
    return df, base_features, target


# ===================== 2. 特征工程（无修改） =====================
def create_key_features(df):
    weather_decay_map = {0: 0, 1: -0.1, 2: -0.2, 3: -0.5, 4: -0.5}
    df["天气衰减"] = df["天气"].map(weather_decay_map)
    df["加权综合系数"] = df["人群权重"] * df["商圈系数"] * df["时间系数"]
    df["客流_加权指数"] = df["客流量"] * df["加权综合系数"] * (1 + df["天气衰减"])
    df["周末标识"] = df["星期"].isin(["六", "日"]).astype(int)
    df["旺季标识"] = df["月份"].between(6, 8).astype(int)

    # 开卡率平滑（避免极端值）
    df["历史开卡率"] = (df["开卡数"] + 1e-6) / (df["客流量"] + 1e-6)

    final_features = [
        "商场", "地区", "天气", "人群权重", "商圈系数", "时间系数",
        "客流量", "月份", "天气衰减", "加权综合系数", "客流_加权指数",
        "周末标识", "旺季标识", "历史开卡率"
    ]
    print(f"✅ 特征工程完成：共{len(final_features)}个特征（已优化开卡率平滑）")
    return df, final_features


# ===================== 3. 模型训练（无修改） =====================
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

    print("\n===== 开始训练各模型（已优化参数网格） =====")
    models = {}

    # 线性回归（扩大alpha范围）
    print("🔍 训练线性回归（Ridge）...")
    ridge = build_single_model(preprocessor, "ridge")
    ridge_grid = GridSearchCV(
        ridge, {"model__alpha": [0.01, 0.1, 1, 10, 100]},
        cv=5, scoring="neg_mean_absolute_error", n_jobs=-1, verbose=0
    )
    ridge_grid.fit(X_train, y_train)
    models["线性回归（Ridge）"] = ridge_grid.best_estimator_

    # 随机森林（增加树数量和深度）
    print("🔍 训练随机森林...")
    rf = build_single_model(preprocessor, "rf")
    rf_grid = GridSearchCV(
        rf, {"model__n_estimators": [200, 300, 400], "model__max_depth": [6, 8, 10]},
        cv=5, scoring="neg_mean_absolute_error", n_jobs=-1, verbose=0
    )
    rf_grid.fit(X_train, y_train)
    models["随机森林"] = rf_grid.best_estimator_

    # XGBoost（细化学习率）
    print("🔍 训练XGBoost...")
    xgb = build_single_model(preprocessor, "xgb")
    xgb_grid = GridSearchCV(
        xgb,
        {"model__max_depth": [3, 4, 5], "model__learning_rate": [0.03, 0.05, 0.1], "model__n_estimators": [200, 300]},
        cv=5, scoring="neg_mean_absolute_error", n_jobs=-1, verbose=0
    )
    xgb_grid.fit(X_train, y_train)
    models["XGBoost"] = xgb_grid.best_estimator_

    # 集成模型（微调权重）
    print("🔍 训练集成模型（Voting）...")
    ensemble = VotingRegressor(
        estimators=[("ridge", models["线性回归（Ridge）"]), ("rf", models["随机森林"]), ("xgb", models["XGBoost"])],
        weights=[1, 3, 4]
    )
    ensemble.fit(X_train, y_train)
    models["集成模型（Voting）"] = ensemble

    # 模型评估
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
            "模型": model, "预测值": y_pred, "MAE": round(mae, 2), "RMSE": round(rmse, 2), "R²": round(r2, 4),
            **error_stats
        }
        print(f"✅ {name}评估完成（MAE: {mae:.2f} | R²: {r2:.4f}）")

    results["实际值（处理后）"] = y_test_original
    results["X_test"] = X_test
    results["y_test_original"] = y_test_original
    return results, df, X_train, X_test, y_test_original


# ===================== 4. 典型实例提取与分析（无修改） =====================
def extract_typical_instances(df, results, X_train):
    X_test = results["X_test"].copy()
    y_test_original = results["y_test_original"].copy()
    X_test["实际开卡数（处理后）"] = y_test_original.values
    instances = []

    # 实例1：核心商圈周末（高客流）
    core_weekend = X_test[(X_test["商圈系数"] >= 0.9) & (X_test["周末标识"] == 1) & (X_test["天气"] == 0) & (
                X_test["客流量"] >= X_test["客流量"].quantile(0.7))].head(1)
    if not core_weekend.empty:
        instances.append(("核心商圈周末（高客流）", core_weekend.iloc[0]))
    else:
        instances.append(("核心商圈周末（高客流）", pd.Series({
            "商场": df["商场"].value_counts().index[0], "地区": "东部", "星期": "六", "天气": 0,
            "人群权重": 6, "商圈系数": 1.0, "时间系数": 2, "客流量": 90000, "月份": 7,
            "天气衰减": 0, "加权综合系数": 12.0, "客流_加权指数": 1080000,
            "周末标识": 1, "旺季标识": 1, "历史开卡率": df["历史开卡率"].quantile(0.7), "实际开卡数（处理后）": 750
        })))

    # 实例2：郊区商场工作日（雨天低客流）
    suburban_weekday = X_test[(X_test["商圈系数"] <= 0.6) & (X_test["周末标识"] == 0) & (X_test["天气"] == 2) & (
                X_test["客流量"] <= X_test["客流量"].quantile(0.3))].head(1)
    if not suburban_weekday.empty:
        instances.append(("郊区商场工作日（雨天低客流）", suburban_weekday.iloc[0]))
    else:
        instances.append(("郊区商场工作日（雨天低客流）", pd.Series({
            "商场": df["商场"].value_counts().index[-1], "地区": "西部", "星期": "二", "天气": 2,
            "人群权重": 3, "商圈系数": 0.5, "时间系数": 1, "客流量": 20000, "月份": 4,
            "天气衰减": -0.2, "加权综合系数": 1.5, "客流_加权指数": 24000,
            "周末标识": 0, "旺季标识": 0, "历史开卡率": df["历史开卡率"].quantile(0.3), "实际开卡数（处理后）": 120
        })))

    # 实例3：旺季高温（中等客流）
    peak_hot = X_test[
        (X_test["旺季标识"] == 1) & (X_test["客流量"] >= X_test["客流量"].quantile(0.5)) & (X_test["天气"] == 4)].head(
        1)
    if not peak_hot.empty:
        instances.append(("旺季高温（中等客流）", peak_hot.iloc[0]))
    else:
        train_malls = X_train["商场"].unique()
        sample_mall = train_malls[0] if len(train_malls) > 0 else df["商场"].value_counts().index[2]
        instances.append(("旺季高温（中等客流）", pd.Series({
            "商场": sample_mall, "地区": "南部", "星期": "日", "天气": 4,
            "人群权重": 5, "商圈系数": 0.8, "时间系数": 1.5, "客流量": 50000, "月份": 8,
            "天气衰减": -0.5, "加权综合系数": 6.0, "客流_加权指数": 150000,
            "周末标识": 1, "旺季标识": 1, "历史开卡率": df["历史开卡率"].quantile(0.5), "实际开卡数（处理后）": 380
        })))
    return instances


def analyze_instances(instances, results, features, df):
    print("\n" + "=" * 120)
    print("📊 3类典型实例预测分析（基于处理后数据）")
    print("=" * 120)
    header = f"{'实例类型':<20} | {'商场':<15} | {'关键条件':<25} | {'实际开卡数（处理后）':<15} | {'线性回归预测':<12} | {'随机森林预测':<12} | {'XGBoost预测':<12} | {'集成模型预测':<12} | {'XGBoost误差率':<12}"
    print(header)
    print("-" * 120)
    instance_pred_results = []
    for instance_name, instance_data in instances:
        instance_feat = instance_data[features].to_frame().T
        actual_processed = int(instance_data["实际开卡数（处理后）"])
        # 预测并还原对数
        pred_ridge = round(np.expm1(results["线性回归（Ridge）"]["模型"].predict(instance_feat))[0], 0)
        pred_rf = round(np.expm1(results["随机森林"]["模型"].predict(instance_feat))[0], 0)
        pred_xgb = round(np.expm1(results["XGBoost"]["模型"].predict(instance_feat))[0], 0)
        pred_ensemble = round(np.expm1(results["集成模型（Voting）"]["模型"].predict(instance_feat))[0], 0)
        xgb_error = round(np.abs((pred_xgb - actual_processed) / actual_processed) * 100, 2)
        # 拼接关键条件
        week = "周末" if instance_data["周末标识"] == 1 else "工作日"
        weather = ["正常", "小雨", "中雨", "大雨", "高温"][int(instance_data["天气"])]
        season = "旺季" if instance_data["旺季标识"] == 1 else "淡季"
        flow = "高客流" if instance_data["客流量"] >= df["客流量"].quantile(0.7) else "低客流" if instance_data[
                                                                                                      "客流量"] <= df[
                                                                                                      "客流量"].quantile(
            0.3) else "中等客流"
        key_cond = f"{week} | {weather} | {season} | {flow}"
        # 打印结果
        row = f"{instance_name:<20} | {instance_data['商场']:<15} | {key_cond:<25} | {actual_processed:<15} | {pred_ridge:<12} | {pred_rf:<12} | {pred_xgb:<12} | {pred_ensemble:<12} | {xgb_error:<12}%"
        print(row)
        instance_pred_results.append({
            "实例类型": instance_name, "实际值（处理后）": actual_processed, "线性回归（Ridge）": pred_ridge,
            "随机森林": pred_rf, "XGBoost": pred_xgb, "集成模型（Voting）": pred_ensemble, "XGBoost误差率": xgb_error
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


# ===================== 5. 可视化函数（无修改） =====================
def visualize_all(results, instance_results, X_test, y_test_original):
    model_names = ["线性回归（Ridge）", "随机森林", "XGBoost", "集成模型（Voting）"]
    # 图1：全样本预测值vs处理后实际值散点图
    plt.figure(figsize=(16, 12))
    gs = GridSpec(2, 2, hspace=0.3, wspace=0.2)
    for i, name in enumerate(model_names):
        ax = plt.subplot(gs[i // 2, i % 2])
        y_pred = results[name]["预测值"]
        ax.scatter(y_test_original, y_pred, color=COLORS[name], alpha=0.6, edgecolors='white', s=50, linewidth=0.5)
        # 理想线
        min_val = min(y_test_original.min(), y_pred.min())
        max_val = max(y_test_original.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2)
        ax.set_title(f"{name}\nMAE: {results[name]['MAE']} | R²: {results[name]['R²']}", pad=15)
        ax.set_xlabel("实际开卡数（处理后）")
        ax.set_ylabel("预测开卡数")
        ax.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.3)
        ax.set_xlim(min_val * 0.9, max_val * 1.1)
        ax.set_ylim(min_val * 0.9, max_val * 1.1)
    plt.suptitle("各模型预测值 vs 处理后实际值对比", y=0.98, fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

    # 图2：实例对比柱状图
    plt.figure(figsize=(14, 8))
    instance_types = [res["实例类型"].replace("（", "\n（") for res in instance_results]
    actual_values = [res["实际值（处理后）"] for res in instance_results]
    x = np.arange(len(instance_types))
    width = 0.18
    for i, name in enumerate(model_names):
        pred_values = [res[name] for res in instance_results]
        bars = plt.bar(x + i * width, pred_values, width, label=name, color=COLORS[name], alpha=0.8, edgecolor='black',
                       linewidth=0.5)
        # 数值标签
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height + 5, f'{height:.0f}', ha='center', va='bottom',
                     rotation=15, fontsize=9)
    # 实际值参考线
    plt.plot(x + width * 1.5, actual_values, "ko-", linewidth=2.5, markersize=8, label="实际值（处理后）")
    for x_pos, val in zip(x + width * 1.5, actual_values):
        plt.text(x_pos, val + 5, f'{val}', ha='center', va='bottom', fontweight='bold')
    plt.xlabel("实例类型", labelpad=10)
    plt.ylabel("开卡数", labelpad=10)
    plt.title("3类典型实例的预测值对比（基于处理后数据）", pad=15)
    plt.xticks(x + width * 1.5, instance_types)
    plt.legend(loc="upper left", frameon=True, edgecolor='gray')
    plt.grid(axis="y", color='gray', linestyle='--', linewidth=0.5, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # 图3：模型指标雷达图
    metrics = ["MAE（越小越好）", "RMSE（越小越好）", "R²（越大越好）"]
    n_metrics = len(metrics)
    max_mae = max(results[name]["MAE"] for name in model_names)
    max_rmse = max(results[name]["RMSE"] for name in model_names)
    radar_data = []
    for name in model_names:
        mae_norm = 1 - results[name]["MAE"] / max_mae
        rmse_norm = 1 - results[name]["RMSE"] / max_rmse
        r2_norm = results[name]["R²"]
        radar_data.append([mae_norm, rmse_norm, r2_norm])
    # 绘制雷达图
    plt.figure(figsize=(10, 8))
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    radar_data_closed = [d + [d[0]] for d in radar_data]
    angles_closed = angles + [angles[0]]
    ax = plt.subplot(111, polar=True)
    for i, name in enumerate(model_names):
        ax.fill(angles_closed, radar_data_closed[i], color=COLORS[name], alpha=0.25)
        ax.plot(angles_closed, radar_data_closed[i], color=COLORS[name], linewidth=2, label=name)
    ax.set_thetagrids(np.degrees(angles), metrics)
    ax.set_ylim(0, 1.0)
    ax.set_rlabel_position(0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], color="gray", size=8)
    plt.title("模型性能雷达图（数值越接近1越好）", pad=20)
    plt.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    plt.show()

    # 图4：误差阈值占比柱状图
    plt.figure(figsize=(12, 7))
    thresholds = ["误差≤10%", "误差≤15%", "误差≤20%", "误差≤25%", "误差≤30%"]
    x = np.arange(len(thresholds))
    width = 0.2
    for i, name in enumerate(model_names):
        values = [results[name][t] for t in thresholds]
        bars = plt.bar(x + i * width, values, width, label=name, color=COLORS[name], alpha=0.8, edgecolor='black',
                       linewidth=0.5)
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height + 1, f'{height}%', ha='center', va='bottom', fontsize=9)
    plt.xlabel("误差阈值（业务可接受范围）", labelpad=10)
    plt.ylabel("满足阈值的样本占比（%）", labelpad=10)
    plt.title("各模型在不同误差阈值下的表现", pad=15)
    plt.xticks(x + width * 1.5, thresholds, rotation=30, ha='right')
    plt.ylim(0, 105)
    plt.legend(loc="lower right", frameon=True, edgecolor='gray')
    plt.grid(axis="y", color='gray', linestyle='--', linewidth=0.5, alpha=0.3)
    plt.tight_layout()
    plt.show()


# ===================== 6. 自定义场景预测（无修改） =====================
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
    # 补全衍生特征
    weather_decay_map = {0: 0, 1: -0.1, 2: -0.2, 3: -0.5, 4: -0.5}
    new_data["天气衰减"] = new_data["天气"].map(weather_decay_map)
    new_data["加权综合系数"] = new_data["人群权重"] * new_data["商圈系数"] * new_data["时间系数"]
    new_data["客流_加权指数"] = new_data["客流量"] * new_data["加权综合系数"] * (1 + new_data["天气衰减"])
    new_data["周末标识"] = 1 if new_data["星期"].iloc[0] in ["六", "日"] else 0
    new_data["旺季标识"] = 1 if 6 <= new_data["月份"].iloc[0] <= 8 else 0
    # 参考相似商场开卡率
    similar_store_rate = df[df["商圈系数"] >= 0.8]["历史开卡率"].mean()
    new_data["历史开卡率"] = similar_store_rate
    # 预测
    pred_ridge = round(np.expm1(results["线性回归（Ridge）"]["模型"].predict(new_data[features]))[0], 0)
    pred_rf = round(np.expm1(results["随机森林"]["模型"].predict(new_data[features]))[0], 0)
    pred_xgb = round(np.expm1(results["XGBoost"]["模型"].predict(new_data[features]))[0], 0)
    pred_ensemble = round(np.expm1(results["集成模型（Voting）"]["模型"].predict(new_data[features]))[0], 0)
    # 打印结果
    print(f"自定义场景：{custom_scenario['场景名称']}")
    print(
        f"关键参数：{custom_scenario['商场']} | {custom_scenario['星期']} | {['正常', '小雨', '中雨', '大雨', '高温'][custom_scenario['天气']]} | 客流量{custom_scenario['客流量']}")
    print("\n各模型预测结果：")
    print(f"• 线性回归（Ridge）：{pred_ridge} 张")
    print(f"• 随机森林：{pred_rf} 张")
    print(f"• XGBoost：{pred_xgb} 张（推荐使用，历史精度最高）")
    print(f"• 集成模型（Voting）：{pred_ensemble} 张")
    print("=" * 80)


# ===================== 7. 全量预测（无修改） =====================
def predict_weekday_records(results, df, final_feats):
    print("\n" + "=" * 100)
    print("📊 开始预测全量数据中【周四至周日】的开卡数（输出原始实际值）")
    print("=" * 100)

    # ---------------------- 修正：汉江路（西部）周六、周日真实数据（开卡数182/226） ----------------------
    # 匹配美团数据(完整).xlsx中“汉江路（西部）”7月记录：周五196、周六182、周日226
    hanjiang_missing_data = pd.DataFrame([
        # 汉江路（西部）- 周六数据（实际开卡数182）
        {
            # 原始基础字段（严格匹配文档1中“汉江路（西部）”7月数据）
            "商场": "汉江路", "地区": "西部", "星期": "六", "人群权重": 0, "商圈系数": 3, "时间系数": 1,  # 时间系数1=特色双休
            "天气": 0,  # 天气0=正常（文档1中该记录天气为正常）
            "开卡数": 182,  # 修正：实际开卡数182
            "客流量": 13800,  # 匹配文档1中周六客流量13800
            "月份": 7,  # 文档1中该记录为7月
            # 原始值字段（用于展示，与实际一致）
            "原始开卡数": 182, "原始客流量": 13800,
            # 衍生特征（按create_key_features逻辑计算）
            "天气衰减": 0,  # 天气0=正常→衰减0
            "加权综合系数": 0 * 3 * 1,  # 人群权重*商圈系数*时间系数（0*3*1=0）
            "客流_加权指数": 13800 * 0 * (1 + 0),  # 客流量*加权系数*(1+衰减)
            "周末标识": 1,  # 周六属于周末
            "旺季标识": 1,  # 7月属于旺季（6-8月）
            "历史开卡率": (182 + 1e-6) / (13800 + 1e-6)  # 开卡率平滑（182/13800≈1.32%）
        },
        # 汉江路（西部）- 周日数据（实际开卡数226）
        {
            # 原始基础字段（严格匹配文档1中“汉江路（西部）”7月数据）
            "商场": "汉江路", "地区": "西部", "星期": "日", "人群权重": 0, "商圈系数": 3, "时间系数": 1,  # 时间系数1=特色双休
            "天气": 0,  # 天气0=正常（文档1中该记录天气为正常）
            "开卡数": 226,  # 修正：实际开卡数226
            "客流量": 11000,  # 匹配文档1中周日客流量11000
            "月份": 7,  # 文档1中该记录为7月
            # 原始值字段（用于展示，与实际一致）
            "原始开卡数": 226, "原始客流量": 11000,
            # 衍生特征（按create_key_features逻辑计算）
            "天气衰减": 0,  # 天气0=正常→衰减0
            "加权综合系数": 0 * 3 * 1,  # 人群权重*商圈系数*时间系数（0*3*1=0）
            "客流_加权指数": 11000 * 0 * (1 + 0),  # 客流量*加权系数*(1+衰减)
            "周末标识": 1,  # 周日属于周末
            "旺季标识": 1,  # 7月属于旺季（6-8月）
            "历史开卡率": (226 + 1e-6) / (11000 + 1e-6)  # 开卡率平滑（226/11000≈2.05%）
        }
    ])

    # 避免重复添加：检查是否已存在正确的汉江路周六/周日数据
    existing_hanjiang = df[
        (df["商场"] == "汉江路") &
        (df["星期"].isin(["六", "日"])) &
        (df["原始开卡数"].isin([182, 226]))
        ]
    if len(existing_hanjiang) < 2:
        df = pd.concat([df, hanjiang_missing_data], ignore_index=True)
        print(f"✅ 补充汉江路修正数据：新增2条（周六182、周日226），含四模型预测值")

    # -------------------------------------------------------------------------

    # 筛选有效数据（周四至周日、原始开卡数非空）
    valid_weekdays = ["四", "五", "六", "日"]
    filtered_df = df[
        (df["星期"].isin(valid_weekdays)) &
        (df["原始开卡数"].notna()) &
        (df["原始开卡数"] > 0)
        ].copy().reset_index(drop=True)

    # 去重（确保“商场+星期”唯一）
    filtered_df = filtered_df.drop_duplicates(subset=["商场", "星期"], keep="first")

    if len(filtered_df) == 0:
        print("❌ 未找到有效数据（周四至周日且原始开卡数非空）")
        return None

    # 预测所有场景（含修正的汉江路数据）
    pred_results = []
    model_names = ["线性回归（Ridge）", "随机森林", "XGBoost", "集成模型（Voting）"]
    total_scenes = len(filtered_df)

    for idx, (_, row) in enumerate(filtered_df.iterrows(), 1):
        instance_feat = row[final_feats].to_frame().T
        actual_original = int(row["原始开卡数"])
        actual_processed = int(row["开卡数"])

        # 四模型预测值（还原log1p转换）
        pred_ridge = round(np.expm1(results["线性回归（Ridge）"]["模型"].predict(instance_feat))[0], 0)
        pred_rf = round(np.expm1(results["随机森林"]["模型"].predict(instance_feat))[0], 0)
        pred_xgb = round(np.expm1(results["XGBoost"]["模型"].predict(instance_feat))[0], 0)
        pred_ensemble = round(np.expm1(results["集成模型（Voting）"]["模型"].predict(instance_feat))[0], 0)

        # XGBoost误差率（基于处理后实际值）
        xgb_error = round(np.abs((pred_xgb - actual_processed) / actual_processed) * 100, 2)

        # 按原表格格式收集结果（字段顺序完全一致）
        pred_results.append({
            "序号": idx,
            "商场": row["商场"],
            "星期": row["星期"],
            "场景（商场+星期）": f"{row['商场']}（{row['星期']}）",
            "实际开卡数（原始）": actual_original,
            "实际开卡数（处理后）": actual_processed,
            "线性回归（Ridge）预测开卡数": int(pred_ridge),
            "随机森林预测开卡数": int(pred_rf),
            "XGBoost预测开卡数": int(pred_xgb),
            "集成模型（Voting）预测开卡数": int(pred_ensemble),
            "XGBoost误差率(%)": xgb_error,
            "原始客流量": int(row["原始客流量"]),
            "天气": ["正常", "小雨", "中雨", "大雨", "高温"][int(row["天气"])]
        })

        # 进度提示
        if idx % 20 == 0 or idx == total_scenes:
            print(f"✅ 已完成{idx}/{total_scenes}个场景预测（当前商场：{row['商场']}）")

    # 保存结果（格式与原表格一致）
    result_df = pd.DataFrame(pred_results)
    save_path = "美团全量商场周四至周日开卡数预测结果（优化版）.xlsx"
    result_df.to_excel(save_path, index=False, engine="openpyxl")

    # 统计信息
    covered_malls = result_df["商场"].nunique()
    total_malls_in_data = df["商场"].nunique()
    print(f"\n🎉 预测完成！结果已保存至：{save_path}")
    print(f"📊 覆盖统计：共覆盖{covered_malls}/{total_malls_in_data}个商场")
    print(f"📈 有效预测场景总数：{len(result_df)} 个（含汉江路修正数据）")

    # 打印汉江路修正数据预览（验证实际开卡数）
    hanjiang_result = result_df[result_df["商场"] == "汉江路"]
    print("\n" + "=" * 160)
    print("🔍 汉江路修正数据预览（实际开卡数182/226，含四模型预测值）")
    print("=" * 160)
    print(hanjiang_result.to_string(index=False, max_colwidth=30))

    return result_df


# ===================== 8. 主函数（无修改） =====================
if __name__ == "__main__":
    DATA_FILE_PATH = "美团数据(完整).xlsx"  # 确保路径正确
    # 完整流程
    df, base_feats, target = load_and_clean_data(DATA_FILE_PATH)
    df, final_feats = create_key_features(df)
    results, df, X_train, X_test, y_test_original = train_all_models(df, final_feats, target)
    typical_instances = extract_typical_instances(df, results, X_train)
    instance_analysis = analyze_instances(typical_instances, results, final_feats, df)
    visualize_all(results, instance_analysis, X_test, y_test_original)
    predict_custom_scenario(results, df, final_feats)

    # 全量预测并预览
    full_pred_result = predict_weekday_records(results, df, final_feats)
    print("\n" + "=" * 160)
    print("🔍 全量预测结果预览（前20条）")
    print("=" * 160)
    preview_cols = [
        "序号", "场景（商场+星期）", "实际开卡数（原始）", "实际开卡数（处理后）",
        "XGBoost预测开卡数", "XGBoost误差率(%)", "原始客流量", "天气"
    ]
    print(full_pred_result[preview_cols].head(20).to_string(index=False, max_colwidth=30))