import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from flask import Flask, render_template, request, jsonify, send_file
import io
from openpyxl import Workbook

# ---------------------- 1. 原代码核心工具函数 ----------------------
warnings.filterwarnings('ignore')


def handle_outliers_grouped(col, group_col, df):
    """按商场分组处理异常值（原代码逻辑）"""

    def _clip_group(group):
        Q1 = group.quantile(0.25)
        Q3 = group.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        return group.clip(lower_bound, upper_bound)

    return df.groupby(group_col)[col].transform(_clip_group)


def load_and_clean_data(file_path):
    """数据加载与预处理（原代码逻辑）"""
    data = pd.read_excel(file_path, sheet_name="Sheet1")
    base_features = ["商场", "地区", "星期", "人群权重", "商圈系数", "时间系数", "天气", "客流量", "月份"]
    target = "开卡数"
    df = data[base_features + [target]].copy()

    # 保留原始值+处理异常值
    df["原始开卡数"] = df["开卡数"].copy()
    df["原始客流量"] = df["客流量"].copy()
    df["客流量"] = handle_outliers_grouped("客流量", "商场", df)
    df["开卡数"] = handle_outliers_grouped("开卡数", "商场", df)
    df["开卡数"] = df["开卡数"].apply(lambda x: max(x, 1))

    # 补充高客流样本（原代码逻辑）
    df["周末标识"] = df["星期"].isin(["六", "日"]).astype(int)
    high_flow_scenes = df[(df["客流量"] >= df["客流量"].quantile(0.8)) & (df["周末标识"] == 1)]
    if 10 <= len(high_flow_scenes) < 50:
        补充样本 = high_flow_scenes.sample(frac=0.5, random_state=42)
        df = pd.concat([df, 补充样本], ignore_index=True)
    df.drop("周末标识", axis=1, inplace=True)
    return df, base_features, target


def create_key_features(df):
    """特征工程（原代码逻辑）"""
    weather_decay_map = {0: 0, 1: -0.1, 2: -0.2, 3: -0.5, 4: -0.5}
    df["天气衰减"] = df["天气"].map(weather_decay_map)
    df["加权综合系数"] = df["人群权重"] * df["商圈系数"] * df["时间系数"]
    df["客流_加权指数"] = df["客流量"] * df["加权综合系数"] * (1 + df["天气衰减"])
    df["周末标识"] = df["星期"].isin(["六", "日"]).astype(int)
    df["旺季标识"] = df["月份"].between(6, 8).astype(int)
    df["历史开卡率"] = (df["开卡数"] + 1e-6) / (df["客流量"] + 1e-6)

    final_features = [
        "商场", "地区", "天气", "人群权重", "商圈系数", "时间系数",
        "客流量", "月份", "天气衰减", "加权综合系数", "客流_加权指数",
        "周末标识", "旺季标识", "历史开卡率"
    ]
    return df, final_features


def build_models(df, final_features, target):
    """训练三种核心模型（原代码参数网格）"""
    X = df[final_features]
    y = df[target]
    y_log = np.log1p(y)
    X_train, _, y_train, _ = train_test_split(X, y_log, test_size=0.3, random_state=42)

    # 预处理管道（分类特征+数值特征）
    cat_low = ["地区", "天气", "周末标识", "旺季标识"]
    cat_high = ["商场"]
    num_feats = [f for f in final_features if f not in cat_low + cat_high]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_feats),
            ("cat_low", OneHotEncoder(drop="first", sparse_output=False, handle_unknown='ignore'), cat_low),
            ("cat_high", OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_high)
        ])

    # 1. 随机森林
    rf = Pipeline([("preprocessor", preprocessor), ("model", RandomForestRegressor(random_state=42, n_jobs=-1))])
    rf_grid = GridSearchCV(
        rf, {"model__n_estimators": [200, 300, 400], "model__max_depth": [6, 8, 10]},
        cv=5, scoring="neg_mean_absolute_error", n_jobs=-1, verbose=0
    )
    rf_grid.fit(X_train, y_train)

    # 2. XGBoost
    xgb = Pipeline([("preprocessor", preprocessor), ("model",
                                                     XGBRegressor(objective="reg:squarederror", tree_method="hist",
                                                                  device="cpu", random_state=42))])
    xgb_grid = GridSearchCV(
        xgb,
        {"model__max_depth": [3, 4, 5], "model__learning_rate": [0.03, 0.05, 0.1], "model__n_estimators": [200, 300]},
        cv=5, scoring="neg_mean_absolute_error", n_jobs=-1, verbose=0
    )
    xgb_grid.fit(X_train, y_train)

    # 3. 集成模型（Voting）
    ensemble = VotingRegressor(
        estimators=[("rf", rf_grid.best_estimator_), ("xgb", xgb_grid.best_estimator_)],
        weights=[3, 4]  # 原代码权重：随机森林3，XGBoost4（移除Ridge以简化核心模型）
    )
    ensemble.fit(X_train, y_train)

    return {
        "随机森林": rf_grid.best_estimator_,
        "XGBoost": xgb_grid.best_estimator_,
        "集成模型": ensemble
    }, final_features


# ---------------------- 2. Flask应用初始化 ----------------------
app = Flask(__name__)

# 全局变量：加载数据+训练模型（启动时执行一次）
DATA_FILE = "E:\Programming Project\Python Project\Meituan Project\美团数据(完整).xlsx"
df_train, _, target = load_and_clean_data(DATA_FILE)
df_train, final_features = create_key_features(df_train)
models, model_features = build_models(df_train, final_features, target)

# 变量映射表（前端下拉→后端数值）
商圈系数映射 = {"S": 2, "A": 1.5, "B": 1.2, "C": 1}
时间系数映射 = {"双休假日": 1.1, "特色双休": 1.2, "法定节假日": 1.5}
天气映射 = {"正常": 0, "小雨": 1, "中雨": 2, "大雨": 3, "高温": 4}


# ---------------------- 3. 路由与接口 ----------------------
@app.route('/')
def index():
    """首页：单条+批量预测界面"""
    return render_template("local_web_page_1.html")


@app.route('/predict_single', methods=['POST'])
def predict_single():
    """单条预测接口"""
    # 1. 获取前端输入
    data = request.json
    商场 = data["商场"]
    地区 = data["地区"]
    星期 = data["星期"]
    人群权重 = float(data["人群权重"])
    商圈等级 = data["商圈等级"]
    时间类型 = data["时间类型"]
    天气 = data["天气"]
    客流量 = float(data["客流量"])
    月份 = int(data["月份"])

    # 2. 变量转换（映射为数值）
    商圈系数 = 商圈系数映射[商圈等级]
    时间系数 = 时间系数映射[时间类型]
    天气代码 = 天气映射[天气]

    # 3. 特征工程（与原代码一致）
    weather_decay = 天气映射[天气]  # 天气衰减系数与天气代码一致
    加权综合系数 = 人群权重 * 商圈系数 * 时间系数
    客流_加权指数 = 客流量 * 加权综合系数 * (1 + weather_decay)
    周末标识 = 1 if 星期 in ["六", "日"] else 0
    旺季标识 = 1 if 6 <= 月份 <= 8 else 0
    # 历史开卡率：用相似商圈的平均开卡率（参考原代码custom场景逻辑）
    similar_rate = df_train[df_train["商圈系数"] == 商圈系数]["历史开卡率"].mean()

    # 4. 构造特征数据框
    input_data = pd.DataFrame([{
        "商场": 商场, "地区": 地区, "天气": 天气代码, "人群权重": 人群权重,
        "商圈系数": 商圈系数, "时间系数": 时间系数, "客流量": 客流量, "月份": 月份,
        "天气衰减": weather_decay, "加权综合系数": 加权综合系数, "客流_加权指数": 客流_加权指数,
        "周末标识": 周末标识, "旺季标识": 旺季标识, "历史开卡率": similar_rate
    }])

    # 5. 模型预测（对数还原）
    predictions = {}
    for model_name, model in models.items():
        y_pred_log = model.predict(input_data[model_features])
        y_pred = round(np.expm1(y_pred_log)[0], 0)
        predictions[model_name] = int(y_pred)

    # 6. 计算误差率参考（基于原代码误差统计逻辑）
    # 注：单条无实际值，用相似场景的平均误差率参考
    similar_scene = df_train[
        (df_train["商圈系数"] == 商圈系数) &
        (df_train["周末标识"] == 周末标识)
        ]
    if not similar_scene.empty:
        similar_actual = similar_scene["开卡数"].mean()
        similar_pred = predictions["XGBoost"]  # 用XGBoost参考
        error_rate = round(np.abs((similar_pred - similar_actual) / similar_actual) * 100, 2)
    else:
        error_rate = "无相似场景参考"

    return jsonify({
        "success": True,
        "predictions": predictions,
        "error_rate_reference": f"{error_rate}%" if isinstance(error_rate, float) else error_rate,
        "input_info": f"{商场}（{星期} | {天气} | 客流量{int(客流量)}）"
    })


@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """批量预测接口（上传Excel）"""
    # 1. 读取上传文件
    file = request.files['file']
    if not file.filename.endswith(('.xlsx', '.xls')):
        return jsonify({"success": False, "msg": "请上传Excel文件（.xlsx/.xls）"})

    df_batch = pd.read_excel(file, sheet_name="Sheet1")
    required_cols = ["商场", "地区", "星期", "人群权重", "商圈系数", "时间系数", "天气", "客流量", "月份"]
    if not all(col in df_batch.columns for col in required_cols):
        return jsonify({"success": False, "msg": f"Excel需包含列：{', '.join(required_cols)}"})

    # 2. 数据预处理（与原代码一致）
    df_batch["客流量"] = handle_outliers_grouped("客流量", "商场", df_batch)
    df_batch["开卡数"] = df_batch.get("开卡数", np.ones(len(df_batch)))  # 无开卡数时用1避免计算错误
    df_batch["开卡数"] = handle_outliers_grouped("开卡数", "商场", df_batch)
    df_batch["开卡数"] = df_batch["开卡数"].apply(lambda x: max(x, 1))

    # 3. 特征工程
    df_batch, _ = create_key_features(df_batch)

    # 4. 批量预测
    batch_results = []
    for idx, row in df_batch.iterrows():
        input_feat = row[model_features].to_frame().T
        pred_rf = int(round(np.expm1(models["随机森林"].predict(input_feat))[0], 0))
        pred_xgb = int(round(np.expm1(models["XGBoost"].predict(input_feat))[0], 0))
        pred_ensemble = int(round(np.expm1(models["集成模型"].predict(input_feat))[0], 0))

        batch_results.append({
            "序号": idx + 1,
            "商场名称": row["商场"],
            "星期": row["星期"],
            "随机森林预测开卡数": pred_rf,
            "XGBoost预测开卡数": pred_xgb,
            "集成模型预测开卡数": pred_ensemble
        })

    # 5. 生成结果Excel
    result_df = pd.DataFrame(batch_results)
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        result_df.to_excel(writer, sheet_name="批量预测结果", index=False)
    output.seek(0)

    # 6. 返回文件下载
    return send_file(
        output,
        as_attachment=True,
        download_name="美团商场开卡数批量预测结果.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


if __name__ == "__main__":
    # 本地启动（debug=False用于生产环境，True用于开发调试）
    app.run(debug=True, host="0.0.0.0", port=5000)