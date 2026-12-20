
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# =====================================
# 1. 設定檔案路徑
# =====================================

BASE = Path(__file__).resolve().parent

OUTPUT = BASE / "out_of_sample_results"
OUTPUT.mkdir(exist_ok=True)

# =====================================
# 2. 自動搜尋 CSV 檔案
# =====================================

def find_file(filename):

    files = list(BASE.rglob(filename))

    if not files:
        raise FileNotFoundError(
            f"找不到 {filename}，請確認檔案是否存在於專題資料夾中。"
        )

    if len(files) > 1:
        raise ValueError(
            f"找到多個同名檔案，請確認使用哪一份：{files}"
        )

    print("找到檔案：", files[0])

    return files[0]


sensitivity_path = find_file(
    "sensitivity_portfolio_values.csv"
)

try:
    original_path = find_file(
        "portfolio_values.csv"
    )

except FileNotFoundError:
    original_path = find_file(
        "portfolio_values(1).csv"
    )

# =====================================
# 3. 讀取歷史回測資料
# =====================================

sensitivity = pd.read_csv(
    sensitivity_path,
    parse_dates=["Date"],
    index_col="Date"
).sort_index()

original = pd.read_csv(
    original_path,
    parse_dates=["Date"],
    index_col="Date"
).sort_index()

# 檢查欄位名稱
print("\n敏感度分析欄位：")
print(sensitivity.columns.tolist())

print("\n原始策略欄位：")
print(original.columns.tolist())

# 確認必要欄位
models = ["M1", "M2", "M3", "M4", "M5"]

for model in models:
    if model not in sensitivity.columns:
        raise ValueError(
            f"敏感度分析資料缺少欄位：{model}"
        )

for model in ["A", "B", "C"]:
    if model not in original.columns:
        raise ValueError(
            f"原始回測資料缺少欄位：{model}"
        )

# 合併資料
data = sensitivity[models].join(
    original[["A", "B", "C"]],
    how="inner"
).dropna()

print("\n合併後資料筆數：", len(data))

# =====================================
# 4. 設定樣本內與樣本外期間
# =====================================

split_date = "2019-12-31"

# 樣本內：2008–2019
in_sample = data.loc[
    "2008-01-01":split_date
].copy()

# 樣本外：2020–2025
out_sample = data.loc[
    "2020-01-01":"2025-12-31"
].copy()

if len(in_sample) < 2 or len(out_sample) < 2:
    raise ValueError("樣本內或樣本外資料不足")

# 保留2019年底資產價值作為樣本外起點
out_sample = pd.concat([
    in_sample.tail(1),
    out_sample
])

print("\n樣本內期間：")
print(in_sample.index[0], "~", in_sample.index[-1])

print("\n樣本外期間（含基準日）：")
print(out_sample.index[0], "~", out_sample.index[-1])

# =====================================
# 5. 計算績效指標
# =====================================

def calculate_performance(values):

    returns = values.pct_change().dropna()

    # 累積報酬率
    total_return = (
        values.iloc[-1] / values.iloc[0] - 1
    )

    # 投資年數
    years = (
        values.index[-1] - values.index[0]
    ).days / 365.25

    # 年化報酬率
    cagr = (
        values.iloc[-1] / values.iloc[0]
    ) ** (1 / years) - 1

    # 年化波動率
    volatility = returns.std() * np.sqrt(252)

    # 夏普比率（無風險利率假設為0）
    sharpe = (
        returns.mean() / returns.std()
        * np.sqrt(252)
        if returns.std() > 0 else np.nan
    )

    # 最大回撤
    drawdown = values / values.cummax() - 1

    max_drawdown = drawdown.min()

    return {
        "Total_return": total_return,
        "CAGR": cagr,
        "Annual_volatility": volatility,
        "Sharpe_rf_0": sharpe,
        "Max_drawdown": max_drawdown
    }


def evaluate_models(df):

    results = {}

    for model in df.columns:

        results[model] = calculate_performance(
            df[model]
        )

    return pd.DataFrame(results).T


# =====================================
# 6. 樣本內模型選擇
# =====================================

in_results = evaluate_models(
    in_sample[models]
)

# 選擇樣本內夏普比率最高的模型
best_model = in_results["Sharpe_rf_0"].idxmax()

print("\n===== In-Sample Results =====")
print(in_results.round(4))

print("\nSelected Model:", best_model)

# =====================================
# 7. 樣本外績效驗證
# =====================================

out_results = evaluate_models(out_sample)

# 比較A、B、原始M3及樣本內最佳模型
comparison_models = list(dict.fromkeys([
    "A",
    "B",
    "M3",
    best_model
]))

comparison = out_results.loc[
    comparison_models
]

print("\n===== Out-of-Sample Results =====")
print(comparison.round(4))

# =====================================
# 8. 匯出 CSV
# =====================================

in_results.to_csv(
    OUTPUT / "in_sample_performance.csv",
    encoding="utf-8-sig"
)

out_results.to_csv(
    OUTPUT / "out_of_sample_performance.csv",
    encoding="utf-8-sig"
)

comparison.to_csv(
    OUTPUT / "out_of_sample_comparison.csv",
    encoding="utf-8-sig"
)

# =====================================
# 9. 匯出 Excel
# =====================================

with pd.ExcelWriter(
    OUTPUT / "out_of_sample_results.xlsx",
    engine="openpyxl"
) as writer:

    in_results.to_excel(
        writer,
        sheet_name="In_Sample"
    )

    out_results.to_excel(
        writer,
        sheet_name="Out_of_Sample"
    )

    comparison.to_excel(
        writer,
        sheet_name="Comparison"
    )

    pd.DataFrame({
        "Selected_Model": [best_model]
    }).to_excel(
        writer,
        sheet_name="Selected_Model",
        index=False
    )

# =====================================
# 10. 設定圖表顏色
# =====================================

color_map = {
    "A": "#4472C4",
    "B": "#ED7D31",
    "M1": "#8064A2",
    "M2": "#C0504D",
    "M3": "#2E8B57",
    "M4": "#D4A017",
    "M5": "#7030A0"
}

label_map = {
    "A": "A - Buy and Hold",
    "B": "B - Fixed Allocation",
    "M1": "M1 (10, 20, 30)",
    "M2": "M2 (12, 22, 32)",
    "M3": "M3 (15, 25, 35)",
    "M4": "M4 (18, 28, 38)",
    "M5": "M5 (20, 30, 40)"
}

selected = out_sample[comparison_models]

# =====================================
# 11. 樣本外累積報酬圖
# =====================================

cumulative = selected / selected.iloc[0] - 1

fig, ax = plt.subplots(figsize=(12, 6))

for model in comparison_models:

    ax.plot(
        cumulative.index,
        cumulative[model],
        label=label_map.get(model, model),
        color=color_map.get(model),
        linewidth=2
    )

ax.set_title("Out-of-Sample Cumulative Return")
ax.set_xlabel("Date")
ax.set_ylabel("Cumulative Return")

ax.yaxis.set_major_formatter(
    mtick.PercentFormatter(1)
)

ax.axhline(
    0,
    color="gray",
    linestyle="--",
    linewidth=1
)

ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUTPUT / "out_of_sample_return.png",
    dpi=300
)

plt.close(fig)

# =====================================
# 12. 樣本外回撤圖
# =====================================

drawdown = selected / selected.cummax() - 1

fig, ax = plt.subplots(figsize=(12, 6))

for model in comparison_models:

    ax.plot(
        drawdown.index,
        drawdown[model],
        label=label_map.get(model, model),
        color=color_map.get(model),
        linewidth=1.8
    )

ax.set_title("Out-of-Sample Drawdown")
ax.set_xlabel("Date")
ax.set_ylabel("Drawdown")

ax.yaxis.set_major_formatter(
    mtick.PercentFormatter(1)
)

ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUTPUT / "out_of_sample_drawdown.png",
    dpi=300
)

plt.close(fig)

# =====================================
# 13. 績效比較長條圖
# =====================================

metrics = {
    "CAGR": "Annualized Return",
    "Annual_volatility": "Annualized Volatility",
    "Sharpe_rf_0": "Sharpe Ratio",
    "Max_drawdown": "Maximum Drawdown"
}

for metric, title in metrics.items():

    fig, ax = plt.subplots(figsize=(10, 6))

    values = comparison[metric]

    colors = [
        color_map.get(model, "#4472C4")
        for model in values.index
    ]

    bars = ax.bar(
        values.index,
        values,
        color=colors
    )

    ax.set_title(
        f"Out-of-Sample {title} Comparison"
    )

    ax.set_ylabel(title)
    ax.grid(axis="y", alpha=0.3)
    ax.margins(y=0.15)

    # 百分比格式
    if metric != "Sharpe_rf_0":

        ax.yaxis.set_major_formatter(
            mtick.PercentFormatter(1)
        )

        labels = [
            f"{v:.2%}" for v in values
        ]

    else:

        labels = [
            f"{v:.4f}" for v in values
        ]

    ax.bar_label(
        bars,
        labels=labels,
        padding=4
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"out_of_sample_{metric}.png",
        dpi=300
    )

    plt.close(fig)

# =====================================
# 14. 完成訊息
# =====================================

print("\n=====================================")
print("樣本外驗證完成！")
print("樣本內最佳模型：", best_model)
print("結果儲存位置：", OUTPUT)
print("=====================================")
