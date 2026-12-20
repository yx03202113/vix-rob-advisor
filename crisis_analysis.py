
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# ==========================================
# 1. 設定檔案路徑
# ==========================================

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
RESULTS = BASE / "results"
OUT = RESULTS / "crisis_analysis"

OUT.mkdir(parents=True, exist_ok=True)

# 讀取之前的回測結果
nav = pd.read_csv(
    RESULTS / "portfolio_values.csv",
    index_col=0,
    parse_dates=True
).sort_index()

# 讀取原始歷史資料
raw = pd.read_csv(
    DATA / "raw_historical_data.csv",
    header=[0, 1],
    index_col=0,
    parse_dates=True
).sort_index()

vix = raw["Close"]["^VIX"]

# ==========================================
# 2. 設定金融危機分析期間
# ==========================================

crises = {
    "2008_Financial_Crisis": (
        "2008-01-02", "2009-06-30"
    ),
    "2020_COVID19": (
        "2020-02-01", "2020-06-30"
    ),
    "2022_Rate_Hikes": (
        "2022-01-01", "2022-12-31"
    )
}

labels = {
    "A": "A - Buy and Hold",
    "B": "B - Fixed Allocation",
    "C": "C - VIX Dynamic"
}

colors = {
    "A": "#4472C4",
    "B": "#ED7D31",
    "C": "#2E8B57"
}

records = []

# ==========================================
# 3. 分析各金融危機
# ==========================================

for name, (start, end) in crises.items():

    period = nav.loc[start:end].copy()

    if period.empty:
        raise ValueError(f"No data: {name}")

    # 使用危機開始前的最後一個交易日作為基準
    previous = nav.loc[nav.index < pd.Timestamp(start)]

    if not previous.empty:
        period = pd.concat([previous.tail(1), period])

    # 將各策略的起始資產標準化為 100
    normalized = period / period.iloc[0] * 100

    # 計算累積報酬率
    cumulative = normalized / 100 - 1

    # 計算危機期間回撤
    drawdown = period / period.cummax() - 1

    # 計算每日報酬率
    daily_returns = period.pct_change().dropna()

    # 取得危機期間 VIX
    crisis_vix = vix.loc[start:end]

    # ======================================
    # 4. 計算危機期間績效
    # ======================================

    for strategy in ["A", "B", "C"]:

        total_return = cumulative[strategy].iloc[-1]

        max_drawdown = drawdown[strategy].min()

        volatility = (
            daily_returns[strategy].std()
            * np.sqrt(252)
        )

        records.append({
            "Crisis": name,
            "Strategy": strategy,
            "Start": start,
            "End": end,
            "Total_Return_Pct": total_return * 100,
            "Max_Drawdown_Pct": max_drawdown * 100,
            "Annual_Volatility_Pct": volatility * 100,
            "Average_VIX": crisis_vix.mean(),
            "Maximum_VIX": crisis_vix.max()
        })

    # ======================================
    # 5. 繪製危機期間累積報酬率
    # ======================================

    fig, ax = plt.subplots(figsize=(12, 6))

    for strategy in ["A", "B", "C"]:
        ax.plot(
            cumulative.index,
            cumulative[strategy],
            label=labels[strategy],
            color=colors[strategy],
            linewidth=2
        )

    ax.axhline(0, color="gray", linestyle="--")
    ax.set_title(name.replace("_", " "))
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        OUT / f"{name}_return.png",
        dpi=200
    )
    plt.close(fig)

    # ======================================
    # 6. 繪製危機期間回撤
    # ======================================

    fig, ax = plt.subplots(figsize=(12, 6))

    for strategy in ["A", "B", "C"]:
        ax.plot(
            drawdown.index,
            drawdown[strategy],
            label=labels[strategy],
            color=colors[strategy],
            linewidth=2
        )

    ax.set_title(name.replace("_", " ") + " - Drawdown")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        OUT / f"{name}_drawdown.png",
        dpi=200
    )
    plt.close(fig)

    # ======================================
    # 7. 繪製 VIX 恐慌指數走勢
    # ======================================

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        crisis_vix.index,
        crisis_vix,
        color="#7030A0",
        linewidth=2,
        label="VIX"
    )

    ax.axhline(
        15, color="green",
        linestyle="--", label="VIX = 15"
    )

    ax.axhline(
        25, color="orange",
        linestyle="--", label="VIX = 25"
    )

    ax.axhline(
        35, color="red",
        linestyle="--", label="VIX = 35"
    )

    ax.set_title(name.replace("_", " ") + " - VIX")
    ax.set_xlabel("Date")
    ax.set_ylabel("VIX Index")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        OUT / f"{name}_VIX.png",
        dpi=200
    )
    plt.close(fig)

# ==========================================
# 8. 匯出完整績效分析
# ==========================================

summary = pd.DataFrame(records)

summary.to_csv(
    OUT / "crisis_performance.csv",
    index=False,
    encoding="utf-8-sig"
)

summary.to_excel(
    OUT / "crisis_performance.xlsx",
    index=False
)

# ==========================================
# 9. 繪製三大危機績效比較圖
# ==========================================

for metric, title, filename in [
    (
        "Total_Return_Pct",
        "Crisis Return Comparison",
        "crisis_return_comparison.png"
    ),
    (
        "Max_Drawdown_Pct",
        "Crisis Drawdown Comparison",
        "crisis_drawdown_comparison.png"
    )
]:

    comparison = summary.pivot(
        index="Crisis",
        columns="Strategy",
        values=metric
    )

    ax = comparison.plot(
        kind="bar",
        figsize=(12, 6),
        color=[colors[s] for s in comparison.columns],
        rot=0
    )

    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Percentage")
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.axhline(0, color="gray")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=200)
    plt.close()

# ==========================================
# 10. 顯示分析結果
# ==========================================

print("\n===== 金融危機績效分析 =====\n")

print(summary.round(4).to_string(index=False))

print("\n金融危機分析完成！")
print("所有檔案已儲存至：")
print(OUT)
