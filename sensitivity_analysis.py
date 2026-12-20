
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# ==========================================
# 1. 設定檔案路徑及回測條件
# ==========================================

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" if (BASE / "data").exists() else BASE
RESULTS = BASE / "results"
OUT = RESULTS / "sensitivity_analysis"

OUT.mkdir(parents=True, exist_ok=True)

ASSETS = ["SPY", "IEF", "GLD"]
INITIAL = 10000.0
FEE = 0.001

# ==========================================
# 2. 讀取原始歷史資料
# ==========================================

raw = pd.read_csv(
    DATA / "raw_historical_data.csv",
    header=[0, 1],
    index_col=0,
    parse_dates=True
).sort_index()

close = raw["Close"][ASSETS]
div = raw["Dividends"][ASSETS].fillna(0)
vix = raw["Close"]["^VIX"]

# 檢查資料完整性
assert not close.isna().any().any()
assert not vix.isna().any()
assert not raw.index.has_duplicates
assert (close > 0).all().all()

assert not raw["Stock Splits"][ASSETS].fillna(0).ne(0).any().any()

# ==========================================
# 3. 設定五組 VIX 門檻
# ==========================================

models = {
    "M1": (10, 20, 30),
    "M2": (12, 22, 32),
    "M3": (15, 25, 35),
    "M4": (18, 28, 38),
    "M5": (20, 30, 40)
}

labels = {
    "M1": "M1 (10, 20, 30)",
    "M2": "M2 (12, 22, 32)",
    "M3": "M3 (15, 25, 35)",
    "M4": "M4 (18, 28, 38)",
    "M5": "M5 (20, 30, 40)"
}

# ==========================================
# 4. VIX 動態資產配置函數
# ==========================================

def weights(signal, thresholds):

    t1, t2, t3 = thresholds

    if signal < t1:
        return np.array([0.8, 0.15, 0.05])

    elif signal < t2:
        return np.array([0.6, 0.3, 0.1])

    elif signal < t3:
        return np.array([0.4, 0.4, 0.2])

    else:
        return np.array([0.2, 0.5, 0.3])


# ==========================================
# 5. 建立敏感度分析回測函數
# ==========================================

def run(model, thresholds):

    cash = INITIAL
    shares = np.zeros(3)

    values = []
    records = []

    for i, date in enumerate(close.index):

        # 當日收盤價格
        p = close.iloc[i].to_numpy(float)

        # 股息加入現金
        cash += float(
            shares @ div.iloc[i].to_numpy(float)
        )

        # 使用前一交易日 VIX
        # 避免前視偏誤
        signal = float(vix.iloc[i - 1]) if i else np.nan

        # 每月第一個交易日再平衡
        rebalance = (
            i == 1
            or (
                i > 1
                and date.to_period("M")
                != close.index[i - 1].to_period("M")
            )
        )

        if rebalance:

            # 取得目標配置
            w = weights(signal, thresholds)

            # 計算目前資產價值
            old = shares * p
            equity = cash + old.sum()

            # 計算扣除交易成本後的可配置資金
            lo, hi = 0.0, equity

            for _ in range(60):

                mid = (lo + hi) / 2

                estimated_fee = (
                    FEE * np.abs(mid * w - old).sum()
                )

                if mid + estimated_fee > equity:
                    hi = mid
                else:
                    lo = mid

            # 計算目標持有股數
            target = lo * w / p
            delta = target - shares

            # 先賣出再買入
            for j in np.argsort(delta):

                q = delta[j]

                if abs(q) < 1e-10:
                    continue

                amount = abs(q) * p[j]
                fee = amount * FEE

                cash -= q * p[j] + fee
                shares[j] += q

                # 儲存交易紀錄
                records.append({
                    "Model": model,
                    "Date": date,
                    "Asset": ASSETS[j],
                    "Side": "BUY" if q > 0 else "SELL",
                    "Price": p[j],
                    "Quantity": abs(q),
                    "Amount": amount,
                    "Fee": fee,
                    "Previous_VIX": signal,
                    "Cash_after_trade": cash,
                    "Target_SPY": w[0],
                    "Target_IEF": w[1],
                    "Target_GLD": w[2],
                    "Reason": (
                        "Initial allocation"
                        if i == 1
                        else "Monthly rebalance"
                    )
                })

        # 記錄每日資產總價值
        values.append(cash + shares @ p)

    return pd.Series(
        values,
        index=close.index,
        name=model
    ), records


# ==========================================
# 6. 執行五組模型
# ==========================================

all_values = []
all_trades = []

for model, thresholds in models.items():

    print(f"正在回測 {model}: {thresholds}")

    value, records = run(model, thresholds)

    all_values.append(value)
    all_trades.extend(records)

nav = pd.concat(all_values, axis=1)
trades = pd.DataFrame(all_trades)

# ==========================================
# 7. 計算績效指標
# ==========================================

returns = nav.pct_change().dropna()

drawdown = nav / nav.cummax() - 1

years = (
    nav.index[-1] - nav.index[0]
).days / 365.25

metrics = pd.DataFrame({

    "Total_return":
        nav.iloc[-1] / INITIAL - 1,

    "CAGR":
        (nav.iloc[-1] / INITIAL) ** (1 / years) - 1,

    "Annual_volatility":
        returns.std() * np.sqrt(252),

    "Sharpe_rf_0":
        returns.mean() / returns.std() * np.sqrt(252),

    "Max_drawdown":
        drawdown.min(),

    "Final_value":
        nav.iloc[-1],

    "Trades":
        trades.groupby("Model").size(),

    "Total_fees":
        trades.groupby("Model")["Fee"].sum()

})

# 加入各模型門檻
metrics.insert(
    0, "Threshold_1",
    [models[m][0] for m in metrics.index]
)

metrics.insert(
    1, "Threshold_2",
    [models[m][1] for m in metrics.index]
)

metrics.insert(
    2, "Threshold_3",
    [models[m][2] for m in metrics.index]
)

metrics.index.name = "Model"

# ==========================================
# 8. 驗證 M3 與原始策略 C 是否一致
# ==========================================

original_path = RESULTS / "portfolio_values.csv"

if original_path.exists():

    original = pd.read_csv(
        original_path,
        index_col=0,
        parse_dates=True
    ).sort_index()

    if "C" in original.columns:

        same_dates = nav.index.equals(original.index)

        consistent = same_dates and np.allclose(
            nav["M3"].to_numpy(),
            original["C"].to_numpy(),
            rtol=1e-8,
            atol=1e-6
        )

        if consistent:
            print("\n驗證成功：M3 與原始策略 C 一致！")

        else:
            print("\n警告：M3 與原始策略 C 不一致。")
            print("請檢查原始資料與回測設定。")

# ==========================================
# 9. 匯出分析結果
# ==========================================

metrics.to_csv(
    OUT / "sensitivity_performance.csv",
    encoding="utf-8-sig"
)

metrics.to_excel(
    OUT / "sensitivity_performance.xlsx"
)

nav.to_csv(
    OUT / "sensitivity_portfolio_values.csv"
)

trades.to_csv(
    OUT / "sensitivity_trading_records.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 10. 繪製累積報酬率比較圖
# ==========================================

fig, ax = plt.subplots(figsize=(12, 6))

cumulative = nav / INITIAL - 1

for model in models:

    ax.plot(
        cumulative.index,
        cumulative[model],
        label=labels[model],
        linewidth=2.5 if model == "M3" else 1.3
    )

ax.set_title("VIX Sensitivity - Cumulative Return")
ax.set_xlabel("Date")
ax.set_ylabel("Cumulative Return")
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUT / "sensitivity_cumulative_return.png",
    dpi=200
)

plt.close(fig)

# ==========================================
# 11. 繪製回撤比較圖
# ==========================================

fig, ax = plt.subplots(figsize=(12, 6))

for model in models:

    ax.plot(
        drawdown.index,
        drawdown[model],
        label=labels[model],
        linewidth=2.5 if model == "M3" else 1.3
    )

ax.set_title("VIX Sensitivity - Drawdown")
ax.set_xlabel("Date")
ax.set_ylabel("Drawdown")
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUT / "sensitivity_drawdown.png",
    dpi=200
)

plt.close(fig)

# ==========================================
# 12. 繪製各項績效指標比較圖
# ==========================================

chart_settings = [

    (
        "CAGR",
        "Annualized Return Comparison",
        "sensitivity_cagr.png",
        True
    ),

    (
        "Annual_volatility",
        "Annualized Volatility Comparison",
        "sensitivity_volatility.png",
        True
    ),

    (
        "Sharpe_rf_0",
        "Sharpe Ratio Comparison",
        "sensitivity_sharpe.png",
        False
    ),

    (
        "Max_drawdown",
        "Maximum Drawdown Comparison",
        "sensitivity_max_drawdown.png",
        True
    ),

    (
        "Total_fees",
        "Trading Cost Comparison",
        "sensitivity_fees.png",
        False
    )
]

for metric, title, filename, percentage in chart_settings:

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = [
        "#2E8B57" if m == "M3" else "#4472C4"
        for m in metrics.index
    ]

    bars = ax.bar(
        [labels[m] for m in metrics.index],
        metrics[metric],
        color=colors
    )

    ax.set_title(title)
    ax.set_xlabel("VIX Threshold Model")
    ax.set_ylabel(metric)

    if percentage:

        ax.yaxis.set_major_formatter(
            PercentFormatter(1)
        )

        bar_labels = [
            f"{x:.2%}" for x in metrics[metric]
        ]

    else:

        bar_labels = [
            f"{x:.4f}" if metric == "Sharpe_rf_0"
            else f"${x:,.2f}"
            for x in metrics[metric]
        ]

    ax.bar_label(
        bars,
        labels=bar_labels,
        padding=4
    )

    ax.margins(y=0.15)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=200)

    plt.close(fig)

# ==========================================
# 13. 繪製風險與報酬散布圖
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

for model in metrics.index:

    x = metrics.loc[model, "Annual_volatility"]
    y = metrics.loc[model, "CAGR"]

    ax.scatter(
        x,
        y,
        s=120,
        color="#2E8B57" if model == "M3" else "#4472C4"
    )

    ax.annotate(
        labels[model],
        (x, y),
        xytext=(5, 8),
        textcoords="offset points"
    )

ax.set_title("Risk and Return Comparison")
ax.set_xlabel("Annualized Volatility")
ax.set_ylabel("Annualized Return")

ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.yaxis.set_major_formatter(PercentFormatter(1))

ax.margins(0.2)
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUT / "sensitivity_risk_return.png",
    dpi=200
)

plt.close(fig)

# ==========================================
# 14. 顯示完整分析結果
# ==========================================

print("\n===== VIX 門檻敏感度分析 =====\n")

print(metrics.round(4).to_string())

print("\n===== 全樣本績效比較 =====")

print(
    "最高年化報酬率模型：",
    metrics["CAGR"].idxmax()
)

print(
    "最高夏普比率模型：",
    metrics["Sharpe_rf_0"].idxmax()
)

print(
    "最低年化波動率模型：",
    metrics["Annual_volatility"].idxmin()
)

print(
    "最小最大回撤模型：",
    metrics["Max_drawdown"].idxmax()
)

print("\nVIX 門檻敏感度分析完成！")
print("所有檔案已儲存至：")
print(OUT)
