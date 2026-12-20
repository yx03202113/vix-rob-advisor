# -*- coding: utf-8 -*-
"""V5｜財務教育與歷史策略研究。不是個人投資推薦或交易服務。"""
from pathlib import Path
import hashlib
import json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import yfinance as yf

BASE = Path(__file__).resolve().parent
R = BASE / "results"
NAMES = {"A":"A｜買入持有", "B":"B｜固定配置", "C":"C｜動態配置"}
COLORS = ["#356BA2", "#BA8447", "#22846B"]
LEVELS = ["市場較平穩","一般波動","高度波動","極高波動"]
STEPS = ["1. 財務小問卷", "2. 市場情境", "3. 歷史比較與結果", "4. 研究資料"]

st.set_page_config(page_title="VIX 理財研究室", layout="wide", page_icon="📊")
st.markdown("""<style>
[data-testid="stMetric"] {border:1px solid rgba(120,140,145,.35);border-radius:14px;padding:16px}
.block-container {max-width:1100px;padding-top:2.2rem}
.stDownloadButton button,.stButton button {border-radius:10px}
</style>""",unsafe_allow_html=True)

@st.cache_data
def csv(path, **kwargs):
    return pd.read_csv(path, **kwargs)

@st.cache_data(ttl=3600)
def latest_vix():
    try:
        x = yf.Ticker("^VIX").history(period="1mo",timeout=8)["Close"].dropna()
        if len(x):
            return float(x.iloc[-1]), str(x.index[-1].date())
    except Exception:
        pass
    return None

def historical_vix():
    p=BASE/"data"/"historical_data.csv"
    if not p.exists():
        return None
    x=csv(p).dropna(subset=["VIX"]).iloc[-1]
    return float(x["VIX"]), str(x["Date"])

def window(nav, years, event):
    if event=="完整研究期間":
        return nav
    if event=="與規劃年數相同的歷史區間":
        return nav.loc[nav.index[-1]-pd.DateOffset(years=int(years)):]
    periods={"2008 金融海嘯":("2008-01-02","2009-06-30"),
             "2020 新冠疫情":("2020-02-01","2020-06-30"),
             "2022 升息環境":("2022-01-01","2022-12-31")}
    return nav.loc[slice(*periods[event])]

def metrics(z):
    r=z.pct_change().dropna()
    ratio=z.iloc[-1]/z.iloc[0]
    dd=z/z.cummax()-1
    days=(z.index[-1]-z.index[0]).days
    return pd.DataFrame({"累積報酬率":ratio-1,"年化報酬率":ratio**(365.25/days)-1,
        "最大回撤":dd.min(),"年化波動率":r.std()*np.sqrt(252),
        "夏普比率":r.mean()/r.std().replace(0,np.nan)*np.sqrt(252)})

def format_metrics(m):
    out=m.copy()
    for c in out.columns:
        out[c]=out[c].map(lambda v: f"{v:.2f}" if c=="夏普比率" else f"{v:.2%}")
    return out.rename(index=NAMES)

def download(p, title, key):
    if p.is_file():
        st.download_button(title,p.read_bytes(),p.name,key=key)
    else:
        st.caption("此研究附件未上傳："+p.name)

def go(n):
    st.session_state["step"]=n

def next_button(n, label):
    st.button(label, type="primary",on_click=go,args=(n,))

def profile():
    s=st.session_state
    return s.income,s.expense,s.years,s.goal

def scenario():
    s=st.session_state
    if s.mode=="系統自動判斷":
        x=latest_vix()
        source="最新可取得的收盤資料"
        if x is None:
            x=historical_vix()
            source="歷史備援資料（非即時行情）"
        if x is None:
            return None,None,"行情無法取得，請改用假設市場情境"
        value,date=x
        return sum(value>=t for t in [15,25,35]),value,f"{source}｜{date}"
    return LEVELS.index(s.level),None,"手動假設情境"

def chart(fig,key):
    fig.update_layout(template="plotly_white",paper_bgcolor="#ffffff",plot_bgcolor="#ffffff",
        font_color="#182d39",legend_title_text="",margin=dict(l=15,r=15,t=30,b=20))
    st.plotly_chart(fig,key=key,width="stretch",theme=None)

s=st.session_state
for k,v in {"step":0,"income":40000,"expense":25000,"years":5,"goal":"了解理財知識",
            "mode":"手動假設情境","level":"一般波動","event":"與規劃年數相同的歷史區間"}.items():
    s.setdefault(k,v)
# Widget state is copied to permanent keys so navigation never drops answers.
def persist(k):
    s[k]=s["widget_"+k]
def field(fn,k,*args,**kwargs):
    s["widget_"+k]=s[k]
    return fn(*args,key="widget_"+k,on_change=persist,args=(k,),**kwargs)

with st.sidebar:
    st.title("VIX 理財研究室")
    st.caption("期末專題｜學習模式")
    for i,label in enumerate(STEPS):
        st.button(label,key=f"nav_{i}",type="primary" if s.step==i else "secondary",
                  on_click=go,args=(i,),width="stretch")
    st.divider()
    st.caption("所有金額為課堂假設。系統不提供個人投資推薦，不連結交易帳戶。")

st.progress((s.step+1)/4)
st.caption(f"步驟 {s.step+1} / 4")

try:
    if s.step==0:
        st.title("先認識你的財務情境")
        st.write("使用虛構案例填寫 4 個簡單問題，了解收支及規劃時間。")
        a,b=st.columns(2)
        with a:
            field(st.number_input,"income","假設每月收入（NT$）",min_value=0,max_value=10000000,step=1000)
            field(st.selectbox,"years","預計規劃幾年？",[1,3,5,10,15],format_func=lambda x:f"{x} 年")
        with b:
            field(st.number_input,"expense","假設每月支出（NT$）",min_value=0,max_value=10000000,step=1000)
            field(st.selectbox,"goal","財務目標",["了解理財知識","累積存款","教育與進修","未來購屋","長期財務規劃"])
        income,expense,years,goal=profile()
        st.subheader("收支試算")
        a,b=st.columns(2)
        a.metric("每月收支差額",f"NT$ {income-expense:,.0f}")
        b.metric(f"{years} 年累積收支差額",f"NT$ {(income-expense)*12*years:,.0f}")
        if income<expense:
            st.warning("在此假設中，支出高於收入，累積差額為負。")
        st.caption("以上假設每月收支不變，不計利息、物價及其他支出；不等於可投資金額。規劃年數也可用來選擇同長度的歷史觀察區間。")
        next_button(1,"下一步｜了解市場")

    elif s.step==1:
        st.title("市場現在波動大嗎？")
        st.write("VIX 反映市場預期波動。數值較高表示預期波動較大，不代表股票一定下跌。")
        field(st.radio,"mode","選擇觀察方式",["系統自動判斷","手動假設情境"],horizontal=True)
        if s.mode=="手動假設情境":
            field(st.selectbox,"level","假設市場狀況",LEVELS)
        else:
            if st.button("更新行情"):
                latest_vix.clear()
        level,v,source=scenario()
        if level is None:
            st.warning(source)
        else:
            a,b=st.columns(2)
            a.metric("市場情境",LEVELS[level])
            b.metric("VIX",f"{v:.2f}" if v is not None else "手動情境")
            st.caption(source)
        st.subheader("三種研究策略")
        # Explain mechanics, do not prescribe personalized allocations.
        for c,(k,t) in zip(st.columns(3),[
             ("A","股票買入後持有，作為比較基準。"),
             ("B","股票、債券、黃金採固定目標比例。"),
             ("C","依歷史 VIX 門檻變更目標比例。")]):
            with c:
                st.markdown(f"**{NAMES[k]}**")
                st.write(t)
        with st.expander("模型怎麼設定？（研究方法）"):
            st.write("M3 的研究門檻為 15、25、35。不是官方風險分級，也不是個人的風險承受度。")
            w=pd.DataFrame({"市場情境":LEVELS,"股票 SPY":[80,60,40,20],"債券 IEF":[15,30,40,50],"黃金 GLD":[5,10,20,30]})
            st.dataframe(w,hide_index=True,width="stretch")
            st.caption("C 的歷史模型目標百分比。A 為 100% SPY；B 為 60% SPY、30% IEF、10% GLD。皆為固定研究規則。")
        st.info("手動市場情境只作為概念展示，不會改寫過去的回測結果。")
        next_button(2,"下一步｜查看歷史結果")

    elif s.step==2:
        st.title("歷史結果：報酬與風險")
        nav=csv(R/"portfolio_values.csv",index_col=0,parse_dates=True).sort_index()[list("ABC")]
        income,expense,years,goal=profile()
        st.caption(f"問卷設定：{goal}｜規劃 {years} 年")
        field(st.selectbox,"event","你想比較哪段歷史？",
              ["與規劃年數相同的歷史區間","完整研究期間","2008 金融海嘯","2020 新冠疫情","2022 升息環境"])
        z=window(nav,years,s.event)
        if len(z)<2:
            st.warning("觀察期間資料不足。")
            st.stop()
        m=metrics(z)
        st.caption(f"實際交易日：{z.index[0].date()} 至 {z.index[-1].date()}｜歷史淨值起點統一為 100")
        a,b=st.columns(2)
        for col,k,title in [(a,"累積報酬率","歷史累積報酬最高"),(b,"最大回撤","歷史最大跌幅最小")]:
            with col:
                key=m[k].idxmax()
                st.metric(title,NAMES[key],f"{m.loc[key,k]:.2%}",delta_color="off")
        st.subheader("三種策略表現")
        current=format_metrics(m)
        st.dataframe(current[["累積報酬率","最大回撤"]],width="stretch")
        st.caption("累積報酬率＝整段歷史的增減百分比；最大回撤＝期間內從高點到低點的最大跌幅。")
        chart(px.line(z.div(z.iloc[0]).mul(100).rename(columns=NAMES),render_mode="svg",
                      labels={"index":"日期","value":"歷史淨值","variable":"策略"},
                      color_discrete_sequence=COLORS),"nav")
        chart(px.bar(m["最大回撤"].rename(index=NAMES).mul(100),labels={"index":"策略","value":"最大跌幅 (%)"},
                     color_discrete_sequence=["#BA8447"]).update_layout(showlegend=False),"dd")
        with st.expander("更多績效指標"):
            st.dataframe(current,width="stretch")
            st.caption("年化報酬＝折算年複利報酬；年化波動＝以 252 交易日估計的波動；夏普比率＝以零無風險利率計算的風險調整報酬。")
        st.subheader("這次研究告訴我們什麼？")
        st.write(f"在這個區間，{NAMES[m['累積報酬率'].idxmax()]} 的累積報酬最高；{NAMES[m['最大回撤'].idxmax()]} 的最大跌幅最小。")
        st.write("報酬高與跌幅小未必是同一策略。比較這兩項，才能理解風險與報酬的取捨。")
        st.caption("上述資料來自既有歷史回測；切換區間只是截取既有淨值並重新定基，不是在新起點重新建倉。不是未來報酬預測，也不使用問卷來推薦資產。")
        report=f"VIX 理財研究室｜課堂模擬報告\n歷史觀察：{z.index[0].date()} 至 {z.index[-1].date()}\n規劃年數（假設）：{years}\n財務目標（假設）：{goal}\n每月收支差額（假設）：NT$ {income-expense:,}\n\n{current.to_string()}\n\n歷史結果並非預測。所選期間為既有歷史淨值截取。"
        st.download_button("下載本次研究摘要",report.encode("utf-8-sig"),"VIX研究摘要.txt",key="report")
        st.download_button("下載本次區間淨值",z.to_csv().encode("utf-8-sig"),"historical_window.csv",key="window")
        next_button(3,"查看研究資料與交易紀錄")

    else:
        st.title("研究資料與可重現性")
        st.write("老師可在這裡檢視原始回測、交易紀錄、敏感度及樣本外分析。")
        st.subheader("歷史回測與交易紀錄")
        st.caption("歷史資料：2008-01-02 至 2025-12-31；原始研究假設初始資金 US$10,000、交易費率 0.1%、B/C 每月第一交易日再平衡、前一交易日 VIX 訊號，股息於除息日計入現金。")
        a,b,c=st.columns(3)
        with a: download(R/"performance.csv","下載完整績效","perf")
        with b: download(R/"portfolio_values.csv","下載歷史淨值","nav_dl")
        with c: download(R/"trading_records.csv","下載交易紀錄","tr_dl")
        if (R/"trading_records.csv").exists():
            with st.expander("檢視歷史模擬交易紀錄"):
                trades=csv(R/"trading_records.csv")
                k=st.selectbox("篩選研究策略",list("ABC"),format_func=lambda k:NAMES[k],key="trade_filter")
                t=trades.loc[trades["Strategy"]==k].rename(columns={"Date":"日期","Asset":"標的","Side":"方向","Price":"價格","Quantity":"數量","Fee":"費用","Strategy":"策略"})
                st.caption(f"歷史模擬紀錄共 {len(t)} 筆，非真實交易。")
                st.dataframe(t[["日期","標的","方向","價格","數量","費用"]],hide_index=True,width="stretch")
        with st.expander("敏感度分析｜五組 VIX 門檻"):
            p=R/"sensitivity_analysis"/"sensitivity_performance.csv"
            st.dataframe(csv(p),hide_index=True,width="stretch")
            download(p,"下載敏感度原始表格","sens")
            st.write("藉由不同門檻比較模型表現；不以單一最佳數字代表未來。")
        with st.expander("樣本外驗證｜不同時期"):
            p=BASE/"out_of_sample_results"
            st.write("樣本內：2008–2019；樣本外：2020–2025。樣本內 M1 夏普比率最高，樣本外為 M3；排名變化不等同於證明過度擬合。")
            for i,n in enumerate(["in_sample_performance.csv","out_of_sample_performance.csv","out_of_sample_comparison.csv"]):
                st.markdown("**"+["樣本內","樣本外","主要策略樣本外比較"][i]+"**")
                st.dataframe(csv(p/n),hide_index=True,width="stretch")
                download(p/n,"下載 CSV",f"out_{i}")
        with st.expander("如何重現回測？"):
            st.write("以固定原始 CSV 執行 backtest.py，再執行 crisis_analysis.py、sensitivity_analysis.py、out_of_sample.py，不需要重新下載行情。")
            for i,p in enumerate([BASE/"data"/"raw_historical_data.csv",BASE/"backtest.py",BASE/"crisis_analysis.py",BASE/"sensitivity_analysis.py",BASE/"out_of_sample.py"]):
                download(p,p.name,f"src_{i}")
            raw=BASE/"data"/"raw_historical_data.csv"
            if raw.exists():
                st.code("SHA-256: "+hashlib.sha256(raw.read_bytes()).hexdigest())
            st.caption("資料來源：原專題保存之 Yahoo Finance 歷史資料。原始資料與程式均不受問卷影響。")
        next_button(0,"返回首頁｜重新查看問卷")
except (FileNotFoundError,KeyError,ValueError,OSError) as e:
    st.error(f"研究資料無法讀取：{e}")
    st.caption("請保留原始 results、out_of_sample_results 與 data 資料夾。")
st.divider()
st.caption("V5 · 課堂研究與金融教育用途 · 歷史績效不代表未來")
