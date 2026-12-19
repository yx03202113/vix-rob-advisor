# -*- coding: utf-8 -*-
# VIX 智慧理財機器人 V4.0｜期末專題
# 本程式只讀取既有回測結果，不執行交易或修改研究資料。
# 執行方式：python -m streamlit run app.py

from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import yfinance as yf

# =======================================================
# 一、網頁設定與研究檔案路徑
# =======================================================
st.set_page_config(page_title='VIX RoboAdvisor V4.0', page_icon='📊', layout='wide', initial_sidebar_state='expanded')
BASE = Path(__file__).resolve().parent
R = BASE / 'results'
S = R / 'sensitivity_analysis'
O = BASE / 'out_of_sample_results'
C = R / 'crisis_analysis'
COLORS = ['#60a5fa', '#2dd4bf', '#fbbf24', '#c084fc', '#fb7185', '#94a3b8', '#38bdf8']
st.markdown('<style>\n.stApp {background:#101b2d;color:#e2e8f0} [data-testid="stSidebar"] {background:#19283e} [data-testid="stMetric"] {background:#19283e;padding:18px;border-radius:12px;border:1px solid #34445c} h1,h2,h3,p,label,[data-testid="stMetricValue"],[data-testid="stMetricLabel"] {color:#e2e8f0!important} [data-testid="stSidebar"] span {color:#e2e8f0} .stCaption p {color:#aabbd0!important}\n[data-testid="stSidebar"] [role="radiogroup"] label, [data-testid="stSidebar"] [role="radiogroup"] label p {color:#f1f5f9!important} [data-testid="stSidebarCollapsedControl"] svg, [data-testid="stSidebarCollapseButton"] svg {color:#e2e8f0!important;fill:currentColor!important}</style>', unsafe_allow_html=True)


# =======================================================
# 二、資料讀取與快取
# =======================================================
@st.cache_data
def read(path):
    return pd.read_csv(path)

@st.cache_data
def nav_read(path):
    return pd.read_csv(path, index_col=0, parse_dates=True).sort_index()

@st.cache_data(ttl=3600)
def live():
    try:
        x = yf.Ticker('^VIX').history(period='1mo', timeout=10)['Close'].dropna()
        return x if not x.empty else None
    except Exception:
        return None


# =======================================================
# 三、統一圖表樣式
# =======================================================
def chart(fig, key):
    fig.update_layout(template='plotly_dark', paper_bgcolor='#19283e', plot_bgcolor='#19283e', font_color='#e2e8f0', margin=dict(l=25, r=25, t=55, b=35), legend_title_text='')
    fig.update_layout(title_font_color='#f1f5f9', legend=dict(font=dict(color='#e2e8f0')), font=dict(color='#e2e8f0'))
    fig.update_xaxes(tickfont_color='#cbd5e1', title_font_color='#cbd5e1', gridcolor='#34445c', zerolinecolor='#64748b')
    fig.update_yaxes(tickfont_color='#cbd5e1', title_font_color='#cbd5e1', gridcolor='#34445c', zerolinecolor='#64748b')
    st.plotly_chart(fig, width="stretch", theme=None, key=key)


# =======================================================
# 四、表格格式與下載
# =======================================================
def table(df):
    """將原始研究資料轉成中文表格，並提供未修改的 CSV。"""
    original = df.copy()
    df = df.copy()
    for c in ['Total_return', 'CAGR', 'Annual_volatility', 'Max_drawdown']:
        if c in df:
            df[c] = df[c].map(lambda x: f'{x:.2%}')
    for c in ['Sharpe_rf_0', 'Final_value', 'Total_fees', 'Total_Return_Pct', 'Max_Drawdown_Pct', 'Annual_Volatility_Pct', 'Average_VIX', 'Maximum_VIX']:
        if c in df:
            df[c] = df[c].round(4 if c == 'Sharpe_rf_0' else 2)
    st.dataframe(df.rename(columns={'Unnamed: 0': '策略', 'Total_return': '累積報酬率', 'CAGR': '年化報酬率', 'Annual_volatility': '年化波動率', 'Sharpe_rf_0': '夏普比率', 'Max_drawdown': '最大回撤', 'Final_value': '期末價值（美元）', 'Total_fees': '手續費（美元）', 'Trades': '交易筆數', 'Model': '模型', 'Threshold_1': '第一門檻', 'Threshold_2': '第二門檻', 'Threshold_3': '第三門檻', 'Crisis': '危機情境', 'Strategy': '策略', 'Start': '開始日期', 'End': '結束日期', 'Total_Return_Pct': '累積報酬率 (%)', 'Max_Drawdown_Pct': '最大回撤 (%)', 'Annual_Volatility_Pct': '年化波動率 (%)', 'Average_VIX': '平均 VIX', 'Maximum_VIX': '最高 VIX'}), hide_index=True, width="stretch")
    st.download_button('下載原始表格 CSV', original.to_csv(index=False).encode('utf-8-sig'), file_name='research_table.csv', mime='text/csv', key=f'download_{page}_{table.counter}')
    table.counter += 1
table.counter = 0


# =======================================================
# 五、原始圖檔展示
# =======================================================
def images(folder, pattern):
    paths = sorted((p for p in folder.glob(pattern.rsplit('.', 1)[0] + '.*') if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.webp'}))
    if not paths:
        st.caption('目前沒有找到原始圖檔，仍可查看上方互動圖表。')
    for i in range(0, len(paths), 2):
        for col, p in zip(st.columns(2), paths[i:i + 2]):
            col.image(str(p), caption=p.stem, width="stretch")

# =======================================================
# 六、模型門檻與側邊欄
# =======================================================
models = {'M1': (10, 20, 30), 'M2': (12, 22, 32), 'M3': (15, 25, 35), 'M4': (18, 28, 38), 'M5': (20, 30, 40)}
weights = [[80, 15, 5], [60, 30, 10], [40, 40, 20], [20, 50, 30]]
levels = ['低度風險', '中度風險', '高度風險', '極高風險']
st.sidebar.title('VIX RoboAdvisor V4.0')
page = st.sidebar.radio('功能導覽', ['首頁總覽','市場風險監測','投資組合建立','歷史回測','投資報酬分析','綜合分析報告','進階研究專區'])
# Permanent session keys keep settings when navigating between pages.
for k,v in dict(mode='系統自動判斷',manual='選擇風險等級',risk=1,vix=20.0,capital=10000.0,period='完整期間',dates=None).items():
    st.session_state.setdefault(k,v)
s = st.session_state
def persist(k):
    s[k]=s['_'+k]
def control(fn,k,*args,**kwargs):
    s['_'+k]=s[k]
    return fn(*args,key='_'+k,on_change=persist,args=(k,),**kwargs)
labels={'A':'A｜買入持有','B':'B｜固定配置','C':'C｜動態配置'}
assets=['股票 SPY','債券 IEF','黃金 GLD']
st.title('VIX 智慧理財機器人')
st.caption('學術研究與金融教育用途｜非個人化投資建議')

def scenario():
    if s.mode=='系統自動判斷':
        x=live()
        if x is None: return None,None,'行情暫時無法取得'
        v=float(x.iloc[-1]); return sum(v>=i for i in models['M3']),v,str(x.index[-1].date())
    if s.manual=='選擇風險等級': return s.risk,None,'手動假設情境'
    return sum(s.vix>=i for i in models['M3']),s.vix,'手動假設 VIX'

def allocation_table():
    level,v,source=scenario()
    w={'A':[100,0,0],'B':[60,30,10]}
    if level is not None: w['C']=weights[level]
    return level,v,source,w

def metrics(z):
    r=z.pct_change().dropna(); ratio=z.iloc[-1]/z.iloc[0]; days=(z.index[-1]-z.index[0]).days
    return pd.DataFrame({'Total_return':ratio-1,'CAGR':ratio**(365.25/days)-1,'Annual_volatility':r.std()*np.sqrt(252),'Sharpe_rf_0':r.mean()/r.std().replace(0,np.nan)*np.sqrt(252),'Max_drawdown':(z/z.cummax()-1).min(),'Final_value':ratio*s.capital,'Profit':(ratio-1)*s.capital})

def history():
    n=nav_read(R/'portfolio_values.csv')[list('ABC')]
    crises=read(C/'crisis_performance.csv')
    names={'2008 金融海嘯':'2008_Financial_Crisis','2020 新冠疫情':'2020_COVID19','2022 升息環境':'2022_Rate_Hikes'}
    if s.period in names:
        d=crises[crises.Crisis==names[s.period]].iloc[0]; return n.loc[d.Start:d.End]
    if s.period=='自訂期間' and s.dates and len(s.dates)==2: return n.loc[str(s.dates[0]):str(s.dates[1])]
    return n

def report_metrics(z):
    if len(z)<2: st.warning('請選擇至少兩個交易日。'); st.stop()
    m=metrics(z)
    st.caption(f'觀察期間：{z.index[0].date()} 至 {z.index[-1].date()}｜假設資金 US$ {s.capital:,.2f}')
    for col,k in zip(st.columns(3),list('ABC')):
        a=m.loc[k]; col.subheader(labels[k]); col.metric('歷史期末資產',f'US$ {a.Final_value:,.2f}'); col.metric('累積報酬率',f'{a.Total_return:.2%}'); col.metric('年化報酬率',f'{a.CAGR:.2%}'); col.metric('歷史損益',f'US$ {a.Profit:,.2f}'); col.metric('最大回撤',f'{a.Max_drawdown:.2%}')
    table(m.rename_axis('Strategy').reset_index().drop(columns='Profit'))
    st.caption('既有歷史淨值按所選期間與資金等比例換算，不是重新建倉回測；不代表未來報酬。')
    return m

try:
    if page=='首頁總覽':
        st.header('從市場風險到投資報酬')
        st.write('依序了解市場風險、比較三種投資組合、查看歷史回測，最後閱讀綜合分析。')
        st.info('一般使用者不必輸入 VIX 或理解模型門檻。預設由系統取得行情並分類。')
        st.write('A：股票買入持有；B：固定分散配置；C：VIX 動態配置。')
        with st.expander('研究方法'):
            st.write('原始回測初始資金 10,000 美元，交易費率 0.1%；B、C 每月第一交易日再平衡，首次建倉為第二個樣本交易日；使用前一交易日 VIX，股息於除息日計入現金。')
    elif page=='市場風險監測':
        st.header('市場風險監測')
        control(st.radio,'mode','判斷方式',['系統自動判斷','手動設定市場情境'])
        if s.mode!='系統自動判斷':
            control(st.radio,'manual','手動方式',['選擇風險等級','輸入假設 VIX'])
            if s.manual=='選擇風險等級': control(st.selectbox,'risk','假設市場風險',list(range(4)),format_func=lambda i:levels[i])
            else: control(st.slider,'vix','假設 VIX',0.0,100.0,step=0.25)
        else:
            if st.button('更新行情'): live.clear()
        level,v,source=scenario()
        if level is None: st.warning('行情無法取得，可改用手動假設情境。')
        else:
            st.metric('市場風險等級',levels[level]); st.caption(source)
            if v is not None: st.metric('VIX',f'{v:.2f}')
            st.write(['市場預期波動相對低，仍可能下跌。','市場存在一定程度的不確定性。','市場預期波動明顯增加。','市場預期波動非常大。'][level])
        if s.mode=='系統自動判斷':
            x=live()
            if x is not None: chart(px.line(x=x.index,y=x.values,title='近期 VIX 走勢',labels={'x':'日期','y':'VIX'}), key='market_vix')
        st.caption('VIX 衡量未來約 30 天預期波動，不預測漲跌。M3 門檻為研究設定 15／25／35，並非個人風險承受度。')
    elif page=='投資組合建立':
        st.header('三種投資組合比較')
        control(st.number_input,'capital','假設資金（美元）',min_value=1.0,step=100.0)
        level,v,source,w=allocation_table()
        st.caption(source+'｜'+(levels[level] if level is not None else 'C 暫無市場情境'))
        for col,(k,ww) in zip(st.columns(3),w.items()):
            with col:
                st.subheader(labels[k]); d=pd.DataFrame({'資產':assets,'比例':ww,'金額（美元）':np.array(ww)*s.capital/100})
                chart(px.pie(d,names='資產',values='比例',hole=.55,color_discrete_sequence=COLORS), key=f'allocation_{k}'); st.dataframe(d,hide_index=True)
        st.caption('模型目標權重，未扣除建倉費用，非實際持倉或投資指示。')
    elif page=='歷史回測':
        st.header('歷史回測與危機分析')
        n=nav_read(R/'portfolio_values.csv')
        control(st.selectbox,'period','觀察期間',['完整期間','2008 金融海嘯','2020 新冠疫情','2022 升息環境','自訂期間'])
        if s.period=='自訂期間':
            if s.dates is None: s.dates=(n.index.min().date(),n.index.max().date())
            control(st.date_input,'dates','起訖日期',min_value=n.index.min().date(),max_value=n.index.max().date())
            if len(s.dates)!=2: st.stop()
        z=history(); m=report_metrics(z)
        for d,title in [(z/z.iloc[0]*s.capital,'歷史資產價值（美元）'),(z/z.cummax()-1,'區間回撤走勢')]:
            fig=px.line(d,title=title,color_discrete_sequence=COLORS); chart(fig, key=f'history_{title}')
        st.download_button('下載區間淨值 CSV',z.to_csv().encode('utf-8-sig'),'historical_nav.csv')
        if s.period not in ['完整期間','自訂期間']:
            key={'2008 金融海嘯':'2008_Financial_Crisis','2020 新冠疫情':'2020_COVID19','2022 升息環境':'2022_Rate_Hikes'}[s.period]
            table(read(C/'crisis_performance.csv').query('Crisis == @key')); images(C,key+'*.png')
    elif page=='投資報酬分析':
        st.header('投資報酬分析')
        control(st.number_input,'capital','假設資金（美元）',min_value=1.0,step=100.0)
        m=report_metrics(history())
        chart(px.bar(m.reset_index(),x='index',y='Total_return',title='累積報酬率').update_yaxes(tickformat='.0%'), key='return_bar')
        with st.expander('未來資產情境試算（非預測）'):
            years=st.slider('假設年數',1,30,5); rate=st.slider('假設年化報酬率 (%)',-20.0,20.0,0.0,.5)
            st.metric('假設期末資產',f'US$ {s.capital*(1+rate/100)**years:,.2f}'); st.caption('單純複利試算，未計稅費與波動。')
    elif page=='綜合分析報告':
        st.header('綜合分析報告')
        level,v,source,w=allocation_table(); z=history(); m=report_metrics(z)
        text=f'市場情境：{levels[level] if level is not None else "未取得"}（{source}）\n假設資金：US$ {s.capital:,.2f}\n觀察期間：{z.index[0].date()} 至 {z.index[-1].date()}\n'
        for k,ww in w.items(): text+=f'{labels[k]} 目標比例（股票／債券／黃金）：{ww}\n'
        for k,a in m.iterrows(): text+=f'{labels[k]}：累積報酬 {a.Total_return:.2%}，年化報酬 {a.CAGR:.2%}，最大回撤 {a.Max_drawdown:.2%}，期末 US$ {a.Final_value:,.2f}\n'
        text+=f'所選期間累積報酬最高：{m.Total_return.idxmax()}；最大回撤最接近零：{m.Max_drawdown.idxmax()}。兩者不一定相同。\n歷史績效不代表未來；手動市場情境不改變既有回測。'
        st.text(text); st.download_button('下載分析報告',text.encode('utf-8-sig'),'analysis_report.txt','text/plain')
    else:
        st.header('模型穩健性驗證')
        a, b = st.tabs(['敏感度分析', '樣本外驗證'])
        with a:
            st.subheader('五組 VIX 門檻比較')
            d = read(S / 'sensitivity_performance.csv')
            table(d)
            st.write('全樣本結果中，較高門檻伴隨較高年化報酬及波動率；M1 的夏普比率最高。這不代表未來仍有相同排名。')
            fig = px.scatter(d, x='Annual_volatility', y='CAGR', text='Model', color='Model', title='全樣本風險報酬')
            fig.update_traces(marker_size=13, textposition='top center')
            fig.update_xaxes(tickformat='.1%')
            fig.update_yaxes(tickformat='.1%')
            chart(fig, key='sensitivity_scatter')
            images(S, 'sensitivity*.png')
        with b:
            st.caption('樣本內 2008–2019；樣本外 2020–2025。依樣本內夏普比率選擇 M1。')
            ins = read(O / 'in_sample_performance.csv')
            outs = read(O / 'out_of_sample_performance.csv')
            st.subheader('樣本內績效')
            table(ins)
            st.subheader('樣本外績效')
            table(outs)
            st.subheader('主要策略樣本外比較')
            table(read(O / 'out_of_sample_comparison.csv'))
            d = ins[['Unnamed: 0', 'Sharpe_rf_0']].merge(outs[['Unnamed: 0', 'Sharpe_rf_0']], on='Unnamed: 0', suffixes=('_in', '_out'))
            chart(px.bar(d.rename(columns={'Unnamed: 0': '模型', 'Sharpe_rf_0_in': '樣本內', 'Sharpe_rf_0_out': '樣本外'}), x='模型', y=['樣本內', '樣本外'], barmode='group', title='樣本內外夏普比率', labels={'value': '夏普比率'}, color_discrete_sequence=COLORS), key='oos_sharpe')
            st.download_button('下載樣本外研究 Excel', (O / 'out_of_sample_results.xlsx').read_bytes(), 'out_of_sample_results.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet') if (O / 'out_of_sample_results.xlsx').is_file() else None
            images(O, 'out_of_sample*.png')
            st.info('M1 在樣本內排名第一，M3 在樣本外排名第一；這不代表 M3 未來必然較佳，也不能單憑排名變化證明過度擬合。')
except FileNotFoundError as e:
    st.error(f'找不到研究檔案：{e.filename}。請將 app_v4.py 放在原專題資料夾。')
except (ValueError, KeyError, OSError) as e:
    st.error(f'研究資料讀取或格式錯誤：{e}')
    st.caption('請確認原始 CSV 欄位與資料夾結構未被修改。')
st.divider()
st.caption('V4.2 · Academic research · 歷史績效不代表未來結果')
