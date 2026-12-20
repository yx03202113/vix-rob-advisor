from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data' if (BASE / 'data').exists() else BASE
OUT = BASE / 'results'
OUT.mkdir(exist_ok=True)
ASSETS = ['SPY','IEF','GLD']
INITIAL = 10000.0
FEE = 0.001
raw = pd.read_csv(DATA/'raw_historical_data.csv', header=[0,1], index_col=0, parse_dates=True).sort_index()
close = raw['Close'][ASSETS]
div = raw['Dividends'][ASSETS].fillna(0)
vix = raw['Close']['^VIX']
assert not close.isna().any().any() and not vix.isna().any()
assert not raw.index.has_duplicates
# Yahoo historical close and dividends are split-adjusted; verify no splits in this sample.
assert not raw['Stock Splits'][ASSETS].fillna(0).ne(0).any().any(), 'Split handling required'

def weights(strategy, signal):
    if strategy == 'A': return np.array([1.,0.,0.])
    if strategy == 'B': return np.array([.6,.3,.1])
    return np.array([.8,.15,.05] if signal<15 else [.6,.3,.1] if signal<25 else [.4,.4,.2] if signal<35 else [.2,.5,.3])

def run(strategy):
    cash = INITIAL
    shares = np.zeros(3)
    records, values = [], []
    for i,date in enumerate(close.index):
        p = close.iloc[i].to_numpy(float)
        # Simplification: dividends credited on ex-date, held as cash until rebalance.
        cash += float(shares @ div.iloc[i].to_numpy(float))
        signal = float(vix.iloc[i-1]) if i else np.nan
        rebalance = (i==1) or (i>1 and strategy!='A' and date.to_period('M')!=close.index[i-1].to_period('M'))
        if rebalance:
            w = weights(strategy,signal)
            old = shares*p
            equity = cash+old.sum()
            # Solve post-fee equity so target allocations are fully funded.
            lo,hi=0.,equity
            for _ in range(60):
                mid=(lo+hi)/2
                if mid+FEE*np.abs(mid*w-old).sum()>equity: hi=mid
                else: lo=mid
            target=lo*w/p
            delta=target-shares
            for j in np.argsort(delta):
                q=delta[j]
                if abs(q)<1e-10: continue
                amount=abs(q)*p[j]; fee=amount*FEE
                cash-=q*p[j]+fee
                shares[j]+=q
                records.append([strategy,date,ASSETS[j],'BUY' if q>0 else 'SELL',p[j],abs(q),amount,fee,signal,cash,'Initial allocation' if i==1 else 'Monthly rebalance'])
        values.append(cash+shares@p)
    return pd.Series(values,index=close.index,name=strategy),records

series=[]; trades=[]
for s in 'ABC':
    value,records=run(s);series.append(value);trades.extend(records)
nav=pd.concat(series,axis=1)
trades=pd.DataFrame(trades,columns=['Strategy','Date','Asset','Side','Price','Quantity','Amount','Fee','Previous_VIX','Cash_after_trade','Reason'])
returns=nav.pct_change().dropna()
drawdown=nav/nav.cummax()-1
metrics=pd.DataFrame({'Total_return':nav.iloc[-1]/INITIAL-1,'CAGR':(nav.iloc[-1]/INITIAL)**(365.25/(nav.index[-1]-nav.index[0]).days)-1,'Annual_volatility':returns.std()*np.sqrt(252),'Sharpe_rf_0':returns.mean()/returns.std()*np.sqrt(252),'Max_drawdown':drawdown.min(),'Final_value':nav.iloc[-1],'Trades':trades.groupby('Strategy').size(),'Total_fees':trades.groupby('Strategy').Fee.sum()})
nav.to_csv(OUT/'portfolio_values.csv');trades.to_csv(OUT/'trading_records.csv',index=False);metrics.to_csv(OUT/'performance.csv')
for data,name in [(nav/INITIAL-1,'cumulative_return'),(drawdown,'drawdown')]:
    ax=data.plot(figsize=(10,5),title=name);ax.set_ylabel('Return (decimal)');ax.grid(alpha=.25);plt.tight_layout();plt.savefig(OUT/f'{name}.png',dpi=160);plt.close()
print(metrics.round(4).to_string())