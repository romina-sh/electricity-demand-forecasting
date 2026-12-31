"""Iran electricity demand. Each forecast uses complete previous days only."""
import numpy as np
import pandas as pd
from pathlib import Path

out = Path("results")
out.mkdir(exist_ok=True)
raw = pd.concat([pd.read_csv(f"data/{part}.csv", parse_dates=["Date"], index_col="Date")
                 for part in ("Train", "Test")]).EnegryConsum
assert raw.index.equals(pd.date_range(raw.index.min(), raw.index.max(), freq="h"))
# Drop partial days. Screen extreme readings using only prior weekly observations.
raw = raw.loc["2011-03-22":"2022-03-20"]
median = pd.concat([raw.where(raw > 0).shift(168*k) for k in range(1, 5)], axis=1).median(axis=1)
bad = (raw <= 0) | raw.isna() | (raw < .5*median) | (raw > 1.8*median)
print("Flagged train/test:", bad.loc[:"2019"].sum(), bad.loc["2020":].sum())
q = raw.mask(bad).fillna(median.where(median > 0)).ffill()
assert q.notna().all() and q.min() > 0
days = pd.DataFrame(q.to_numpy().reshape(-1, 24), index=q.index[::24])
days.groupby(days.index.dayofweek).mean().to_csv(out/"weekday_profiles.csv", index_label="weekday_monday_zero")
dates = days.index.append(pd.DatetimeIndex([days.index[-1]+pd.Timedelta(days=1)]))
history = days.reindex(dates)
phase = dates.dayofyear.to_numpy()*2*np.pi/365.25
# Approximate Nowruz window, known at forecast time.
nowruz = ((dates.month == 3) & (dates.day >= 20)) | ((dates.month == 4) & (dates.day <= 2))
features = np.column_stack([history.shift(k) for k in (1, 2, 7, 14)] +
                           [np.eye(7)[dates.dayofweek], np.sin(phase), np.cos(phase), nowruz])
valid = np.isfinite(features).all(axis=1)
train = valid & (dates.year < 2020)
test = (dates.year >= 2020) & (dates < dates[-1])
assert dates[train].max() < dates[test].min() and test.sum() == 810

def predict(fit, target):
    """Fit 24 outputs jointly, standardizing only on training dates."""
    x = features[fit]
    y = history.to_numpy()[fit]
    mean, scale = x.mean(0), x.std(0)
    z = (x-mean)/scale
    beta = np.linalg.solve(z.T@z + 10*np.eye(z.shape[1]), z.T@(y-y.mean(0)))
    return y.mean(0)+(features[target]-mean)/scale@beta

result = pd.DataFrame({"actual":raw.loc["2020":], "last_week":q.shift(168).loc["2020":],
                       "ridge":predict(train, test).ravel()})
assert result.shape == (19440,3) and np.isfinite(result).all().all()
result["flagged"] = bad.loc["2020":]
result.loc[~result.flagged].groupby(result.index[~result.flagged].strftime("%Y-%m"))[["actual","last_week","ridge"]].mean().to_csv(out/"monthly_means.csv", float_format="%.2f")
result = result.loc[~bad.loc["2020":]]
errors = result[["last_week","ridge"]].sub(result.actual, axis=0)
metrics = pd.DataFrame({"MAE":errors.abs().mean(), "RMSE":np.sqrt((errors**2).mean()),
                        "MAPE_percent":errors.abs().div(result.actual, axis=0).mean()*100})
print(metrics.round(3))
metrics.to_csv(out/"metrics.csv")
errors.abs().groupby(errors.index.hour).mean().to_csv(out/"hourly_mae.csv",index_label="hour")
next_day = predict(valid & (dates < dates[-1]), [-1]).ravel()
pd.Series(next_day,index=pd.date_range(dates[-1],periods=24,freq="h"),name="demand").to_csv(
    out/"next_day.csv",index_label="Date",float_format="%.2f")

week = result.iloc[:168]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="340" viewBox="0 0 960 340">',
       '<rect width="960" height="340" fill="#122842"/>']
def label(x,y,s,color="white",size=14):
    svg.append(f'<text x="{x}" y="{y}" font-family="sans-serif" font-size="{size}" fill="{color}">{s}</text>')
label(28,38,"Iran  /  Hourly demand · source units",size=23)
label(28,66,"1-7 January 2020")
label(680,42,"Actual","#52e4cc",17)
label(790,42,"Day-ahead","#ffbc67",17)
for n in range(10,61,10):
    y=300-(n-10)*4
    label(20,y+4,str(n)+"k")
    svg.append(f'<path d="M58 {y}H928" stroke="#38506a"/>')
for i in range(7):
    label(58+125*i,325,f"Jan {i+1}")
for col,color in [("actual","#52e4cc"),("ridge","#ffbc67")]:
    pts=" ".join(f"{58+i*870/167:.1f},{300-(v/1000-10)*4:.1f}" for i,v in enumerate(week[col]))
    svg.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="2.3" fill="none"/>')
(out/"week.svg").write_text("".join(svg)+"</svg>",encoding="utf8")




