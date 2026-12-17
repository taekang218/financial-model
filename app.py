"""Financial modeling website: 15 years of US company financials.
Financial statements: SEC EDGAR (10-K filings). Prices: Yahoo Finance."""
from datetime import timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

YEARS = 15

# Companies label the same number differently over time. First match wins, per year.
FLOW = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "SalesRevenueGoodsNet", "RevenuesNetOfInterestExpense"],
    "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "gross": ["GrossProfit"],
    "opinc": ["OperatingIncomeLoss"],
    "da": ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
           "DepreciationAndAmortization"],
    "dep": ["Depreciation"],
    "amort": ["AmortizationOfIntangibleAssets"],
    "net": ["NetIncomeLoss", "ProfitLoss"],
    "ocf": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
}
STOCK = {
    "assets": ["Assets"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "liabilities": ["Liabilities"],
    "liab_equity": ["LiabilitiesAndStockholdersEquity"],
    "equity_nci": ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "shares_out": ["CommonStockSharesOutstanding"],
}
EPS = ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted", "EarningsPerShareBasic"]
DPS = ["CommonStockDividendsPerShareDeclared", "CommonStockDividendsPerShareCashPaid"]
WSHARES = ["WeightedAverageNumberOfDilutedSharesOutstanding",
           "WeightedAverageNumberOfSharesOutstandingBasic",
           "WeightedAverageNumberOfShareOutstandingBasicAndDiluted"]


def split_factor(splits, filed):
    """Cumulative stock-split ratio for splits that happened after a filing date."""
    f = 1.0
    for date, ratio in splits:
        if date > filed and ratio > 0:
            f *= ratio
    return f


def series(facts, tags, unit, duration, splits=(), split_mode=None):
    """{period_end: value} from annual reports, using the most recently filed figure."""
    out = {}
    gaap = facts.get("facts", {}).get("us-gaap", {})
    for tag in tags:
        best = {}
        for r in gaap.get(tag, {}).get("units", {}).get(unit, []):
            if not r.get("form", "").startswith("10-K"):
                continue
            end = pd.Timestamp(r["end"])
            if duration:
                if "start" not in r or not 340 <= (end - pd.Timestamp(r["start"])).days <= 380:
                    continue
            if end not in best or r["filed"] > best[end]["filed"]:
                best[end] = r
        for end, r in best.items():
            if end in out:
                continue
            v = float(r["val"])
            if split_mode:
                k = split_factor(splits, pd.Timestamp(r["filed"]))
                v = v / k if split_mode == "per_share" else v * k
            out[end] = v
    return pd.Series(out, dtype=float)


def safe_div(a, b):
    return a / b.where(b > 0)


def build_table(facts, splits, closes):
    d = {k: series(facts, t, "USD", True) for k, t in FLOW.items()}
    d |= {k: series(facts, t, "shares" if k == "shares_out" else "USD", False,
                    splits, "shares" if k == "shares_out" else None) for k, t in STOCK.items()}
    d["eps"] = series(facts, EPS, "USD/shares", True, splits, "per_share")
    d["dps"] = series(facts, DPS, "USD/shares", True, splits, "per_share")
    d["wshares"] = series(facts, WSHARES, "shares", True, splits, "shares")

    # Fiscal year-ends are the period ends of annual income / cash flow data.
    ends = sorted(set(d["net"].index) | set(d["revenue"].index) | set(d["ocf"].index))
    keep = []
    for e in ends:  # drop near-duplicate dates
        if keep and (e - keep[-1]).days < 300:
            keep[-1] = e
        else:
            keep.append(e)
    if not keep:
        return pd.DataFrame()
    prior = keep[-YEARS - 1] if len(keep) > YEARS else None
    idx = pd.DatetimeIndex(keep[-YEARS:])
    g = {k: s.reindex(idx) for k, s in d.items()}

    t = pd.DataFrame(index=idx)
    t["Revenue"] = g["revenue"]
    t["Gross profit"] = g["gross"].fillna(g["revenue"] - g["cogs"])
    t["Operating income"] = g["opinc"]
    t["EBITDA"] = g["opinc"] + g["da"].fillna(g["dep"] + g["amort"].fillna(0))
    t["Net income"] = g["net"]
    t["Assets"] = g["assets"]
    t["Total liabilities"] = g["liabilities"].fillna(
        g["liab_equity"] - g["equity_nci"].fillna(g["equity"]))
    t["Equity"] = g["equity"]
    t["OCF"] = g["ocf"]
    t["FCF"] = g["ocf"] - g["capex"]
    shares = g["shares_out"].fillna(g["wshares"])
    t["EPS"] = g["eps"].fillna(g["net"] / g["wshares"])
    t["BPS"] = g["equity"] / shares.where(shares > 0)
    t["DPS"] = g["dps"]

    price = pd.Series(float("nan"), index=idx)
    if closes is not None and len(closes):
        for e in idx:
            w = closes[(closes.index <= e) & (closes.index > e - timedelta(days=10))]
            if len(w):
                price[e] = w.iloc[-1]
    t["Year-end price"] = price
    t["PER"] = safe_div(price, t["EPS"])
    t["PBR"] = safe_div(price, t["BPS"])
    eq = d["equity"]
    begin = g["equity"].shift(1)
    if prior is not None and prior in eq.index:
        begin.iloc[0] = eq[prior]
    avg = ((g["equity"] + begin) / 2).where((g["equity"] > 0) & (begin > 0))
    t["ROE"] = g["net"] / avg * 100
    # A 52/53-week year ending in early January belongs to the previous year.
    t.index = [f"FY{(e - timedelta(days=15)).year}" for e in idx]
    return t


def sec_get(url):
    email = "financial-app@example.com"
    try:
        email = st.secrets.get("SEC_EMAIL", email)
    except Exception:
        pass
    r = requests.get(url, headers={"User-Agent": f"Personal financial dashboard {email}"},
                     timeout=30)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=86400, show_spinner=False)
def load_companies():
    data = sec_get("https://www.sec.gov/files/company_tickers.json")
    return {f'{x["ticker"]}  |  {x["title"]}': (x["ticker"], int(x["cik_str"]))
            for x in data.values()}


@st.cache_data(ttl=21600, show_spinner=False, max_entries=20)
def load_facts(cik):
    return sec_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")


@st.cache_data(ttl=900, show_spinner=False)
def load_market(ticker):
    tk = yf.Ticker(ticker)
    h = tk.history(period="max", auto_adjust=False)
    if h.empty:
        raise ValueError("no price data")  # raising keeps a failure out of the cache
    closes = h["Close"].dropna()
    closes.index = closes.index.tz_localize(None).normalize()
    splits = []
    if "Stock Splits" in h:
        s = h["Stock Splits"]
        splits = [(d.tz_localize(None).normalize(), float(v)) for d, v in s[s > 0].items()]
    try:
        cap = float(tk.fast_info["marketCap"])
    except Exception:
        cap = None
    return closes, splits, cap


def last_close(closes):
    now = pd.Timestamp.now(tz=ZoneInfo("America/New_York"))
    if len(closes) > 1 and closes.index[-1].date() == now.date() and now.hour < 16:
        closes = closes.iloc[:-1]  # today's session is still open
    return closes.iloc[-1], closes.index[-1]


def money(v):
    if v is None or pd.isna(v):
        return "–"
    for size, unit in [(1e12, "T"), (1e9, "B"), (1e6, "M")]:
        if abs(v) >= size:
            return f"${v / size:,.2f}{unit}"
    return f"${v:,.0f}"


def display_table(t):
    fmt = {}
    for c in t.columns:
        if c in ("EPS", "BPS", "DPS", "Year-end price"):
            f = lambda v: f"${v:,.2f}"
        elif c in ("PER", "PBR"):
            f = lambda v: f"{v:,.1f}x"
        elif c == "ROE":
            f = lambda v: f"{v:,.1f}%"
        else:
            f = lambda v: f"{v / 1e6:,.0f}"
        fmt[c] = t[c].map(lambda v, f=f: "–" if pd.isna(v) else f(v))
    return pd.DataFrame(fmt).T


def price_history(closes, years):
    start = closes.index[-1] - pd.DateOffset(years=years)
    return closes[closes.index >= start].rename("Price (USD)")


def stock_chart(closes, ticker):
    st.subheader(f"{ticker} stock price")
    if closes is None or closes.empty:
        st.info("Stock price history is unavailable right now. Try again in a few minutes.")
        return
    years = st.radio("Period", [1, 5, 10, 15], index=3, horizontal=True,
                     format_func=lambda y: f"{y}Y")
    st.line_chart(price_history(closes, years))
    st.caption("Daily closing price from Yahoo Finance, adjusted for stock splits (not dividends). "
               "Companies listed less than 15 years ago start at their listing date.")


def main():
    st.set_page_config(page_title="Financial Model", page_icon="📊", layout="wide")
    left, _ = st.columns([1, 2])
    try:
        companies = load_companies()
    except Exception as e:
        st.error(f"Could not reach the SEC right now. Refresh in a minute. ({e})")
        return
    with left:
        choice = st.selectbox("Search company name or ticker", list(companies), index=None,
                              placeholder="e.g. AAPL or Apple")
    if not choice:
        st.title("Financial Model")
        st.write("Search a US-listed company in the top-left box to see 15 years of financials.")
        return

    ticker, cik = companies[choice]
    st.title(choice.split("  |  ", 1)[1] + f" ({ticker})")
    closes, splits, cap = None, [], None
    with st.spinner("Loading..."):
        try:
            closes, splits, cap = load_market(ticker)
        except Exception as e:
            st.warning("Yahoo Finance didn't respond, so price, market cap, PER and PBR are "
                       "unavailable, and per-share figures are not split-adjusted. "
                       f"Try again in a few minutes. ({e})")
        try:
            t = build_table(load_facts(cik), splits, closes)
        except Exception as e:
            st.error(f"No SEC financial data could be loaded for {ticker}. "
                     f"ETFs, funds and many foreign companies don't file it. ({e})")
            return

    a, b, _ = st.columns([1, 1, 2])
    if closes is not None:
        px, day = last_close(closes)
        a.metric(f"Closing price ({day:%b %d, %Y})", f"${px:,.2f}")
    else:
        a.metric("Closing price", "–")
    b.metric("Market cap", money(cap))

    if t.empty:
        st.info("This company has no annual US GAAP data at the SEC (common for foreign companies).")
        stock_chart(closes, ticker)
        return

    st.subheader("Annual financials")
    st.caption("Statement items in USD millions. Per-share items in USD. “–” = not available.")
    shown = display_table(t)
    st.dataframe(shown, use_container_width=True, height=36 * (len(shown) + 1) + 3)
    st.download_button("Download as CSV", t.T.to_csv().encode(), f"{ticker}_financials.csv")

    st.subheader("Charts")
    metric = st.selectbox("Metric", list(t.columns))
    st.bar_chart(t[metric])

    with st.expander("How the numbers are calculated"):
        st.markdown("""
- **Source:** 10-K filings on SEC EDGAR (latest reported or restated figure); prices from Yahoo Finance.
- **EBITDA** = operating income + depreciation & amortization
- **Total liabilities** = as reported; if not reported, total liabilities & equity − total equity
- **FCF** = operating cash flow − capital expenditures
- **BPS** = equity ÷ shares outstanding (weighted shares if not reported)
- **PER / PBR** = fiscal year-end closing price ÷ EPS / BPS (blank if EPS or BPS is negative)
- **ROE** = net income ÷ average of beginning and ending equity
- Per-share figures are adjusted for later stock splits.
- Companies tag their filings differently, so **check important numbers against the 10-K.**
""")

    stock_chart(closes, ticker)


if __name__ == "__main__":
    main()
