"""Starter stock universes (ticker -> company name used for news searches).

These are liquid, established large caps on purpose: the research (and SEBI's own
pump-and-dump cases) shows manipulation concentrates in small, illiquid stocks.
Tickers change over time (mergers, demergers, renames). Any ticker that returns no
data is skipped automatically. Edit these lists freely.
"""
from __future__ import annotations

NSE_LARGE = {
    "RELIANCE.NS": "Reliance Industries", "TCS.NS": "Tata Consultancy Services",
    "HDFCBANK.NS": "HDFC Bank", "ICICIBANK.NS": "ICICI Bank", "INFY.NS": "Infosys",
    "HINDUNILVR.NS": "Hindustan Unilever", "ITC.NS": "ITC Limited", "SBIN.NS": "State Bank of India",
    "BHARTIARTL.NS": "Bharti Airtel", "KOTAKBANK.NS": "Kotak Mahindra Bank", "LT.NS": "Larsen & Toubro",
    "AXISBANK.NS": "Axis Bank", "ASIANPAINT.NS": "Asian Paints", "MARUTI.NS": "Maruti Suzuki",
    "SUNPHARMA.NS": "Sun Pharmaceutical", "TITAN.NS": "Titan Company", "ULTRACEMCO.NS": "UltraTech Cement",
    "BAJFINANCE.NS": "Bajaj Finance", "NESTLEIND.NS": "Nestle India", "WIPRO.NS": "Wipro",
    "HCLTECH.NS": "HCL Technologies", "POWERGRID.NS": "Power Grid Corporation", "NTPC.NS": "NTPC",
    "ONGC.NS": "ONGC", "TATASTEEL.NS": "Tata Steel", "M&M.NS": "Mahindra & Mahindra",
    "ADANIPORTS.NS": "Adani Ports", "COALINDIA.NS": "Coal India", "BAJAJFINSV.NS": "Bajaj Finserv",
    "TECHM.NS": "Tech Mahindra", "GRASIM.NS": "Grasim Industries", "HINDALCO.NS": "Hindalco",
    "DRREDDY.NS": "Dr Reddy's Laboratories", "CIPLA.NS": "Cipla", "EICHERMOT.NS": "Eicher Motors",
    "HEROMOTOCO.NS": "Hero MotoCorp", "BRITANNIA.NS": "Britannia Industries", "DIVISLAB.NS": "Divi's Laboratories",
    "APOLLOHOSP.NS": "Apollo Hospitals", "BPCL.NS": "Bharat Petroleum", "INDUSINDBK.NS": "IndusInd Bank",
    "TATACONSUM.NS": "Tata Consumer Products", "SBILIFE.NS": "SBI Life Insurance", "HDFCLIFE.NS": "HDFC Life",
    "BAJAJ-AUTO.NS": "Bajaj Auto", "PIDILITIND.NS": "Pidilite Industries", "DABUR.NS": "Dabur India",
    "HAVELLS.NS": "Havells India", "SIEMENS.NS": "Siemens India", "HAL.NS": "Hindustan Aeronautics",
    "BEL.NS": "Bharat Electronics", "TRENT.NS": "Trent", "DMART.NS": "Avenue Supermarts",
    "LTIM.NS": "LTIMindtree", "GODREJCP.NS": "Godrej Consumer Products", "TVSMOTOR.NS": "TVS Motor",
    "CHOLAFIN.NS": "Cholamandalam Investment", "IOC.NS": "Indian Oil Corporation", "VEDL.NS": "Vedanta",
    "TATAPOWER.NS": "Tata Power",
}

US_LARGE = {
    "AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "Nvidia", "AMZN": "Amazon", "GOOGL": "Alphabet Google",
    "META": "Meta Platforms", "AVGO": "Broadcom", "TSLA": "Tesla", "BRK-B": "Berkshire Hathaway",
    "JPM": "JPMorgan Chase", "V": "Visa", "MA": "Mastercard", "UNH": "UnitedHealth", "XOM": "Exxon Mobil",
    "JNJ": "Johnson & Johnson", "PG": "Procter & Gamble", "HD": "Home Depot", "COST": "Costco",
    "LLY": "Eli Lilly", "ABBV": "AbbVie", "MRK": "Merck", "PEP": "PepsiCo", "KO": "Coca-Cola",
    "ORCL": "Oracle", "CRM": "Salesforce", "ADBE": "Adobe", "AMD": "Advanced Micro Devices",
    "INTC": "Intel", "QCOM": "Qualcomm", "TXN": "Texas Instruments", "MU": "Micron Technology",
    "AMAT": "Applied Materials", "TSM": "Taiwan Semiconductor TSMC", "ASML": "ASML Holding",
    "NFLX": "Netflix", "DIS": "Walt Disney", "WMT": "Walmart", "BAC": "Bank of America",
    "GS": "Goldman Sachs", "CAT": "Caterpillar", "DE": "Deere", "GE": "GE Aerospace",
    "LMT": "Lockheed Martin", "RTX": "RTX Raytheon", "NOC": "Northrop Grumman", "GD": "General Dynamics",
    "BA": "Boeing", "HON": "Honeywell", "CVX": "Chevron", "UBER": "Uber Technologies",
    "PLTR": "Palantir Technologies", "ANET": "Arista Networks",
}

HK_CHINA = {
    "0700.HK": "Tencent", "9988.HK": "Alibaba", "3690.HK": "Meituan", "1810.HK": "Xiaomi",
    "0939.HK": "China Construction Bank", "1398.HK": "ICBC", "0941.HK": "China Mobile",
    "2318.HK": "Ping An Insurance", "1211.HK": "BYD", "0005.HK": "HSBC Holdings",
    "0388.HK": "Hong Kong Exchanges", "9618.HK": "JD.com", "9999.HK": "NetEase", "2020.HK": "Anta Sports",
    "0883.HK": "CNOOC", "0857.HK": "PetroChina", "1299.HK": "AIA Group", "0981.HK": "SMIC",
    "2015.HK": "Li Auto", "9888.HK": "Baidu", "0027.HK": "Galaxy Entertainment", "0016.HK": "Sun Hung Kai Properties",
}

UNIVERSES = {"nse_large": NSE_LARGE, "us_large": US_LARGE, "hk_china": HK_CHINA}


def get_universe(spec) -> dict[str, str]:
    """`spec` is a universe name, a list of tickers, or a ticker->name dict."""
    if isinstance(spec, dict):
        return dict(spec)
    if isinstance(spec, (list, tuple)):
        return {t: t.split(".")[0] for t in spec}
    if spec in UNIVERSES:
        return dict(UNIVERSES[spec])
    raise KeyError(f"Unknown universe '{spec}'. Options: {list(UNIVERSES)} or a list of tickers.")
