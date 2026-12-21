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


# Hang Seng Index members (Dec 2026, best effort; tickers that no longer trade are simply skipped)
HK_HSI = {f"{c}.HK": n for c, n in [
    ("0001", "CK Hutchison"), ("0002", "CLP Holdings"), ("0003", "HK and China Gas"), ("0005", "HSBC Holdings"),
    ("0006", "Power Assets"), ("0011", "Hang Seng Bank"), ("0012", "Henderson Land"), ("0016", "Sun Hung Kai Properties"),
    ("0017", "New World Development"), ("0027", "Galaxy Entertainment"), ("0066", "MTR Corporation"),
    ("0101", "Hang Lung Properties"), ("0175", "Geely Automobile"), ("0241", "Alibaba Health"), ("0267", "CITIC"),
    ("0285", "BYD Electronic"), ("0288", "WH Group"), ("0291", "China Resources Beer"), ("0316", "Orient Overseas"),
    ("0322", "Tingyi"), ("0386", "Sinopec"), ("0388", "Hong Kong Exchanges"), ("0669", "Techtronic Industries"),
    ("0688", "China Overseas Land"), ("0700", "Tencent"), ("0762", "China Unicom"), ("0823", "Link REIT"),
    ("0836", "China Resources Power"), ("0857", "PetroChina"), ("0868", "Xinyi Glass"), ("0881", "Zhongsheng Group"),
    ("0883", "CNOOC"), ("0939", "China Construction Bank"), ("0941", "China Mobile"), ("0960", "Longfor Group"),
    ("0968", "Xinyi Solar"), ("0981", "SMIC"), ("0992", "Lenovo"), ("1024", "Kuaishou"), ("1038", "CK Infrastructure"),
    ("1044", "Hengan International"), ("1088", "China Shenhua"), ("1093", "CSPC Pharmaceutical"), ("1099", "Sinopharm"),
    ("1109", "China Resources Land"), ("1113", "CK Asset"), ("1177", "Sino Biopharmaceutical"),
    ("1209", "China Resources Mixc"), ("1211", "BYD"), ("1299", "AIA Group"), ("1378", "China Hongqiao"),
    ("1398", "ICBC"), ("1810", "Xiaomi"), ("1876", "Budweiser APAC"), ("1928", "Sands China"),
    ("1929", "Chow Tai Fook"), ("1997", "Wharf REIC"), ("2015", "Li Auto"), ("2020", "ANTA Sports"),
    ("2269", "WuXi Biologics"), ("2313", "Shenzhou International"), ("2318", "Ping An Insurance"),
    ("2319", "China Mengniu"), ("2331", "Li Ning"), ("2382", "Sunny Optical"), ("2388", "BOC Hong Kong"),
    ("2628", "China Life"), ("2688", "ENN Energy"), ("3690", "Meituan"), ("3692", "Hansoh Pharmaceutical"),
    ("3968", "China Merchants Bank"), ("3988", "Bank of China"), ("6618", "JD Health"), ("6690", "Haier Smart Home"),
    ("6862", "Haidilao"), ("9618", "JD.com"), ("9633", "Nongfu Spring"), ("9868", "XPeng"), ("9888", "Baidu"),
    ("9961", "Trip.com"), ("9988", "Alibaba"), ("9999", "NetEase")]}

UNIVERSES["hk_hsi"] = HK_HSI

# Bigger lists downloaded from the exchange's own index files (refreshed monthly).
DYNAMIC = {
    "nse_200": ("nifty200.csv", ["https://archives.nseindia.com/content/indices/ind_nifty200list.csv",
                                 "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv"], "nse_large"),
    "us_500": ("sp500.csv", ["https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"],
               "us_large"),
}


def dynamic_universe(name: str, data_dir: str = "data") -> dict[str, str]:
    """NIFTY 200 etc.: ticker -> company name from NSE's published list; falls back to the starter list."""
    import time
    from pathlib import Path

    import pandas as pd
    fname, urls, fallback = DYNAMIC[name]
    p = Path(data_dir) / fname
    if not p.exists() or time.time() - p.stat().st_mtime > 30 * 86400:
        import requests
        for u in urls:
            try:
                r = requests.get(u, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
                if r.status_code == 200 and "Symbol" in r.text[:500]:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(r.text)
                    break
            except Exception:
                continue
    if p.exists():
        try:
            df = pd.read_csv(p)
            df.columns = [c.strip() for c in df.columns]
            if "Company Name" in df:      # NSE index file
                out = {f"{str(s).strip()}.NS": str(n).strip() for s, n in zip(df["Symbol"], df["Company Name"])}
            else:                         # S&P 500 list: BRK.B -> BRK-B for Yahoo
                out = {str(s).strip().replace(".", "-"): str(n).strip() for s, n in zip(df["Symbol"], df["Security"])}
            if len(out) >= 50:
                return out
        except Exception:
            pass
    return dict(UNIVERSES[fallback])


def get_universe(spec) -> dict[str, str]:
    """`spec` is a universe name, a list of tickers, or a ticker->name dict."""
    if isinstance(spec, dict):
        return dict(spec)
    if isinstance(spec, (list, tuple)):
        return {t: t.split(".")[0] for t in spec}
    if spec in DYNAMIC:
        return dynamic_universe(spec)
    if spec in UNIVERSES:
        return dict(UNIVERSES[spec])
    raise KeyError(f"Unknown universe '{spec}'. Options: {list(UNIVERSES)} or a list of tickers.")


# Industry of each followed stock (for the "at most N per industry" rule).
_SECTOR_LISTS = {
    "banks": "HDFCBANK.NS ICICIBANK.NS SBIN.NS KOTAKBANK.NS AXISBANK.NS INDUSINDBK.NS JPM BAC GS 0939.HK 1398.HK 0005.HK",
    "finance": "BAJFINANCE.NS BAJAJFINSV.NS CHOLAFIN.NS SBILIFE.NS HDFCLIFE.NS BRK-B V MA 2318.HK 1299.HK 0388.HK",
    "it_software": "TCS.NS INFY.NS WIPRO.NS HCLTECH.NS TECHM.NS LTIM.NS MSFT ORCL CRM ADBE PLTR",
    "semis": "NVDA AVGO AMD INTC QCOM TXN MU AMAT TSM ASML 0981.HK ANET",
    "internet": "GOOGL META AMZN NFLX UBER 0700.HK 9988.HK 3690.HK 9618.HK 9999.HK 9888.HK",
    "hardware": "AAPL 1810.HK",
    "energy": "RELIANCE.NS ONGC.NS BPCL.NS IOC.NS COALINDIA.NS XOM CVX 0883.HK 0857.HK",
    "power_utilities": "POWERGRID.NS NTPC.NS TATAPOWER.NS",
    "consumer_staples": "HINDUNILVR.NS ITC.NS NESTLEIND.NS BRITANNIA.NS TATACONSUM.NS DABUR.NS GODREJCP.NS PG KO PEP COST WMT",
    "consumer_disc": "TITAN.NS TRENT.NS DMART.NS ASIANPAINT.NS PIDILITIND.NS HAVELLS.NS HD DIS 2020.HK 0027.HK",
    "autos": "MARUTI.NS M&M.NS EICHERMOT.NS HEROMOTOCO.NS BAJAJ-AUTO.NS TVSMOTOR.NS TSLA 1211.HK 2015.HK",
    "pharma_health": "SUNPHARMA.NS DRREDDY.NS CIPLA.NS DIVISLAB.NS APOLLOHOSP.NS UNH JNJ LLY ABBV MRK",
    "metals_materials": "TATASTEEL.NS HINDALCO.NS VEDL.NS ULTRACEMCO.NS GRASIM.NS",
    "industrials": "LT.NS SIEMENS.NS ADANIPORTS.NS CAT DE GE HON",
    "defence_aero": "HAL.NS BEL.NS LMT RTX NOC GD BA",
    "telecom": "BHARTIARTL.NS 0941.HK",
    "real_estate": "0016.HK",
}
SECTORS = {t: sec for sec, tickers in _SECTOR_LISTS.items() for t in tickers.split()}


# ---------------------------------------------------------------- point-in-time S&P 500 membership
# Using only TODAY's index members to test old years flatters every strategy: it quietly includes
# companies that joined the index only after their price had already soared. This file lists when
# each company joined and left the S&P 500 (fja05680/sp500 on GitHub), so a test on date d can use
# only the companies that were really in the index on d - including many that later fell out.
SP500_HISTORY_URL = "https://raw.githubusercontent.com/fja05680/sp500/master/sp500_ticker_start_end.csv"
# old ticker(s) of today's members whose symbol changed (Yahoo keeps the history under the new one)
SP500_RENAMES = {"META": ["FB"], "ELV": ["ANTM"], "FISV": ["FI"], "FI": ["FISV"], "WTW": ["WLTW"],
                 "RTX": ["UTX"], "COR": ["ABC"], "RVTY": ["PKI"], "CPAY": ["FLT"], "DINO": ["HFC"],
                 "BALL": ["BLL"], "FBIN": ["FBHS"], "GEN": ["NLOK"], "DOC": ["PEAK"], "DAY": ["CDAY"],
                 "PSKY": ["PARA", "VIAC", "CBS"], "WBD": ["DISCA"], "BKR": ["BHGE"], "LH": ["LH"]}


def sp500_history(data_dir: str = "data") -> "pd.DataFrame":
    import time
    from pathlib import Path

    import pandas as pd
    p = Path(data_dir) / "sp500_start_end.csv"
    if not p.exists() or time.time() - p.stat().st_mtime > 30 * 86400:
        import requests
        try:
            r = requests.get(SP500_HISTORY_URL, timeout=30)
            if r.status_code == 200 and r.text.startswith("ticker"):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(r.text)
        except Exception:
            pass
    df = pd.read_csv(p)
    df["ticker"] = df["ticker"].astype(str).str.strip().str.replace(".", "-", regex=False)
    df["start_date"] = pd.to_datetime(df["start_date"])
    df["end_date"] = pd.to_datetime(df["end_date"])
    return df


def sp500_ever(since: str, data_dir: str = "data") -> dict[str, str]:
    """Every company in the S&P 500 at any time since `since` (today's list plus those that left)."""
    import pandas as pd
    h = sp500_history(data_dir)
    keep = h[(h["end_date"].isna()) | (h["end_date"] >= pd.Timestamp(since))]
    out = {t: (str(c) if isinstance(c, str) and c else t) for t, c in zip(keep["ticker"], keep["company"])}
    cur = dynamic_universe("us_500", data_dir)
    out.update(cur)
    return out


def sp500_member_mask(index, columns, data_dir: str = "data"):
    """True where ticker was in the S&P 500 on that day (old symbols of renamed companies count)."""
    import pandas as pd
    h = sp500_history(data_dir)
    mask = pd.DataFrame(False, index=index, columns=columns)
    for t in columns:
        names = [t] + SP500_RENAMES.get(t, [])
        rows = h[h["ticker"].isin(names)]
        for s, e in zip(rows["start_date"], rows["end_date"]):
            e = pd.Timestamp.max if pd.isna(e) else e
            mask.loc[(mask.index >= s) & (mask.index < e), t] = True
    return mask
