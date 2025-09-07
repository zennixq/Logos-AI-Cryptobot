import json
import os
import time
import hmac
import hashlib
import requests
from urllib.parse import urlencode
from decimal import Decimal, ROUND_FLOOR
import logging

# Setup logging for errors
errors_logger = logging.getLogger('errors')
fh = logging.FileHandler('errors.log')
fh.setLevel(logging.ERROR)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
fh.setFormatter(formatter)
errors_logger.addHandler(fh)

CONFIG_FILE = "config.json"

def load_config():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE) as f:
            return json.load(f)
    return {"api_key": "", "api_secret": "", "base_url": "https://api-testnet.bybit.com"}

def save_config(cfg):
    with open(CONFIG_FILE, "w") as f:
        json.dump(cfg, f)
    errors_logger.info("Config saved to config.json")

# -----------------------
# API helpers (UNCHANGED)
# -----------------------
def generate_signature(api_secret, payload):
    return hmac.new(api_secret.encode('utf-8'), payload.encode('utf-8'), hashlib.sha256).hexdigest()

def bybit_v5_signed_request(base_url, api_key, api_secret, endpoint, req_method='GET', params=None):
    """Signed request helper with logging of retCode/retMsg. Returns parsed JSON or {'error': str}"""
    if params is None:
        params = {}
    timestamp = str(int(time.time() * 1000))
    recv_window = "10000"
    params = {k: str(v) for k, v in params.items()}
    items = sorted(params.items())
    query_string = urlencode(items)
    payload = f"{timestamp}{api_key}{recv_window}{query_string}"
    sign = hmac.new(api_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
    headers = {
        "X-BAPI-API-KEY": api_key,
        "X-BAPI-TIMESTAMP": timestamp,
        "X-BAPI-RECV-WINDOW": recv_window,
        "X-BAPI-SIGN": sign,
        "Content-Type": "application/x-www-form-urlencoded"
    }
    url = f"{base_url}{endpoint}"
    try:
        if req_method == 'GET':
            resp = requests.get(url, params=params, headers=headers, timeout=20)
        elif req_method == 'POST':
            resp = requests.post(url, data=query_string, headers=headers, timeout=20)
        else:
            raise Exception("Method not supported")
        resp.raise_for_status()
        data = resp.json()
        # Log retCode/retMsg when available for diagnostics
        try:
            if isinstance(data, dict):
                rc = data.get("retCode") if "retCode" in data else data.get("ret_code")
                rm = data.get("retMsg") or data.get("ret_msg") or None
                if rc is not None or rm is not None:
                    print(f"[API] {endpoint} retCode={rc} retMsg={rm}")
        except Exception:
            pass
        return data
    except Exception as e:
        errors_logger.error(f"API request error: {e}")
        return {'error': str(e)}

def set_leverage(api_key, api_secret, base_url, symbol, leverage):
    endpoint = "/v5/position/set-leverage"
    params = {
        "category": "linear",
        "symbol": symbol,
        "buyLeverage": str(leverage),
        "sellLeverage": str(leverage)
    }
    return bybit_v5_signed_request(base_url, api_key, api_secret, endpoint, "POST", params)

def fetch_balance(api_key, api_secret, base_url, symbol="USDT"):
    rows = []
    # Bybit V5 only supports UNIFIED account type
    params = {"accountType": "UNIFIED"}
    data = bybit_v5_signed_request(base_url, api_key, api_secret, "/v5/account/wallet-balance", "GET", params)
    if str(data.get("retCode", -1)) != "0":
        return rows
    for acc in (data.get("result", {}) or {}).get("list", []) or []:
        cfield = acc.get("coin", []) or acc.get("coins", []) or []
        for c in cfield:
            coin = c.get("coin") or c.get("asset") or ""
            rows.append({
                "accountType": "UNIFIED",
                "coin": coin,
                "walletBalance": c.get("walletBalance") or "0",
                "available": c.get("availableToWithdraw") or c.get("walletBalance") or "0",
                "equity": c.get("equity") or "0",
            })
    return rows

def get_instrument_info(symbol, base_url="https://api.bybit.com"):
    try:
        url = f"{base_url}/v5/market/instruments-info"
        resp = requests.get(url, params={"category": "linear", "symbol": symbol}, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if data.get("retCode") == 0:
            info = data["result"]["list"][0]
            lot_filter = info.get("lotSizeFilter", {})
            min_qty = float(lot_filter.get("minOrderQty", 0.01))
            qty_step = float(lot_filter.get("qtyStep", 0.01))
            max_qty = float(lot_filter.get("maxOrderQty", 1000000))
            min_notional = float(lot_filter.get("minNotionalValue", 100.0))
            price_filter = info.get("priceFilter", {})
            min_price = float(price_filter.get("minPrice", 0.001))
            max_price = float(price_filter.get("maxPrice", 1000000))
            tick_size = float(price_filter.get("tickSize", 0.001))
            return {"min_qty": min_qty, "qty_step": qty_step, "max_qty": max_qty, "min_notional": min_notional, "min_price": min_price, "max_price": max_price, "tick_size": tick_size}
        return {"min_qty": 0.01, "qty_step": 0.01, "max_qty": 1000000, "min_notional": 100.0, "min_price": 0.001, "max_price": 1000000, "tick_size": 0.001}
    except Exception as e:
        errors_logger.error(f"Instrument info error: {e}")
        return {"min_qty": 0.01, "qty_step": 0.01, "max_qty": 1000000, "min_notional": 100.0, "min_price": 0.001, "max_price": 1000000, "tick_size": 0.001}

def get_position(api_key, api_secret, base_url, symbol):
    endpoint = "/v5/position/list"
    params = {"category": "linear", "symbol": symbol}
    data = bybit_v5_signed_request(base_url, api_key, api_secret, endpoint, "GET", params)
    if data.get("retCode") == 0:
        positions = data["result"]["list"]
        for pos in positions:
            if pos["symbol"] == symbol:
                size = float(pos["size"])
                avg_price = float(pos["avgPrice"])
                if pos["side"] == "Buy":
                    return size, avg_price
                elif pos["side"] == "Sell":
                    return -size, avg_price
        return 0.0, 0.0
    return 0.0, 0.0

def place_order(api_key, api_secret, base_url, symbol, side, qty=None, price=None, order_type="Market", reduce_only=False):
    """
    Place an order (low-level). This function returns the parsed API response (dict).
    qty may be numeric or string. We will quantize qty using instrument info.
    """
    endpoint = "/v5/order/create"
    params = {
        "category": "linear",
        "symbol": symbol,
        "side": side,
        "orderType": order_type,
    }
    # format qty
    try:
        if qty is None:
            qty_str = "1"
        else:
            # try to get instrument info to quantize qty and price
            info = None
            try:
                info = get_instrument_info(symbol, base_url=base_url) or {}
            except Exception:
                info = {}
            qty_step = Decimal(str(info.get("qty_step", 0.01)))
            min_qty = Decimal(str(info.get("min_qty", 0.01)))
            # convert to Decimal and floor to step
            q_dec = Decimal(str(qty))
            if qty_step > 0:
                steps = (q_dec / qty_step).to_integral_value(rounding=ROUND_FLOOR)
                q_dec = steps * qty_step
            # ensure minimum
            if q_dec < min_qty:
                return {"retCode": -1, "retMsg": f"Qty below min after rounding: {q_dec}"}
            # format string
            places = max(0, -qty_step.as_tuple().exponent) if qty_step != 0 else 8
            qty_str = f"{q_dec:.{places}f}"
    except Exception as e:
        return {"error": f"qty_format_error: {e}"}

    params["qty"] = str(qty_str)
    if order_type == "Limit":
        params["timeInForce"] = "GTC"
        if price is not None:
            params["price"] = str(price)
    elif order_type == "Market":
        params["timeInForce"] = "IOC"
    if reduce_only:
        params["reduceOnly"] = "true"
    data = bybit_v5_signed_request(base_url, api_key, api_secret, endpoint, "POST", params)
    return data

# Decimal helpers & safe order wrapper (UNCHANGED)
def floor_qty_to_step(qty_dec, qty_step):
    try:
        qty = Decimal(qty_dec)
        step = Decimal(qty_step)
        if step == 0:
            return qty.quantize(Decimal("0.00000001"), rounding=ROUND_FLOOR)
        steps = (qty / step).to_integral_value(rounding=ROUND_FLOOR)
        return steps * step
    except Exception:
        return Decimal("0")

def qty_to_str(qty_dec, qty_step):
    try:
        step = Decimal(qty_step)
        places = max(0, -step.as_tuple().exponent)
        q = qty_dec.quantize(step, rounding=ROUND_FLOOR)
        return f"{q:.{places}f}"
    except Exception:
        return str(qty_dec)

def price_to_str(price_dec, tick_size):
    try:
        t = Decimal(tick_size)
        places = max(0, -t.as_tuple().exponent)
        p = Decimal(price_dec).quantize(t, rounding=ROUND_FLOOR)
        return f"{p:.{places}f}"
    except Exception:
        return str(price_dec)

def affordable_qty_from_usdt(api_key, api_secret, base_url, symbol, available_usdt):
    try:
        info = get_instrument_info(symbol, base_url=base_url) or {}
        price = Decimal(str(get_market_price(base_url, symbol)))
        qty_step = Decimal(str(info.get("qty_step", 0.01)))
        min_qty = Decimal(str(info.get("min_qty", 0.01)))
        # keep small buffer
        buffer = max(Decimal("1.0"), available_usdt * Decimal("0.001"))
        usable = max(Decimal("0"), Decimal(available_usdt) - buffer)
        if usable <= 0 or price <= 0:
            return Decimal("0")
        raw_qty = usable / price
        q = floor_qty_to_step(raw_qty, qty_step)
        return q if q >= min_qty else Decimal("0")
    except Exception:
        return Decimal("0")

def safe_place_order(api_key, api_secret, base_url, symbol, side, qty=None, price=None, order_type="Market", reduce_only=False, max_retries=5):
    """
    Safe order placement with retries, exponential backoff and qty reduction.
    Returns API response dict.
    """
    try:
        # prepare initial qty as Decimal
        if qty is None:
            return {"error":"qty_missing"}
        q_dec = Decimal(str(qty))
    except Exception:
        return {"error":"qty_invalid"}

    attempt = 0
    backoff = 1.0
    while attempt < max_retries:
        attempt += 1
        # call low-level place_order which handles formatting
        data = place_order(api_key, api_secret, base_url, symbol, side, qty=q_dec, price=price, order_type=order_type, reduce_only=reduce_only)
        # if dry-run style (some wrappers may return string), accept non-error
        if isinstance(data, dict) and (data.get("retCode") == 0 or data.get("result")):
            return data
        # parse error message
        msg = ""
        if isinstance(data, dict):
            msg = str(data.get("retMsg") or data.get("ret_msg") or data.get("error") or "")
        else:
            msg = str(data)
        # handle common error cases
        if "Qty invalid" in msg or "qty" in msg.lower():
            # reduce qty by half and retry if possible
            info = get_instrument_info(symbol, base_url=base_url)
            q_new = floor_qty_to_step(q_dec * Decimal("0.5"), Decimal(str(info.get('qty_step', 0.01))))
            if q_new > 0 and q_new < q_dec:
                q_dec = q_new
                print("Retrying with reduced qty due to Qty invalid")  # Log to console for now
                time.sleep(backoff)
                backoff = min(backoff*2, 16.0)
                continue
            else:
                return data
        if "not enough" in msg.lower() or "ab not enough" in msg.lower():
            # fetch available and compute affordable qty
            try:
                balances = fetch_balance(api_key, api_secret, base_url, symbol="USDT")
                available = Decimal(str(balances[0]["available"])) if balances else Decimal("0")
                affordable = affordable_qty_from_usdt(api_key, api_secret, base_url, symbol, available)
                if affordable > 0 and affordable < q_dec:
                    q_dec = affordable
                    print("Retrying with affordable qty due to insufficient funds")  # Log
                    time.sleep(backoff)
                    backoff = min(backoff*2, 16.0)
                    continue
                else:
                    return data
            except Exception:
                return data
        # other error: backoff and retry
        time.sleep(backoff + random.random()*0.5)
        backoff = min(backoff*2, 16.0)
    return {"error":"max_retries"}

def get_market_price(base_url, symbol):
    try:
        url = f"{base_url}/v5/market/tickers"
        params = {"category": "linear", "symbol": symbol}
        resp = requests.get(url, params=params, timeout=10)
        j = resp.json()
        return float(j["result"]["list"][0]["lastPrice"])
    except Exception as e:
        errors_logger.error(f"Market price error: {e}")
        return 0.0

# -----------------------
# NEW: Download history from Bybit for BTC/ETH/XRP (kline API, daily)
# -----------------------
def download_bybit_history(symbol, base_url="https://api.bybit.com", limit=2000):
    """Download daily kline from Bybit and save close prices to JSON."""
    try:
        endpoint = "/v5/market/kline"
        params = {
            "category": "linear",
            "symbol": symbol,
            "interval": "D",  # Daily
            "limit": limit
        }
        resp = requests.get(f"{base_url}{endpoint}", params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        if data.get("retCode") == 0:
            klines = data["result"]["list"]
            prices = [float(k[4]) for k in klines if len(k) > 4 and float(k[4]) > 0]  # Close prices
            prices.reverse()  # Oldest first
            fname = f"{symbol.lower().replace('usdt','')}_prices_history.json"
            with open(fname, "w") as f:
                json.dump(prices, f)
            return prices
        else:
            print(f"Ошибка Bybit API для {symbol}: {data.get('retMsg')}")
            return None
    except Exception as e:
        errors_logger.error(f"Download Bybit history error for {symbol}: {e}")
        return None

# -----------------------
# NEW: Download for APEX from CryptoCompare (as original)
# -----------------------
def download_cryptocompare_history(symbol):
    """Download from CryptoCompare for APEX (or fallback)."""
    symbol_map = {"APEXUSDT": "APEX"}
    cc_symbol = symbol_map.get(symbol.upper())
    if cc_symbol is None:
        return None
    try:
        url = f"https://min-api.cryptocompare.com/data/v2/histoday?fsym={cc_symbol}&tsym=USD&limit=2000"
        resp = requests.get(url)
        resp.raise_for_status()
        data = resp.json()
        if 'Data' in data and 'Data' in data['Data']:
            prices = [item['close'] for item in data['Data']['Data'] if 'close' in item and item['close'] > 0]
            fname = f"{symbol.lower().replace('usdt','')}_prices_history.json"
            with open(fname, "w") as f:
                json.dump(prices, f)
            return prices
        else:
            print(f"Ошибка данных для {symbol}: no valid Data")
            return None
    except Exception as e:
        errors_logger.error(f"Download CryptoCompare history error for {symbol}: {e}")
        return None

# -----------------------
# Module Connections
# -----------------------
# Imports: None (self-contained). Exports: All functions above, including download_bybit_history, download_cryptocompare_history.
# Used by: gui.py (for history download), trading_logic.py, gui.py (for balance/connect).
# Config: api_key/secret/base_url in config.json. Per-symbol settings saved in trading_logic.
# Errors to errors.log.