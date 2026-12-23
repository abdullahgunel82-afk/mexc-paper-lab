"""One decision per completed candle. Only the preceding 259 bars are visible."""
import math
from dataclasses import replace
from variant import BTC_GATE,MIN_VOLUME
BTC='BTC/USDT:USDT'

def filter_entry(sig, ratio, trend):
    if sig.side!='long':
        return sig
    if not math.isfinite(ratio) or ratio<MIN_VOLUME:
        return replace(sig,side='hold',reason='Hacim < 1,8x')
    if BTC_GATE and sig.symbol!=BTC and not trend:
        return replace(sig,side='hold',reason='BTC EMA200 altinda')
    return sig

TIMEFRAME_MS={"4h":14400000}
from strategy import build_strategy


SIGNAL_BARS = 260


def closed_features(strategy, closed):
    return strategy.add_indicators(closed.iloc[-(SIGNAL_BARS-1):])


def decide(strategy, symbol, features):
    a = features.iloc[-1]
    if not math.isfinite(a["funding_rate"]):
        raise ValueError("Funding unavailable")
    return strategy.evaluate_row(symbol, features.iloc[-2], a), float(a["adx"])


def scan(client, config, strategy, symbols, seen, now_ms, audit=None):
    step = TIMEFRAME_MS[config.timeframe]
    current = now_ms // step * step
    candidates = []
    todo=[sym for sym in symbols if seen.get(sym,-1)<current-step]
    if not todo:
        return current-step,[]
    trend=None
    for sym in ([BTC] if BTC_GATE else [])+[s for s in todo if not BTC_GATE or s!=BTC]:
        d = client.fetch_ohlcv_df(sym, config.timeframe, limit=SIGNAL_BARS)
        if len(d) != SIGNAL_BARS or d.timestamp.iloc[-1] != current or not d.timestamp.diff().iloc[1:].eq(step).all():
            raise ValueError(f"Stale, missing or incomplete candles: {sym}")
        rate = client.fetch_funding_rate(sym) if sym in todo else 0.0
        if rate is None or isinstance(rate, bool) or not math.isfinite(float(rate)):
            raise ValueError(f"Funding unavailable: {sym}")
        closed = d.iloc[:-1].copy()
        prices = closed[["open","high","low","close"]]
        if not ((prices>0) & (prices<float("inf"))).all().all() or not closed.volume.between(0,1e100).all():
            raise ValueError("Invalid candles")
        closed.loc[closed.index[-1], "funding_rate"] = float(rate)
        features = closed_features(strategy, closed)
        last=features.iloc[-1]
        if sym==BTC:
            trend=bool(last['close']>last['ema_trend'])
        if sym not in todo:
            continue
        raw, adx = decide(strategy, sym, features)
        ratio=float(last.volume/last.vol_sma) if last.vol_sma>0 else 0.0
        sig=filter_entry(raw,ratio,trend)
        if audit is not None:
            last=features.iloc[-1]
            audit[sym]=dict(volume_ratio=ratio,btc_up=trend,raw_side=raw.side,candle=current-step,decision=sig.side,reason=sig.reason,
                price=float(sig.price),funding=float(rate),adx=adx,
                er=float(last["er"]),chop=float(last["chop"]))
        if sig.side != "hold":
            candidates.append((adx, sig))
    return current-step, [sig for _,sig in sorted(candidates, key=lambda x:-x[0])]


