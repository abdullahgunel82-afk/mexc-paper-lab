"""MEXC Futures strateji kutuphanesi: v1 baseline + v2 kantitatif stratejiler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Protocol, Type

import numpy as np
import pandas as pd

from config import BotConfig


@dataclass(frozen=True)
class Signal:
    symbol: str
    side: str  # "long" | "short" | "hold"
    price: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    atr: float = 0.0
    rsi: float = 0.0
    ema_fast: float = 0.0
    ema_slow: float = 0.0
    reason: str = ""


class StrategyProtocol(Protocol):
    name: str
    config: BotConfig

    def add_indicators(self, df: pd.DataFrame) -> pd.DataFrame: ...
    def evaluate_row(self, symbol: str, prev: pd.Series, curr: pd.Series) -> Signal: ...
    def generate_signal(self, symbol: str, df: pd.DataFrame, use_closed_candle: bool = True) -> Signal: ...


# ---------------- ORTAK INDIKATORLER (saf pandas/numpy) ---------------- #

def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Wilder ADX, +DI ve -DI hesaplar (trend gucu ve rejim filtresi)."""
    high = df["high"]
    low = df["low"]
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = df["close"].shift(1)

    up_move = high - prev_high
    down_move = prev_low - low

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(
        alpha=1.0 / period, min_periods=period, adjust=False
    ).mean() / atr.replace(0.0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(
        alpha=1.0 / period, min_periods=period, adjust=False
    ).mean() / atr.replace(0.0, np.nan)

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return pd.DataFrame({"adx": adx, "plus_di": plus_di, "minus_di": minus_di}, index=df.index)


def compute_bollinger(close: pd.Series, period: int = 20, std_mult: float = 2.0) -> pd.DataFrame:
    mid = close.rolling(period, min_periods=period).mean()
    std = close.rolling(period, min_periods=period).std(ddof=0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    zscore = (close - mid) / std.replace(0.0, np.nan)
    return pd.DataFrame({"bb_mid": mid, "bb_upper": upper, "bb_lower": lower, "bb_z": zscore}, index=close.index)


def attach_mtf_trend(
    df: pd.DataFrame,
    htf_df: Optional[pd.DataFrame],
    htf_ema_fast: int = 21,
    htf_ema_slow: int = 55,
) -> pd.DataFrame:
    """Ust zaman dilimi trend yonunu look-ahead olmadan baglar (+1 long, -1 short, 0 notr).

    Sadece KAPANMIS ust zaman dilimi mumunu kullanir (shift(1) ile merge_asof).
    """
    out = df.copy().sort_values("timestamp").reset_index(drop=True)
    if htf_df is None or htf_df.empty:
        out["mtf_dir"] = 0
        return out

    h = htf_df[["timestamp", "close"]].copy().sort_values("timestamp").reset_index(drop=True)
    h["h_fast"] = h["close"].ewm(span=htf_ema_fast, adjust=False).mean()
    h["h_slow"] = h["close"].ewm(span=htf_ema_slow, adjust=False).mean()
    h["h_dir"] = np.where(h["h_fast"] > h["h_slow"], 1, np.where(h["h_fast"] < h["h_slow"], -1, 0))
    # Onceki kapanmis ust TF mumu (repaint ve look-ahead onlenir)
    h["mtf_dir"] = h["h_dir"].shift(1).fillna(0).astype(int)

    merged = pd.merge_asof(
        out,
        h[["timestamp", "mtf_dir"]].rename(columns={"timestamp": "htf_ts"}),
        left_on="timestamp",
        right_on="htf_ts",
        direction="backward",
    )
    merged["mtf_dir"] = merged["mtf_dir"].fillna(0).astype(int)
    return merged.drop(columns=["htf_ts"])


def add_common_indicators(df: pd.DataFrame, config: BotConfig) -> pd.DataFrame:
    out = df.copy()
    out["ema_fast"] = out["close"].ewm(span=config.ema_fast, adjust=False).mean()
    out["ema_slow"] = out["close"].ewm(span=config.ema_slow, adjust=False).mean()
    out["ema_trend"] = out["close"].ewm(span=200, adjust=False).mean()
    out["rsi"] = compute_rsi(out["close"], config.rsi_period)
    out["atr"] = compute_atr(out, config.atr_period)
    out["atr_pct"] = (out["atr"] / out["close"].replace(0.0, np.nan)) * 100.0
    out["vol_sma"] = out["volume"].rolling(window=20, min_periods=5).mean()

    adx_df = compute_adx(out, 14)
    out["adx"] = adx_df["adx"]
    out["plus_di"] = adx_df["plus_di"]
    out["minus_di"] = adx_df["minus_di"]

    bb_df = compute_bollinger(out["close"], period=20, std_mult=2.0)
    out["bb_mid"] = bb_df["bb_mid"]
    out["bb_upper"] = bb_df["bb_upper"]
    out["bb_lower"] = bb_df["bb_lower"]
    out["bb_z"] = bb_df["bb_z"]

    # Donchian kanallari (onceki N mumun tepe/dipi — shift(1) ile sifir look-ahead!)
    out["don_high_20"] = out["high"].rolling(20, min_periods=20).max().shift(1)
    out["don_low_20"] = out["low"].rolling(20, min_periods=20).min().shift(1)
    out["don_high_30"] = out["high"].rolling(30, min_periods=30).max().shift(1)
    out["don_low_30"] = out["low"].rolling(30, min_periods=30).min().shift(1)
    out["don_high_40"] = out["high"].rolling(40, min_periods=40).max().shift(1)
    out["don_low_40"] = out["low"].rolling(40, min_periods=40).min().shift(1)
    out["don_mid_20"] = (out["don_high_20"] + out["don_low_20"]) / 2.0

    if "mtf_dir" not in out.columns:
        out["mtf_dir"] = 0
    if "funding_rate" not in out.columns:
        out["funding_rate"] = 0.0
    return out


class BaseStrategy:
    name: str = "base"

    def __init__(self, config: BotConfig) -> None:
        self.config = config

    def add_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        return add_common_indicators(df, self.config)

    def evaluate_row(self, symbol: str, prev: pd.Series, curr: pd.Series) -> Signal:
        raise NotImplementedError

    def generate_signal(self, symbol: str, df: pd.DataFrame, use_closed_candle: bool = True) -> Signal:
        min_bars = max(self.config.ema_slow, self.config.rsi_period, self.config.atr_period, 35) + 5
        if len(df) < min_bars:
            return Signal(
                symbol=symbol,
                side="hold",
                price=float(df["close"].iloc[-1]) if len(df) else 0.0,
                reason=f"Yetersiz mum sayisi ({len(df)} < {min_bars})",
            )
        enriched = self.add_indicators(df)
        idx = -2 if use_closed_candle else -1
        return self.evaluate_row(symbol, enriched.iloc[idx - 1], enriched.iloc[idx])


def _funding_ok(side: str, funding_rate: float, max_abs_funding: float = 0.0008) -> bool:
    """Asiri kalabalik tarafa girisi engelle (orn. funding > %0.08/8s ise yeni long acma)."""
    if np.isnan(funding_rate):
        return True
    if side == "long" and funding_rate > max_abs_funding:
        return False
    if side == "short" and funding_rate < -max_abs_funding:
        return False
    return True


# ---------------- 1) V1 BASELINE: EMA + RSI + ATR ---------------- #

class EmaRsiAtrStrategy(BaseStrategy):
    name = "v1_ema_rsi"

    def evaluate_row(self, symbol: str, prev: pd.Series, curr: pd.Series) -> Signal:
        close = float(curr["close"])
        ema_fast = float(curr["ema_fast"])
        ema_slow = float(curr["ema_slow"])
        rsi = float(curr["rsi"])
        prev_rsi = float(prev["rsi"])
        atr = float(curr["atr"])
        vol = float(curr["volume"])
        vol_sma = float(curr["vol_sma"]) if not np.isnan(curr["vol_sma"]) else 0.0

        if any(np.isnan(x) for x in (ema_fast, ema_slow, rsi, prev_rsi, atr)) or atr <= 0:
            return Signal(symbol=symbol, side="hold", price=close, reason="Yetersiz indikator")

        if vol_sma > 0 and vol < (0.8 * vol_sma):
            return Signal(symbol=symbol, side="hold", price=close, atr=atr, rsi=rsi, reason="Dusuk hacim")

        trend_up = ema_fast > ema_slow
        trend_down = ema_fast < ema_slow
        cross_up = float(prev["ema_fast"]) <= float(prev["ema_slow"]) and trend_up
        cross_down = float(prev["ema_fast"]) >= float(prev["ema_slow"]) and trend_down

        pullback_long = (
            float(prev["low"]) <= float(prev["ema_fast"]) * 1.002
            and close > ema_fast
            and close > float(curr["open"])
        )
        pullback_short = (
            float(prev["high"]) >= float(prev["ema_fast"]) * 0.998
            and close < ema_fast
            and close < float(curr["open"])
        )

        if trend_up and (cross_up or pullback_long) and self.config.rsi_long_min <= rsi <= self.config.rsi_long_max and rsi >= prev_rsi:
            return Signal(
                symbol=symbol, side="long", price=close,
                stop_loss=close - atr * self.config.atr_sl_mult,
                take_profit=close + atr * self.config.atr_tp_mult,
                atr=atr, rsi=rsi, ema_fast=ema_fast, ema_slow=ema_slow,
                reason=f"LONG v1 (RSI={rsi:.1f})",
            )

        if trend_down and (cross_down or pullback_short) and self.config.rsi_short_min <= rsi <= self.config.rsi_short_max and rsi <= prev_rsi:
            return Signal(
                symbol=symbol, side="short", price=close,
                stop_loss=close + atr * self.config.atr_sl_mult,
                take_profit=close - atr * self.config.atr_tp_mult,
                atr=atr, rsi=rsi, ema_fast=ema_fast, ema_slow=ema_slow,
                reason=f"SHORT v1 (RSI={rsi:.1f})",
            )

        return Signal(symbol=symbol, side="hold", price=close, atr=atr, rsi=rsi, reason="Bekle")


# ---------------- 2) V2: EMA + ADX + MTF + FUNDING ---------------- #

class EmaAdxMtfStrategy(BaseStrategy):
    name = "v2_ema_adx_mtf"
    adx_min: float = 20.0
    sl_mult: float = 2.0
    tp_mult: float = 4.0

    def evaluate_row(self, symbol: str, prev: pd.Series, curr: pd.Series) -> Signal:
        close = float(curr["close"])
        ema_fast = float(curr["ema_fast"])
        ema_slow = float(curr["ema_slow"])
        ema_trend = float(curr["ema_trend"])
        rsi = float(curr["rsi"])
        prev_rsi = float(prev["rsi"])
        atr = float(curr["atr"])
        adx = float(curr["adx"])
        mtf = int(curr.get("mtf_dir", 0))
        funding = float(curr.get("funding_rate", 0.0))

        if any(np.isnan(x) for x in (ema_fast, ema_slow, ema_trend, rsi, prev_rsi, atr, adx)) or atr <= 0:
            return Signal(symbol=symbol, side="hold", price=close, reason="Yetersiz indikator")

        # Yatay piyasada ve olu volatilitede islem acma (komisyonu ezmek icin sart!)
        if adx < self.adx_min:
            return Signal(symbol=symbol, side="hold", price=close, atr=atr, rsi=rsi, reason=f"Dusuk ADX ({adx:.1f})")
        if float(curr["atr_pct"]) < 0.25:
            return Signal(symbol=symbol, side="hold", price=close, atr=atr, rsi=rsi, reason="Dusuk volatilite")

        trend_up = ema_fast > ema_slow and close > ema_trend and (mtf >= 0)
        trend_down = ema_fast < ema_slow and close < ema_trend and (mtf <= 0)

        cross_up = float(prev["ema_fast"]) <= float(prev["ema_slow"]) and trend_up
        cross_down = float(prev["ema_fast"]) >= float(prev["ema_slow"]) and trend_down

        pullback_long = (
            float(prev["low"]) <= float(prev["ema_fast"]) * 1.001
            and close > ema_fast
            and close > float(curr["open"])
        )
        pullback_short = (
            float(prev["high"]) >= float(prev["ema_fast"]) * 0.999
            and close < ema_fast
            and close < float(curr["open"])
        )

        if trend_up and (cross_up or pullback_long) and 45 <= rsi <= 68 and rsi > prev_rsi and _funding_ok("long", funding):
            return Signal(
                symbol=symbol, side="long", price=close,
                stop_loss=close - atr * self.sl_mult,
                take_profit=close + atr * self.tp_mult,
                atr=atr, rsi=rsi, ema_fast=ema_fast, ema_slow=ema_slow,
                reason=f"LONG v2 ADX={adx:.1f} MTF={mtf}",
            )

        if trend_down and (cross_down or pullback_short) and 32 <= rsi <= 55 and rsi < prev_rsi and _funding_ok("short", funding):
            return Signal(
                symbol=symbol, side="short", price=close,
                stop_loss=close + atr * self.sl_mult,
                take_profit=close - atr * self.tp_mult,
                atr=atr, rsi=rsi, ema_fast=ema_fast, ema_slow=ema_slow,
                reason=f"SHORT v2 ADX={adx:.1f} MTF={mtf}",
            )

        return Signal(symbol=symbol, side="hold", price=close, atr=atr, rsi=rsi, reason="Bekle")


# ---------------- 3) V2: DONCHIAN / CTA TREND BREAKOUT ---------------- #

class DonchianTrendStrategy(BaseStrategy):
    """Kripto fat-tail trendlerini yakalayan Turtle/CTA tipi Donchian Breakout."""
    name = "v2_donchian_trend"
    adx_min: float = 18.0
    sl_mult: float = 2.0
    tp_mult: float = 5.0
    use_30: bool = False

    def evaluate_row(self, symbol: str, prev: pd.Series, curr: pd.Series) -> Signal:
        close = float(curr["close"])
        atr = float(curr["atr"])
        adx = float(curr["adx"])
        rsi = float(curr["rsi"])
        ema_trend = float(curr["ema_trend"])
        mtf = int(curr.get("mtf_dir", 0))
        funding = float(curr.get("funding_rate", 0.0))
        vol = float(curr["volume"])
        vol_sma = float(curr["vol_sma"]) if not np.isnan(curr["vol_sma"]) else 0.0

        hi_col = "don_high_30" if self.use_30 else "don_high_20"
        lo_col = "don_low_30" if self.use_30 else "don_low_20"
        don_hi = float(curr[hi_col])
        don_lo = float(curr[lo_col])

        if any(np.isnan(x) for x in (don_hi, don_lo, atr, adx, ema_trend)) or atr <= 0:
            return Signal(symbol=symbol, side="hold", price=close, reason="Yetersiz indikator")

        if adx < self.adx_min:
            return Signal(symbol=symbol, side="hold", price=close, atr=atr, rsi=rsi, reason="Dusuk ADX")
        if vol_sma > 0 and vol < vol_sma * 1.1:
            return Signal(symbol=symbol, side="hold", price=close, atr=atr, rsi=rsi, reason="Kirilim hacmi zayif")

        if close > don_hi and close > ema_trend and mtf >= 0 and _funding_ok("long", funding):
            return Signal(
                symbol=symbol, side="long", price=close,
                stop_loss=close - atr * self.sl_mult,
                take_profit=close + atr * self.tp_mult,
                atr=atr, rsi=rsi,
                reason=f"LONG Donchian kirilim (ADX={adx:.1f})",
            )

        if close < don_lo and close < ema_trend and mtf <= 0 and _funding_ok("short", funding):
            return Signal(
                symbol=symbol, side="short", price=close,
                stop_loss=close + atr * self.sl_mult,
                take_profit=close - atr * self.tp_mult,
                atr=atr, rsi=rsi,
                reason=f"SHORT Donchian kirilim (ADX={adx:.1f})",
            )

        return Signal(symbol=symbol, side="hold", price=close, atr=atr, rsi=rsi, reason="Bekle")


# ---------------- 4) V2: BOLLINGER MEAN REVERSION (Yatay Rejim) ---------------- #

class BollingerMeanRevStrategy(BaseStrategy):
    """Yalnizca dusuk ADX (yatay) piyasalarda asiri sapmadan ortalamaya donus."""
    name = "v2_bb_meanrev"
    adx_max: float = 22.0
    z_entry: float = 2.0
    sl_mult: float = 1.8

    def evaluate_row(self, symbol: str, prev: pd.Series, curr: pd.Series) -> Signal:
        close = float(curr["close"])
        prev_close = float(prev["close"])
        atr = float(curr["atr"])
        adx = float(curr["adx"])
        rsi = float(curr["rsi"])
        prev_z = float(prev["bb_z"])
        z = float(curr["bb_z"])
        bb_mid = float(curr["bb_mid"])
        funding = float(curr.get("funding_rate", 0.0))

        if any(np.isnan(x) for x in (atr, adx, rsi, prev_z, z, bb_mid)) or atr <= 0:
            return Signal(symbol=symbol, side="hold", price=close, reason="Yetersiz indikator")

        # Guclu trendde mean-reversion intihar gibidir!
        if adx > self.adx_max:
            return Signal(symbol=symbol, side="hold", price=close, atr=atr, rsi=rsi, reason=f"Trend rejimi ADX={adx:.1f}")
        if float(curr["atr_pct"]) < 0.30:
            return Signal(symbol=symbol, side="hold", price=close, atr=atr, rsi=rsi, reason="Dusuk volatilite")

        # Alt banttan iceri donus -> LONG
        if prev_z <= -self.z_entry and close > prev_close and rsi <= 38 and _funding_ok("long", funding):
            tp = max(bb_mid, close + atr * 2.2)
            return Signal(
                symbol=symbol, side="long", price=close,
                stop_loss=close - atr * self.sl_mult,
                take_profit=tp,
                atr=atr, rsi=rsi,
                reason=f"LONG BB mean-rev (Z={prev_z:.2f}, ADX={adx:.1f})",
            )

        # Ust banttan iceri donus -> SHORT
        if prev_z >= self.z_entry and close < prev_close and rsi >= 62 and _funding_ok("short", funding):
            tp = min(bb_mid, close - atr * 2.2)
            return Signal(
                symbol=symbol, side="short", price=close,
                stop_loss=close + atr * self.sl_mult,
                take_profit=tp,
                atr=atr, rsi=rsi,
                reason=f"SHORT BB mean-rev (Z={prev_z:.2f}, ADX={adx:.1f})",
            )

        return Signal(symbol=symbol, side="hold", price=close, atr=atr, rsi=rsi, reason="Bekle")


# ---------------- 5) V2: ADAPTIF REJIM DEGISTIREN STRATEJI ---------------- #

class RegimeSwitchStrategy(BaseStrategy):
    """Kurumsal yaklasim: ADX >= 22 Trend (Donchian), ADX <= 17 Yatay (BB Mean-Rev), arasi Nakit."""
    name = "v2_regime_switch"

    def __init__(self, config: BotConfig) -> None:
        super().__init__(config)
        self.trend_strat = DonchianTrendStrategy(config)
        self.trend_strat.adx_min = 22.0
        self.range_strat = BollingerMeanRevStrategy(config)
        self.range_strat.adx_max = 17.0

    def evaluate_row(self, symbol: str, prev: pd.Series, curr: pd.Series) -> Signal:
        adx = float(curr.get("adx", np.nan))
        if np.isnan(adx):
            return Signal(symbol=symbol, side="hold", price=float(curr["close"]), reason="Yetersiz ADX")
        if adx >= 22.0:
            return self.trend_strat.evaluate_row(symbol, prev, curr)
        if adx <= 17.0:
            return self.range_strat.evaluate_row(symbol, prev, curr)
        return Signal(symbol=symbol, side="hold", price=float(curr["close"]), rsi=float(curr.get("rsi", 0.0)), reason=f"Notr rejim (ADX={adx:.1f})")


# ---------------- 6) V4 CHAMPION: BLEND DONCHIAN-40 + EMA/RSI + ADX + FUNDING ---------------- #

class BlendDonchianEmaStrategy(BaseStrategy):
    """v4 Sampiyon strateji: Donchian(40) kirilim + EMA(21/55) pullback + EMA(200) + ADX>=20 + Funding filtresi."""
    name = "v4_blend_don40_adx20"
    adx_min: float = 20.0
    vol_mult: float = 1.05
    sl_mult: float = 2.0
    tp_mult: float = 5.0
    max_abs_funding: float = 0.0008

    def evaluate_row(self, symbol: str, prev: pd.Series, curr: pd.Series) -> Signal:
        close = float(curr["close"])
        atr = float(curr["atr"])
        adx = float(curr["adx"])
        ema_trend = float(curr["ema_trend"])
        rsi = float(curr["rsi"])
        vol = float(curr["volume"])
        vol_sma = float(curr["vol_sma"]) if not np.isnan(curr["vol_sma"]) else 0.0
        funding = float(curr.get("funding_rate", 0.0))

        if any(np.isnan(x) for x in (atr, adx, ema_trend)) or atr <= 0:
            return Signal(symbol=symbol, side="hold", price=close, reason="Yetersiz indikator")
        if adx < self.adx_min:
            return Signal(symbol=symbol, side="hold", price=close, atr=atr, rsi=rsi, reason=f"Dusuk ADX ({adx:.1f})")
        if float(curr["atr_pct"]) < 0.25:
            return Signal(symbol=symbol, side="hold", price=close, atr=atr, rsi=rsi, reason="Dusuk volatilite")

        long_ok = close > ema_trend and _funding_ok("long", funding, self.max_abs_funding)
        short_ok = close < ema_trend and _funding_ok("short", funding, self.max_abs_funding)

        side: Optional[str] = None
        tag = ""

        # 1) Donchian-40 kirilim
        don_hi = float(curr.get("don_high_40", np.nan))
        don_lo = float(curr.get("don_low_40", np.nan))
        vol_ok = vol_sma <= 0 or vol >= vol_sma * self.vol_mult
        if vol_ok and not np.isnan(don_hi) and not np.isnan(don_lo):
            if close > don_hi and long_ok:
                side, tag = "long", "Donchian40 kirilim"
            elif close < don_lo and short_ok:
                side, tag = "short", "Donchian40 kirilim"

        # 2) EMA(21/55) kesisim / pullback + RSI momentum
        if side is None:
            ef, es = float(curr["ema_fast"]), float(curr["ema_slow"])
            pef, pes = float(prev["ema_fast"]), float(prev["ema_slow"])
            prsi = float(prev["rsi"])
            if not any(np.isnan(x) for x in (ef, es, pef, pes, rsi, prsi)):
                cross_up = pef <= pes and ef > es
                cross_dn = pef >= pes and ef < es
                pb_up = float(prev["low"]) <= pef * 1.001 and close > ef and close > float(curr["open"])
                pb_dn = float(prev["high"]) >= pef * 0.999 and close < ef and close < float(curr["open"])
                if ef > es and (cross_up or pb_up) and 45 <= rsi <= 68 and rsi > prsi and long_ok:
                    side, tag = "long", "EMA21/55 pullback"
                elif ef < es and (cross_dn or pb_dn) and 32 <= rsi <= 55 and rsi < prsi and short_ok:
                    side, tag = "short", "EMA21/55 pullback"

        if side == "long":
            return Signal(
                symbol=symbol, side="long", price=close,
                stop_loss=close - atr * self.sl_mult,
                take_profit=close + atr * self.tp_mult,
                atr=atr, rsi=rsi,
                reason=f"LONG v4 {tag} (ADX={adx:.1f})",
            )
        if side == "short":
            return Signal(
                symbol=symbol, side="short", price=close,
                stop_loss=close + atr * self.sl_mult,
                take_profit=close - atr * self.tp_mult,
                atr=atr, rsi=rsi,
                reason=f"SHORT v4 {tag} (ADX={adx:.1f})",
            )
        return Signal(symbol=symbol, side="hold", price=close, atr=atr, rsi=rsi, reason="Bekle")


class RegimeBlend(BlendDonchianEmaStrategy):
    def add_indicators(self, df):
        d = super().add_indicators(df)
        c, h, l = d.close, d.high, d.low
        d["er"] = c.diff(10).abs() / c.diff().abs().rolling(10).sum().replace(0, np.nan)
        tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
        span = (h.rolling(14).max()-l.rolling(14).min()).replace(0, np.nan)
        d["chop"] = 100*np.log10(tr.rolling(14).sum()/span)/np.log10(14)
        return d

    def evaluate_row(self, symbol, prev, curr):
        sig = super().evaluate_row(symbol, prev, curr)
        if sig.side == "hold":
            return sig
        def skip(reason):
            return Signal(symbol, "hold", sig.price, reason=reason)
        if not np.isfinite(curr.get("funding_rate", np.nan)):
            return skip("Missing funding")
        if not (curr["er"] >= self.er_min and curr["chop"] < self.chop_max):
            return skip("ER/CHOP")
        high, low, op, close = (curr[k] for k in ("high","low","open","close"))
        long = sig.side == "long"
        level = curr["don_high_40" if long else "don_low_40"]
        crossed = close > level if long else close < level
        if crossed and (curr["vol_sma"] <= 0 or curr["volume"] >= self.vol_mult*curr["vol_sma"]):
            wick = high-max(close,op) if long else min(close,op)-low
            if wick > .30*(high-low):
                return skip("Wick")
        elif (close < (high+low)/2 if long else close > (high+low)/2):
            return skip("Close")
        return sig


class ProfileB(RegimeBlend):
    name, er_min, chop_max = "profile_b", .20, 45


class ProfileC(RegimeBlend):
    name, er_min, chop_max = "profile_c", .22, 46


STRATEGY_REGISTRY: Dict[str, Type[BaseStrategy]] = {
    "profile_b": ProfileB,
    "profile_c": ProfileC,
    "v1_ema_rsi": EmaRsiAtrStrategy,
    "v2_ema_adx_mtf": EmaAdxMtfStrategy,
    "v2_donchian_trend": DonchianTrendStrategy,
    "v2_bb_meanrev": BollingerMeanRevStrategy,
    "v2_regime_switch": RegimeSwitchStrategy,
    "v4_blend_don40_adx20": BlendDonchianEmaStrategy,
}


def build_strategy(name: str, config: BotConfig) -> BaseStrategy:
    cls = STRATEGY_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"Bilinmeyen strateji: {name}. Secenekler: {list(STRATEGY_REGISTRY.keys())}")
    return cls(config)
