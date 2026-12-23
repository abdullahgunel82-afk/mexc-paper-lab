"""Konfigurasyon yonetimi (.env dosyasindan guvenli yukleme)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"




def _get_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_list(name: str, default: List[str]) -> List[str]:
    raw = os.getenv(name)
    if not raw or not raw.strip():
        return default
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class BotConfig:
    bot_mode: str = os.getenv("BOT_MODE", "paper").strip().lower()
    live_trading: bool = _get_bool("LIVE_TRADING", False)
    risk_ack: str = os.getenv("I_UNDERSTAND_LIVE_RISK", "NO").strip().upper()

    mexc_api_key: str = os.getenv("MEXC_API_KEY", "").strip()
    mexc_secret_key: str = os.getenv("MEXC_SECRET_KEY", "").strip()

    symbols: List[str] = field(
        default_factory=lambda: _get_list(
            "SYMBOLS",
            [
                "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "XRP/USDT:USDT",
            ],
        )
    )
    strategy_name: str = os.getenv("STRATEGY_NAME", "v4_blend_don40_adx20").strip()
    timeframe: str = os.getenv("TIMEFRAME", "4h").strip()
    leverage: int = int(os.getenv("LEVERAGE", "5"))
    margin_mode: str = os.getenv("MARGIN_MODE", "isolated").strip().lower()

    paper_initial_balance: float = float(os.getenv("PAPER_INITIAL_BALANCE", "1000.0"))

    risk_per_trade_pct: float = float(os.getenv("RISK_PER_TRADE_PCT", "0.75"))
    max_open_positions: int = int(os.getenv("MAX_OPEN_POSITIONS", "4"))
    max_same_side: int = int(os.getenv("MAX_SAME_SIDE", "3"))
    max_daily_loss_pct: float = float(os.getenv("MAX_DAILY_LOSS_PCT", "5.0"))
    maker_fee_pct: float = float(os.getenv("MAKER_FEE_PCT", "0.06"))
    taker_fee_pct: float = float(os.getenv("TAKER_FEE_PCT", "0.08"))
    slippage_pct: float = float(os.getenv("SLIPPAGE_PCT", "0.02"))

    ema_fast: int = int(os.getenv("EMA_FAST", "21"))
    ema_slow: int = int(os.getenv("EMA_SLOW", "55"))
    rsi_period: int = int(os.getenv("RSI_PERIOD", "14"))
    rsi_long_min: float = float(os.getenv("RSI_LONG_MIN", "42"))
    rsi_long_max: float = float(os.getenv("RSI_LONG_MAX", "65"))
    rsi_short_min: float = float(os.getenv("RSI_SHORT_MIN", "35"))
    rsi_short_max: float = float(os.getenv("RSI_SHORT_MAX", "58"))
    atr_period: int = int(os.getenv("ATR_PERIOD", "14"))
    atr_sl_mult: float = float(os.getenv("ATR_SL_MULT", "1.8"))
    atr_tp_mult: float = float(os.getenv("ATR_TP_MULT", "3.0"))

    poll_seconds: int = int(os.getenv("POLL_SECONDS", "60"))
    backtest_limit: int = int(os.getenv("BACKTEST_LIMIT", "1000"))

    telegram_bot_token: str = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    telegram_chat_id: str = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    @property
    def is_live_allowed(self) -> bool:
        return (
            self.live_trading
            and self.risk_ack == "YES"
            and bool(self.mexc_api_key)
            and bool(self.mexc_secret_key)
        )

    def ensure_dirs(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        LOGS_DIR.mkdir(parents=True, exist_ok=True)

    def validate(self) -> None:
        if not (1 <= self.max_same_side <= self.max_open_positions and
                0 < self.max_daily_loss_pct <= 100 and 0 < self.risk_per_trade_pct <= 10
                and 0 <= self.taker_fee_pct < 100 and 0 <= self.slippage_pct < 100):
            raise ValueError("Invalid risk settings")
        if self.leverage < 1 or self.leverage > 125:
            raise ValueError(f"Gecersiz kaldirac degeri: {self.leverage} (1-125 arasi olmali)")
        if self.risk_per_trade_pct <= 0 or self.risk_per_trade_pct > 10:
            raise ValueError("RISK_PER_TRADE_PCT 0 ile 10 arasinda olmalidir.")
        if self.ema_fast >= self.ema_slow:
            raise ValueError("EMA_FAST, EMA_SLOW degerinden kucuk olmalidir.")
        if self.atr_sl_mult <= 0 or self.atr_tp_mult <= 0:
            raise ValueError("ATR carpanlari pozitif olmalidir.")
