"""Futures risk yonetimi: pozisyon boyutlandirma, likidasyon korumasi ve gunluk limit."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from config import BotConfig


@dataclass(frozen=True)
class PositionPlan:
    approved: bool
    reason: str
    qty: float = 0.0            # Base varlik miktari (orn. BTC)
    notional: float = 0.0       # Toplam pozisyon buyuklugu (USDT)
    margin: float = 0.0         # Baglanan teminat (USDT)
    risk_usdt: float = 0.0      # Stop-loss halinde tahmini zarar (USDT)
    est_liquidation: float = 0.0


class RiskManager:
    def __init__(self, config: BotConfig) -> None:
        self.config = config
        self._current_day: Optional[str] = None
        self._day_start_equity: float = 0.0

        self.loss_streak = 0

    def restore_streak(self, value):
        if type(value) is not int or value < 0:
            raise ValueError("Invalid persisted loss streak")
        self.loss_streak = value

    def record_close(self, net):
        if isinstance(net, bool) or not math.isfinite(net):
            raise ValueError("Missing or invalid net PnL")
        self.loss_streak = self.loss_streak + 1 if net < 0 else 0

    @property
    def risk_multiplier(self):
        return 0.5 if self.loss_streak >= 3 else 1.0

    @property
    def entry_risk_pct(self):
        return self.config.risk_per_trade_pct * self.risk_multiplier

    def update_day(self, equity: float, now: Optional[datetime] = None) -> None:
        dt = now or datetime.now(timezone.utc)
        day_key = dt.strftime("%Y-%m-%d")
        if self._current_day != day_key:
            self._current_day = day_key
            self._day_start_equity = equity

    def daily_loss_pct(self, equity: float) -> float:
        if self._day_start_equity <= 0:
            return 0.0
        return ((equity - self._day_start_equity) / self._day_start_equity) * 100.0

    def is_daily_limit_hit(self, equity: float, now: Optional[datetime] = None) -> bool:
        self.update_day(equity, now)
        return self.daily_loss_pct(equity) <= -self.config.max_daily_loss_pct

    def estimate_liquidation_price(self, side: str, entry_price: float, leverage: int) -> float:
        """Isolated margin icin yaklasik likidasyon fiyati (maintenance margin ~%0.5)."""
        buffer = 0.005
        move_pct = max((1.0 / leverage) - buffer, 0.001)
        if side == "long":
            return entry_price * (1.0 - move_pct)
        return entry_price * (1.0 + move_pct)

    def plan_position(
        self,
        side: str,
        entry_price: float,
        stop_loss: float,
        equity: float,
        free_balance: float,
        open_positions_count: int,
        now: Optional[datetime] = None,
    ) -> PositionPlan:
        if side not in ("long", "short") or not all(math.isfinite(x) and x > 0 for x in
            (entry_price, stop_loss, equity, free_balance, self.config.risk_per_trade_pct)):
            return PositionPlan(False, "Invalid risk inputs")
        if open_positions_count >= self.config.max_open_positions:
            return PositionPlan(False, f"Maksimum acik pozisyon limitine ulasildi ({self.config.max_open_positions})")

        if self.is_daily_limit_hit(equity, now):
            return PositionPlan(
                False,
                f"Gunluk zarar limiti asildi ({self.daily_loss_pct(equity):.2f}% <= -{self.config.max_daily_loss_pct:.2f}%)",
            )

        if equity <= 0 or free_balance <= 0 or entry_price <= 0:
            return PositionPlan(False, "Yetersiz bakiye veya gecersiz fiyat")

        stop_dist = abs(entry_price - stop_loss)
        if stop_dist <= 0:
            return PositionPlan(False, "Stop-loss mesafesi sifir olamaz")

        if side == "long" and stop_loss >= entry_price:
            return PositionPlan(False, "LONG icin stop-loss giris fiyatinin altinda olmalidir")
        if side == "short" and stop_loss <= entry_price:
            return PositionPlan(False, "SHORT icin stop-loss giris fiyatinin ustunde olmalidir")

        # Likidasyon korumasi: SL mesafesi tahmini likidasyon mesafesinin %80'ini asmamali
        liq_price = self.estimate_liquidation_price(side, entry_price, self.config.leverage)
        max_safe_dist = abs(entry_price - liq_price) * 0.80
        if stop_dist >= max_safe_dist:
            return PositionPlan(
                False,
                f"Stop-loss kaldiraca ({self.config.leverage}x) gore likidasyona cok yakin "
                f"(SL mesafesi {stop_dist / entry_price * 100:.2f}%, guvenli ust sinir {max_safe_dist / entry_price * 100:.2f}%)",
            )

        # Risk bazli pozisyon boyutlandirma (giris + cikis komisyonunu da hesaba kat)
        fee_roundtrip_pct = (self.config.taker_fee_pct * 2.0) / 100.0
        effective_loss_per_unit = stop_dist + (entry_price * fee_roundtrip_pct)
        risk_usdt = equity * (self.entry_risk_pct / 100.0)
        qty = risk_usdt / effective_loss_per_unit

        notional = qty * entry_price
        margin = notional / self.config.leverage

        # Serbest bakiyenin en fazla %95'ini teminat olarak kullan
        max_margin = free_balance * 0.95
        if margin > max_margin:
            margin = max_margin
            notional = margin * self.config.leverage
            qty = notional / entry_price
            risk_usdt = qty * effective_loss_per_unit

        if notional < 5.0:
            return PositionPlan(False, f"Pozisyon buyuklugu cok kucuk ({notional:.2f} USDT < 5 USDT)")

        return PositionPlan(
            approved=True,
            reason="Onaylandi",
            qty=qty,
            notional=notional,
            margin=margin,
            risk_usdt=risk_usdt,
            est_liquidation=liq_price,
        )
