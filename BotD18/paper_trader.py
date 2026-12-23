"""Kalici durumlu MEXC Futures Paper Trading (simulasyon) motoru."""

from __future__ import annotations

import csv
import json
import math
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from config import BotConfig, DATA_DIR
from risk import RiskManager
from strategy import Signal
from storage import commit, allowed

logger = logging.getLogger(__name__)


@dataclass
class PaperPosition:
    symbol: str
    side: str          # "long" | "short"
    entry_price: float
    qty: float
    margin: float
    leverage: int
    stop_loss: float
    take_profit: float
    liquidation_price: float
    entry_fee: float
    opened_at: str
    reason: str = ""
    funding_pnl: float = 0.
    paid_through: int = 0
    pending_exit: Optional[dict] = None


class PaperTrader:
    def __init__(
        self,
        config: BotConfig,
        state_path: Optional[Path] = None,
        trades_path: Optional[Path] = None,
    ) -> None:
        self.config = config
        self.risk = RiskManager(config)
        self.state_path = state_path or (DATA_DIR / "paper_state.json")
        self.trades_path = trades_path or (DATA_DIR / "paper_trades.csv")
        self.balance: float = config.paper_initial_balance
        self.positions: Dict[str, PaperPosition] = {}
        self.total_trades: int = 0
        self.winning_trades: int = 0
        self.realized_pnl: float = 0.0
        self.funding_ledger = []
        self.seen = {}
        self.cooldown = {}
        self._load_state()

    def _apply_slippage(self, price: float, side: str, is_entry: bool) -> float:
        slip = self.config.slippage_pct / 100.0
        # Alimda fiyat yukari, satimda asagi kayar
        buying = (side == "long" and is_entry) or (side == "short" and not is_entry)
        return price * (1.0 + slip if buying else 1.0 - slip)

    def _fee(self, notional: float) -> float:
        return notional * (self.config.taker_fee_pct / 100.0)

    def used_margin(self) -> float:
        return sum(p.margin for p in self.positions.values())

    def unrealized_pnl(self, price_map: Dict[str, float]) -> float:
        total = 0.0
        for sym, pos in self.positions.items():
            mark = price_map.get(sym, pos.entry_price)
            diff = (mark - pos.entry_price) if pos.side == "long" else (pos.entry_price - mark)
            total += diff * pos.qty
        return total

    def equity(self, price_map: Dict[str, float]) -> float:
        return self.balance + self.used_margin() + self.unrealized_pnl(price_map)

    def open_position(
        self,
        signal: Signal,
        price_map: Dict[str, float],
        now: Optional[datetime] = None,
    ) -> Optional[PaperPosition]:
        if signal.side not in {"long", "short"}:
            return None
        if signal.symbol in self.positions:
            return None
        if signal.stop_loss is None or signal.take_profit is None:
            return None

        ts = now or datetime.now(timezone.utc)
        entry_price = self._apply_slippage(signal.price, signal.side, is_entry=True)
        if not allowed(self.config,{k:v.side for k,v in self.positions.items()},signal,entry_price):
            return None
        eq = self.equity(price_map)
        plan = self.risk.plan_position(
            side=signal.side,
            entry_price=entry_price,
            stop_loss=signal.stop_loss,
            equity=eq,
            free_balance=self.balance,
            open_positions_count=len(self.positions),
            now=ts,
        )
        if not plan.approved:
            logger.info("Islem reddedildi (%s): %s", signal.symbol, plan.reason)
            return None

        entry_fee = self._fee(plan.notional)
        if plan.margin + entry_fee > self.balance:
            logger.info("Yetersiz bakiye (teminat + komisyon): %s", signal.symbol)
            return None

        self.balance -= (plan.margin + entry_fee)
        pos = PaperPosition(
            symbol=signal.symbol,
            side=signal.side,
            entry_price=entry_price,
            qty=plan.qty,
            margin=plan.margin,
            leverage=self.config.leverage,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            liquidation_price=plan.est_liquidation,
            entry_fee=entry_fee,
            opened_at=ts.isoformat(),
            reason=signal.reason,
        )
        self.positions[signal.symbol] = pos
        self._save_state()
        return pos

    def settle(self, symbol, events, until):
        pos = self.positions[symbol]
        opened = int(datetime.fromisoformat(pos.opened_at).timestamp()*1000)
        cutoff = max(opened,pos.paid_through)
        pending = {}
        for timestamp,rate,price in events:
            if not cutoff < timestamp <= until:
                continue
            if not math.isfinite(rate) or not math.isfinite(price) or price<=0:
                raise ValueError("Bad settlement")
            if timestamp in pending and pending[timestamp] != (rate,price):
                raise ValueError("Conflicting settlement")
            pending[timestamp] = rate,price
        if not pending:
            return
        for timestamp,(rate,price) in sorted(pending.items()):
            amount = price*pos.qty*rate*(-1 if pos.side=="long" else 1)
            self.balance += amount
            pos.funding_pnl += amount
            pos.paid_through = timestamp
            self.funding_ledger.append(dict(symbol=symbol,side=pos.side,opened=pos.opened_at,
                timestamp=timestamp,rate=rate,fair_price=price,qty=pos.qty,amount=amount))
        self._save_state()

    def check_exits(
        self,
        symbol: str,
        current_price: float,
        high: Optional[float] = None,
        low: Optional[float] = None,
        now: Optional[datetime] = None,
        defer=False,
    ) -> Optional[dict]:
        pos = self.positions.get(symbol)
        if not pos:
            return None

        hi = high if high is not None else current_price
        lo = low if low is not None else current_price
        exit_reason: Optional[str] = None
        trigger_price: float = current_price

        if pos.side == "long":
            if lo <= pos.liquidation_price:
                exit_reason, trigger_price = "LIQ", pos.liquidation_price
            elif lo <= pos.stop_loss:
                exit_reason, trigger_price = "SL", pos.stop_loss
            elif hi >= pos.take_profit:
                exit_reason, trigger_price = "TP", pos.take_profit
        else:
            if hi >= pos.liquidation_price:
                exit_reason, trigger_price = "LIQ", pos.liquidation_price
            elif hi >= pos.stop_loss:
                exit_reason, trigger_price = "SL", pos.stop_loss
            elif lo <= pos.take_profit:
                exit_reason, trigger_price = "TP", pos.take_profit

        if exit_reason is None:
            return None
        if defer:
            # Freeze the observed trigger while waiting for a finalized funding rate.
            pos.pending_exit=dict(price=current_price,reason=exit_reason,at=now.isoformat())
            self._save_state()
            return pos.pending_exit
        return self.close_position(symbol, trigger_price, exit_reason, now=now)

    def close_position(
        self,
        symbol: str,
        market_price: float,
        reason: str = "MANUAL",
        now: Optional[datetime] = None,
    ) -> Optional[dict]:
        pos = self.positions.pop(symbol, None)
        if not pos:
            return None

        ts = now or datetime.now(timezone.utc)
        exit_price = self._apply_slippage(market_price, pos.side, is_entry=False)
        gross_pnl = (
            (exit_price - pos.entry_price) * pos.qty
            if pos.side == "long"
            else (pos.entry_price - exit_price) * pos.qty
        )
        exit_fee = self._fee(exit_price * pos.qty)
        net_pnl = gross_pnl - pos.entry_fee - exit_fee

        # Isolated margin: kayip baglanan teminati asamaz
        returned = max(0.0, pos.margin + gross_pnl - exit_fee)
        if returned == 0.0:
            net_pnl = -pos.margin - pos.entry_fee
        net_pnl += pos.funding_pnl
        self.balance += returned

        self.risk.record_close(net_pnl)
        self.total_trades += 1
        if net_pnl > 0:
            self.winning_trades += 1
        self.realized_pnl += net_pnl

        record = {
            "symbol": pos.symbol,
            "side": pos.side,
            "leverage": pos.leverage,
            "qty": round(pos.qty, 8),
            "entry_price": round(pos.entry_price, 6),
            "exit_price": round(exit_price, 6),
            "stop_loss": round(pos.stop_loss, 6),
            "take_profit": round(pos.take_profit, 6),
            "gross_pnl": round(gross_pnl, 4),
            "funding_pnl": round(pos.funding_pnl,8),
            "fees": round(pos.entry_fee + exit_fee, 4),
            "net_pnl": round(net_pnl, 4),
            "pnl_on_margin_pct": round((net_pnl / pos.margin) * 100.0, 2) if pos.margin > 0 else 0.0,
            "exit_reason": reason,
            "opened_at": pos.opened_at,
            "closed_at": ts.isoformat(),
            "entry_reason": pos.reason,
        }
        if reason in {"SL","LIQ"}:
            step = 14400000
            self.cooldown[symbol] = int(ts.timestamp()*1000)//step*step+4*step
        self._save_state()
        self._append_trade(record)
        return record

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "funding_ledger": self.funding_ledger,
            "loss_streak": self.risk.loss_streak,
            "seen": self.seen, "cooldown": self.cooldown,
            "day": self.risk._current_day, "start": self.risk._day_start_equity,
            "balance": self.balance,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "realized_pnl": self.realized_pnl,
            "positions": {sym: asdict(pos) for sym, pos in self.positions.items()},
        }
        commit(self.state_path,payload)

    def _load_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.funding_ledger = data.get("funding_ledger",[])
            self.seen = data.get("seen",{})
            self.cooldown = data.get("cooldown",{})
            self.risk._current_day = data.get("day")
            self.risk._day_start_equity = data.get("start",0.)
            self.balance = float(data["balance"])
            self.total_trades = int(data.get("total_trades", 0))
            if "loss_streak" in data:
                self.risk.restore_streak(data["loss_streak"])
            elif self.total_trades:
                with self.trades_path.open(encoding="utf8",newline="") as f:
                    history = list(csv.DictReader(f))
                if len(history) != self.total_trades:
                    raise ValueError("Legacy paper ledger incomplete")
                for row in history:
                    self.risk.record_close(float(row["net_pnl"]))
            if self.risk.loss_streak > self.total_trades:
                raise ValueError("Inconsistent loss streak")
            self.winning_trades = int(data.get("winning_trades", 0))
            self.realized_pnl = float(data.get("realized_pnl", 0.0))
            self.positions = {
                sym: PaperPosition(**pos_dict)
                for sym, pos_dict in data.get("positions", {}).items()
            }
        except Exception as exc:
            raise RuntimeError("Invalid paper state; entries stopped") from exc

    def _append_trade(self, record: dict) -> None:
        self.trades_path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = self.trades_path.exists()
        with self.trades_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(record.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(record)

    def summary(self, price_map: Dict[str, float]) -> dict:
        eq = self.equity(price_map)
        wr = (self.winning_trades / self.total_trades * 100.0) if self.total_trades else 0.0
        return {
            "balance": round(self.balance, 2),
            "funding_total": round(sum(e["amount"] for e in self.funding_ledger),8),
            "used_margin": round(self.used_margin(), 2),
            "unrealized_pnl": round(self.unrealized_pnl(price_map), 2),
            "equity": round(eq, 2),
            "realized_pnl": round(self.realized_pnl, 2),
            "total_trades": self.total_trades,
            "win_rate_pct": round(wr, 2),
            "loss_streak": self.risk.loss_streak,
            "next_risk_pct": self.risk.entry_risk_pct,
            "open_positions": len(self.positions),
        }
