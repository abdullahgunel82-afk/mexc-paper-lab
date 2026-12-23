"""Paper-only forward test. No exchange write capability in the data adapter."""
import os
import sys
import time
import logging
import json
from pathlib import Path
from logging.handlers import RotatingFileHandler
from config import BotConfig
from strategy import build_strategy
from signals import scan
from variant import BOT,BTC_GATE,MIN_VOLUME
from public6 import Public, SYMBOLS, HOUR, ms, utc, process_position
from storage import commit,exclusive
from paper_trader import PaperTrader

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'forward'
def settings():
    return BotConfig(bot_mode='paper',live_trading=False,risk_ack='NO',
        mexc_api_key='',mexc_secret_key='',telegram_bot_token='',telegram_chat_id='',
        symbols=SYMBOLS,strategy_name='profile_c',timeframe='4h',leverage=5,
        paper_initial_balance=1000.,risk_per_trade_pct=.75,max_same_side=3,max_open_positions=4,
        max_daily_loss_pct=5.,taker_fee_pct=.08,slippage_pct=.02,ema_fast=21,ema_slow=55,
        atr_period=14,rsi_period=14,poll_seconds=60)

def note(kind,**fields):
    with (RUN/'events.jsonl').open('a',encoding='utf8') as f:
        print(json.dumps(dict(utc=utc(ms()).isoformat(),kind=kind,**fields),allow_nan=False),file=f)

def tick(client,cfg,strat,book,decisions):
    errors=[]
    for s in SYMBOLS:
        try:
            price=client.quote(s)
            n=len(book.funding_ledger)
            closed=process_position(book,client,s,price,client.times[s])
            for event in book.funding_ledger[n:]:
                note('funding',**event)
            if closed:
                note('closed',**closed)
        except OSError as exc:
            if not isinstance(exc, (ConnectionError,TimeoutError)) and getattr(exc,'errno',None) is not None:
                raise
            errors.append(s+' '+type(exc).__name__)
        except Exception as exc:
            errors.append(s+' '+str(exc)[:160])
    if errors:
        raise ValueError('; '.join(errors))
    prices=client.prices
    now=ms()
    book.risk.update_day(book.equity(prices),utc(now))
    audit={}
    ts,candidates=scan(client,cfg,strat,SYMBOLS,book.seen,now,audit)
    boundary=ts+4*HOUR
    if ms()>=boundary+4*HOUR:
        raise ValueError('Candle changed while scanning')
    for sig in candidates:
        s=sig.symbol
        if ts<book.cooldown.get(s,0):
            audit[s]['result']='cooldown'
            continue
        if ms()-boundary>300000:
            audit[s]['result']='expired'
            continue
        price=client.quote(s)
        quote_time=client.times[s]
        if not boundary<=quote_time<=boundary+300000:
            audit[s]['result']='expired'
            continue
        from dataclasses import replace
        book.seen[s]=ts
        pos=book.open_position(replace(sig,price=price),prices,now=utc(quote_time))
        audit[s]['result']='opened' if pos else 'risk/position/price limit'
        if pos:
            note('opened',**vars(pos))
    for s,d in audit.items():
        d.setdefault('result','hold')
        note('signal',symbol=s,**d)
        decisions[s]=d
        book.seen[s]=ts
    book._save_state()
    if audit:
        commit(RUN/'decisions.json',decisions)

def main():
    RUN.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO,handlers=[RotatingFileHandler(RUN/'bot.log',maxBytes=2000000,backupCount=3,encoding='utf8')],format='%(asctime)s %(levelname)s %(message)s')
    with exclusive(RUN/'paper.lock'):
        stop=RUN/'STOP'
        if stop.exists():
            stop.unlink()
        cfg=settings()
        cfg.validate()
        client=Public()
        strat=build_strategy(cfg.strategy_name,cfg)
        book=PaperTrader(cfg,RUN/'state.json',RUN/'trades.csv')
        decisions=json.loads((RUN/'decisions.json').read_text()) if (RUN/'decisions.json').exists() else {}
        started=utc(ms()).isoformat()
        note('start',bot=BOT,pid=os.getpid(),profile=strat.name)
        cycles=0
        while not stop.exists():
            start=time.monotonic()
            error=None
            try:
                tick(client,cfg,strat,book,decisions)
                cycles+=1
            except Exception as exc:
                error=type(exc).__name__+' '+str(exc)[:220]
                logging.exception('Paper tick failed')
                if isinstance(exc,OSError) and getattr(exc,'errno',None) is not None:
                    raise
            now=ms()
            summary=book.summary(client.prices)
            status=dict(bot=BOT,volume_min=MIN_VOLUME,btc_gate=BTC_GATE,mode='PAPER ONLY',profile=strat.name,pid=os.getpid(),started_utc=started,
                updated_utc=utc(now).isoformat(),ok_cycles=cycles,error=error,
                next_candle_utc=utc((now//(4*HOUR)+1)*4*HOUR).isoformat(),
                prices=client.prices,quote_times=client.times,portfolio=summary,
                positions={s:vars(p) for s,p in book.positions.items()},decisions=decisions)
            commit(RUN/'status.json',status)
            if not error:
                daily=RUN/('daily-'+str(utc(now).date())+'.json')
                d=json.loads(daily.read_text()) if daily.exists() else dict(start_equity=summary['equity'],start_trades=book.total_trades,start_funding=summary['funding_total'])
                d.update(utc=status['updated_utc'],equity=summary['equity'],change=round(summary['equity']-d['start_equity'],4),
                         trades=book.total_trades-d['start_trades'],funding=summary['funding_total']-d['start_funding'])
                commit(daily,d)
            if '--once' in sys.argv:
                if error:raise RuntimeError(error)
                return
            while not stop.exists() and time.monotonic()-start<cfg.poll_seconds:
                time.sleep(1)
        if not cycles and 'status' not in locals():
            return
        status['stopped_utc']=utc(ms()).isoformat()
        commit(RUN/'status.json',status)
        note('stop')

if __name__=='__main__':
    main()
