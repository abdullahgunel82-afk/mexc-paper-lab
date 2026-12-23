"""Public MEXC USDT prices only. No private client, keys or order endpoints."""
import math
import time
from datetime import datetime,timezone
import requests
import pandas as pd

SYMBOLS=[s+'/USDT:USDT' for s in ('BTC','ETH','SOL','XRP')]
HOUR=3600000
def ms():
    return int(time.time()*1000)

def utc(t):
    return datetime.fromtimestamp(t/1000,timezone.utc)

def market(sym):
    if sym not in SYMBOLS:
        raise ValueError('Outside paper universe')
    return sym.split('/')[0]+'_USDT'

class Public:
    def __init__(self):
        self.http=requests.Session()
        self.http.trust_env=False
        self.prices={}
        self.times={}
        self.rates={}

    def get(self,path,**params):
        r=self.http.get('https://api.mexc.com/api/v1/contract/'+path,
                        params=params,timeout=(4,8),allow_redirects=False)
        r.raise_for_status()
        j=r.json()
        if j.get('success') is not True or j.get('code')!=0:
            raise ValueError('MEXC public data error')
        return j['data']

    def quote(self,s):
        k=market(s)
        d=self.get('ticker',symbol=k)
        timestamp=int(d['timestamp'])
        last=float(d['lastPrice'])
        if d['symbol']!=k or abs(timestamp-ms())>30000 or not 0<last<math.inf:
            raise ValueError('Stale quote')
        self.prices[s],self.times[s]=last,timestamp
        return last

    def fetch_funding_rate(self,s):
        k=market(s)
        d=self.get('funding_rate/'+k)
        if d['symbol']!=k or abs(ms()-int(d['timestamp']))>60000:
            raise ValueError('Stale rate')
        if int(d['collectCycle'])!=8 or int(d['nextSettleTime'])% (8*HOUR):
            raise ValueError('Funding schedule changed')
        self.rates[s]=float(d['fundingRate'])
        return self.rates[s]

    def fetch_ohlcv_df(self,s,tf,limit):
        if tf!='4h':
            raise ValueError('4h only')
        current=ms()//(4*HOUR)*14400
        d=self.get('kline/'+market(s),interval='Hour4',start=current-(limit-1)*14400)
        frame=pd.DataFrame(dict(timestamp=[int(t)*1000 for t in d['time']],open=d['realOpen'],
                        high=d['high'],low=d['low'],close=d['close'],volume=d['vol']))
        return frame.sort_values('timestamp').reset_index(drop=True)

    def settlements(self,s,after,until):
        k=market(s)
        cycle=8*HOUR
        due=list(range((after//cycle+1)*cycle,until+1,cycle))
        if not due:
            return []
        rates={}
        for page in range(1,11):
            data=self.get('funding_rate/history',symbol=k,page_num=page,page_size=100)
            for item in data['resultList']:
                ts=int(item['settleTime'])
                if after<ts<=until:
                    rate=float(item['fundingRate'])
                    if item['symbol']!=k or int(item['collectCycle'])!=8 or not math.isfinite(rate):
                        raise ValueError('Unexpected settlement schedule')
                    if ts in rates and rate!=rates[ts]:
                        raise ValueError('Conflicting rate')
                    rates[ts]=rate
            if set(due).issubset(rates) or page>=int(data['totalPage']):
                break
        if sorted(rates)!=due:
            raise ValueError('Awaiting finalized funding history')
        events=[]
        for ts in due:
            sec=ts//1000
            data=self.get('kline/fair_price/'+k,interval='Min1',start=sec-60,end=sec)
            # Last fair price of the minute immediately preceding settlement.
            i=data['time'].index(sec-60)
            events.append((ts,rates[ts],float(data['close'][i])))
        return events

def process_position(book,feed,s,price,timestamp):
    pos=book.positions.get(s)
    if pos is None:
        return
    if not pos.pending_exit:
        book.check_exits(s,price,now=utc(timestamp),defer=True)
    exit_info=pos.pending_exit
    if exit_info:
        exit_time=datetime.fromisoformat(exit_info['at'])
        timestamp=int(exit_time.timestamp()*1000)
    opened=int(datetime.fromisoformat(pos.opened_at).timestamp()*1000)
    after=max(opened,pos.paid_through)
    book.settle(s,feed.settlements(s,after,timestamp),timestamp)
    if exit_info:
        return book.close_position(s,exit_info['price'],exit_info['reason'],now=exit_time)
