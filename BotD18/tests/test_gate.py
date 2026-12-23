from paper6 import settings
from signals import BTC,filter_entry,scan
from variant import BTC_GATE
from strategy import Signal,build_strategy
from unittest.mock import Mock
import unittest,pandas as pd

class Gate(unittest.TestCase):
 def test_mode(self):
  cfg=settings()
  self.assertFalse(cfg.live_trading or cfg.mexc_api_key or cfg.mexc_secret_key)
  self.assertEqual(cfg.bot_mode,'paper')
 def test_threshold(self):
  x=Signal('ETH/USDT:USDT','long',100,95,112)
  self.assertEqual(filter_entry(x,1.799,True).side,'hold')
  self.assertEqual(filter_entry(x,1.8,True),x)
  self.assertEqual(filter_entry(x,2,False).side,'hold' if BTC_GATE else 'long')
  self.assertEqual(filter_entry(Signal(BTC,'long',100),2,False).side,'long')
 def test_short_hold(self):
  for side in ('short','hold'):
   x=Signal('SOL/USDT:USDT',side,100)
   self.assertIs(filter_entry(x,0,False),x)
 def test_partial_restart(self):
  step=14400000
  df=pd.DataFrame(dict(timestamp=[j*step for j in range(260)],open=100.,high=101.,low=99.,close=[100+i*.001 for i in range(260)],volume=10.))
  df.loc[259,['close','volume']]=[1,999999]
  c=Mock()
  c.fetch_ohlcv_df.return_value=df
  c.fetch_funding_rate.return_value=0.
  a={};s='ETH/USDT:USDT'
  scan(c,settings(),build_strategy('profile_c',settings()),[BTC,s],{BTC:258*step},259*step,a)
  self.assertEqual(set(a),{s})
  self.assertEqual(a[s]['volume_ratio'],1)
  if BTC_GATE:self.assertTrue(a[s]['btc_up'])
