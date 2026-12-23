import unittest,tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock
from paper6 import settings
from paper_trader import PaperTrader
from strategy import Signal
from public6 import Public,process_position,utc,HOUR,SYMBOLS

class Funding(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path=Path(d.name)
        self.sym=SYMBOLS[0]
        self.t=1797955200000

    def book(self):
        return PaperTrader(settings(),self.path/'state.json',self.path/'trades.csv')

    def opened(self,side):
        b=self.book()
        pos=b.open_position(Signal(self.sym,side,100,97 if side=='long' else 103,110 if side=='long' else 90),{self.sym:100},now=utc(self.t-1000))
        return b,pos

    def test_long_restart_and_duplicate(self):
        b,p=self.opened('long')
        cash=b.balance
        event=(self.t,.0001,101.)
        b.settle(self.sym,[event,event,(self.t-1000,.02,101),(self.t+1000,.1,100)],self.t)
        b=self.book()
        b.settle(self.sym,[event],self.t)
        self.assertEqual(len(b.funding_ledger),1)
        self.assertAlmostEqual(b.balance,cash-p.qty*.0101)
        out=b.close_position(self.sym,105)
        self.assertAlmostEqual(b.balance-1000,out['net_pnl'],places=4)
        self.assertAlmostEqual(b.realized_pnl,b.balance-1000)

    def test_short_and_backfill(self):
        b,p=self.opened('short')
        cash=b.balance
        b.settle(self.sym,[(self.t+8*HOUR,-.0001,110),(self.t,.0002,100)],self.t+8*HOUR)
        self.assertAlmostEqual(b.balance,cash+.009*p.qty)
        self.assertEqual(len(self.book().funding_ledger),2)

    def test_late_and_frozen_close(self):
        b,p=self.opened('long')
        f=Mock()
        f.settlements.side_effect=ValueError
        with self.assertRaises(ValueError):process_position(b,f,self.sym,96,self.t+3000)
        b=self.book()
        f.settlements.side_effect=None
        f.settlements.return_value=[(self.t,-.0001,100)]
        x=process_position(b,f,self.sym,115,self.t+9*HOUR)
        self.assertEqual(x['exit_reason'],'SL')
        self.assertEqual(x['closed_at'],utc(self.t+3000).isoformat())
        self.assertGreater(x['funding_pnl'],0)
        self.assertAlmostEqual(b.balance-1000,x['net_pnl'],places=4)
        self.assertFalse(self.book().positions)

    def test_missing(self):
        p=Public()
        p.get=Mock(return_value={'resultList':[],'totalPage':1})
        with self.assertRaises(ValueError):p.settlements(self.sym,self.t-1,self.t)
        self.assertEqual(p.settlements(self.sym,self.t,self.t+2),[])

    def test_funding_flips_win(self):
        b,p=self.opened('long')
        b.settle(self.sym,[(self.t,.001,100)],self.t)
        out=b.close_position(self.sym,100.25)
        self.assertGreater(out['gross_pnl']-out['fees'],0)
        self.assertLess(out['net_pnl'],0)
        self.assertEqual(self.book().risk.loss_streak,1)
