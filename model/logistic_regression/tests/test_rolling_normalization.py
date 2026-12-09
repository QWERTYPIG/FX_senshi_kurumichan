"""Rolling semantics and causality checks for feature version 2."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from features import apply_rolling_normalization, ROLLING_COLUMNS


def example(values,stock='2330'):
    return pd.DataFrame({'stock_id':stock,'date':pd.date_range('2020-01-01',periods=len(values)),
                         'target':np.arange(len(values)),**{c:values for c in ROLLING_COLUMNS}})


class RollingNormalizationTests(unittest.TestCase):
    def test_minimum_and_trailing_window(self):
        data=example(np.arange(1.,81.))
        actual=apply_rolling_normalization(data)
        self.assertTrue(actual.rolling_intraday.iloc[:19].isna().all())
        for index in [19,59,60,79]:
            window=np.arange(1.,81.)[max(0,index-59):index+1]
            expected=(window[-1]-window.mean())/window.std(ddof=1)
            self.assertAlmostEqual(actual.rolling_intraday.iloc[index],expected)
        for name in ROLLING_COLUMNS:
            self.assertNotIn(name,actual)
            self.assertIn('rolling_'+name,actual)
        pd.testing.assert_series_equal(actual.target,data.target)

    def test_constant_history_is_missing(self):
        actual=apply_rolling_normalization(example(np.ones(80)))
        self.assertTrue(actual.rolling_intraday.isna().all())

    def test_stock_independence_and_unsorted_input(self):
        first=example(np.arange(1.,81.))
        second=example(np.full(80,1000.),'2317')
        combined=pd.concat([first,second]).sample(frac=1,random_state=42)
        actual=apply_rolling_normalization(combined)
        expected=apply_rolling_normalization(first)
        pd.testing.assert_series_equal(actual[actual.stock_id=='2330'].rolling_intraday.reset_index(drop=True),expected.rolling_intraday)
        self.assertTrue(actual[actual.stock_id=='2317'].rolling_intraday.isna().all())

    def test_future_values_do_not_change_past(self):
        first=example(np.arange(1.,81.))
        changed=first.copy()
        changed.loc[60:,list(ROLLING_COLUMNS)]=100000.
        a=apply_rolling_normalization(first)
        b=apply_rolling_normalization(changed)
        pd.testing.assert_frame_equal(a.iloc[:60],b.iloc[:60])


if __name__=='__main__':
    unittest.main()
