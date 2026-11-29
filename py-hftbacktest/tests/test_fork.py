"""Tests of the fork additions exposed in Python (H1 trade-capped exchange, H4 cancel before ack,
H5 per-step fills with H2 position, H6 pro-rata queue). Each test needs the fork build: on upstream
the new BacktestAsset methods and `hbt.fills` do not exist, so every test fails there."""
import numpy as np
from numba import njit

from hftbacktest import (
    BacktestAsset, HashMapMarketDepthBacktest, ROIVectorMarketDepthBacktest,
    event_dtype, DEPTH_EVENT, TRADE_EVENT, BUY_EVENT, SELL_EVENT, EXCH_EVENT, LOCAL_EVENT,
    GTX, LIMIT, CANCELED, FILLED,
)

S = 1_000_000_000
MS = 1_000_000
ENTRY, RESP = 10 * MS, 10 * MS


def feed(rows):
    """rows: (t_ns, kind, side, px, qty); kind 'd' depth, 't' trade (side = aggressor, 1 buy)."""
    arr = np.zeros(len(rows), event_dtype)
    for i, (t, kind, side, px, qty) in enumerate(rows):
        base = EXCH_EVENT | LOCAL_EVENT
        if kind == 'd':
            ev = DEPTH_EVENT | (BUY_EVENT if side == 1 else SELL_EVENT)
        else:
            ev = TRADE_EVENT | (BUY_EVENT if side == 1 else SELL_EVENT)
        arr[i] = (base | ev, t, t, px, qty, 0, 0, 0.0)
    return arr


BOOK = [(1 * S, 'd', 1, 100.0, 4.0), (1 * S, 'd', -1, 101.0, 4.0)]
END = [(100 * S, 'd', -1, 105.0, 1.0)]  # keeps the feed alive to the end of the window


_KEEP = []  # the backtest reads the feed arrays by pointer: keep them alive


def asset(rows, exch, queue, cancel_before_ack=False):
    data = feed(BOOK + rows + END)
    _KEEP.append(data)
    a = BacktestAsset().data([data]).linear_asset(1.0)
    a = a.constant_order_latency(ENTRY, RESP).tick_size(0.5).lot_size(0.1).last_trades_capacity(0)
    a = {'partial': a.partial_fill_exchange, 'capped': a.trade_capped_partial_fill_exchange,
         'nopartial': a.no_partial_fill_exchange}[exch]()
    a = {'risk': a.risk_adverse_queue_model, 'prorata': a.pro_rata_queue_model,
         'prob': lambda: a.power_prob_queue_model3(3.0)}[queue]()
    return a.cancel_before_ack(cancel_before_ack)


@njit
def elapse_fills(hbt, dur):
    rc = hbt.elapse(dur)
    return rc, hbt.fills(0).copy()


def run(a, script):
    """script: list of (time, action) with action(hbt); returns all fills, end position, hbt."""
    hbt = HashMapMarketDepthBacktest([a])
    hbt.elapse(1)  # initialise the clock
    fills = []
    for t, act in script + [(50 * S, None)]:
        while hbt.current_timestamp < t:
            rc, f = elapse_fills(hbt, min(10 * MS, t - hbt.current_timestamp))
            fills.extend(f.tolist())
            assert rc == 0
        if act:
            act(hbt)
    return fills, hbt.position(0), hbt


def buy(oid, px, qty):
    return lambda hbt: hbt.submit_buy_order(0, oid, px, qty, GTX, LIMIT, False)


def test_h1_trade_capped_exchange_does_not_fill_on_book_crossing():
    # the ask side moves down through our resting bid at 100 without any trade
    cross = [(3 * S, 'd', -1, 101.0, 0.0), (3 * S, 'd', -1, 99.5, 5.0)]
    script = [(2 * S, buy(1, 100.0, 1.0))]
    f_partial, pos_p, _ = run(asset(cross, 'partial', 'risk'), script)
    f_capped, pos_c, _ = run(asset(cross, 'capped', 'risk'), script)
    assert sum(r[3] for r in f_partial) > 0 and pos_p > 0      # control: book crossing fills
    assert f_capped == [] and pos_c == 0                        # trade-capped: it does not
    # a trade at the order price fills it once the queue ahead (4) is consumed
    trade = cross + [(4 * S, 't', -1, 100.0, 5.0)]
    f, pos, _ = run(asset(trade, 'capped', 'risk'), script)
    assert len(f) == 1 and abs(f[0][3] - 1.0) < 1e-9 and abs(pos - 1.0) < 1e-9
    assert f[0][2] == 100.0 and f[0][5] is True


def test_h4_cancel_before_ack():
    rows = []
    for flag in (False, True):
        out = {}

        def act(hbt, out=out):
            hbt.submit_buy_order(0, 7, 100.0, 1.0, GTX, LIMIT, False)
            out['rc'] = hbt.cancel(0, 7, False)   # the new order is not acknowledged yet
        _, _, hbt = run(asset(rows, 'partial', 'risk', flag), [(2 * S, act)])
        if not flag:
            assert out['rc'] == 11                  # upstream behaviour: OrderRequestInProcess
        else:
            assert out['rc'] == 0
            assert hbt.orders(0).get(7).status == CANCELED
    # with the option on, a trade that would have filled the order after the cancel changes nothing
    trade = [(2 * S + 100 * MS, 't', -1, 100.0, 9.0)]
    out = {}

    def act2(hbt):
        hbt.submit_buy_order(0, 7, 100.0, 1.0, GTX, LIMIT, False)
        hbt.cancel(0, 7, False)
    f, pos, _ = run(asset(trade, 'partial', 'risk', True), [(2 * S, act2)])
    assert f == [] and pos == 0


def test_h5_fills_record_every_partial_execution_and_h2_position():
    # queue ahead 4: trades 4.5 then 1.0 then 3.0 at 100 give our 2.0-lot order 0.5, 1.0, 0.5
    trades = [(3 * S, 't', -1, 100.0, 4.5), (4 * S, 't', -1, 100.0, 1.0), (5 * S, 't', -1, 100.0, 3.0)]
    f, pos, hbt = run(asset(trades, 'capped', 'risk'), [(2 * S, buy(3, 100.0, 2.0))])
    qty = [r[3] for r in f]
    assert np.allclose(qty, [0.5, 1.0, 0.5]), f
    assert np.allclose([r[4] for r in f], [1.5, 0.5, 0.0])        # leaves_qty after each execution
    assert all(r[0] == 3 and r[1] == 1 and r[5] for r in f)        # order id, side, maker
    assert all(r[7] > r[6] for r in f)                             # local_ts after exch_ts
    assert abs(pos - 2.0) < 1e-9                                   # H2: partials applied to position
    assert hbt.orders(0).get(3).status == FILLED


def test_h5_fills_are_per_step():
    trades = [(3 * S, 't', -1, 100.0, 5.0)]
    hbt = HashMapMarketDepthBacktest([asset(trades, 'capped', 'risk')])
    hbt.elapse(1)
    hbt.elapse(S)  # to t = 2 s
    hbt.submit_buy_order(0, 1, 100.0, 1.0, GTX, LIMIT, False)
    seen = 0
    while hbt.current_timestamp < 4 * S:
        rc, f = elapse_fills(hbt, 10 * MS)
        seen += len(f)
        if len(f):
            rc, f2 = elapse_fills(hbt, 10 * MS)
            assert len(f2) == 0                                    # cleared at the next step
    assert seen == 1


def test_h5_fills_on_roivec_backtest():
    a = asset([(3 * S, 't', -1, 100.0, 5.0)], 'capped', 'risk').roi_lb(90.0).roi_ub(110.0)
    hbt = ROIVectorMarketDepthBacktest([a])
    hbt.elapse(1)
    hbt.elapse(S)  # to t = 2 s
    hbt.submit_buy_order(0, 1, 100.0, 1.0, GTX, LIMIT, False)
    n = 0
    while hbt.current_timestamp < 4 * S:
        rc, f = elapse_fills_roi(hbt, 10 * MS)
        n += len(f)
    assert n == 1


@njit
def elapse_fills_roi(hbt, dur):
    rc = hbt.elapse(dur)
    return rc, hbt.fills(0).copy()


def test_h6_pro_rata_queue_model():
    # level 100: 4 ahead of us, 6 join behind (10), a trade of 2 (front 2, level 8), then 4 of the 8
    # are cancelled: pro rata the front halves to 1; the risk-adverse model keeps 2.
    rows = [(2 * S + 100 * MS, 'd', 1, 100.0, 10.0), (3 * S, 't', -1, 100.0, 2.0),
            (3 * S, 'd', 1, 100.0, 8.0), (4 * S, 'd', 1, 100.0, 4.0), (5 * S, 't', -1, 100.0, 1.5)]
    script = [(2 * S, buy(1, 100.0, 1.0))]
    f_ra, pos_ra, _ = run(asset(rows, 'partial', 'risk'), script)
    f_pr, pos_pr, _ = run(asset(rows, 'partial', 'prorata'), script)
    assert f_ra == [] and pos_ra == 0
    assert len(f_pr) == 1 and abs(f_pr[0][3] - 0.5) < 1e-9 and abs(pos_pr - 0.5) < 1e-9


def test_cancel_before_ack_is_rejected_with_l3_queue_model():
    import pytest
    a = BacktestAsset().data([feed(BOOK + END)]).linear_asset(1.0).constant_order_latency(ENTRY, RESP)
    a = a.tick_size(0.5).lot_size(0.1).no_partial_fill_exchange().l3_fifo_queue_model().cancel_before_ack(True)
    with pytest.raises(ValueError):
        HashMapMarketDepthBacktest([a])
