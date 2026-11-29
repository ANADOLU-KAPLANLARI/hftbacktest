//! Scenario tests for the fill-model fixes carried by this fork (thin, tick-constrained books).
//!
//! Every scenario uses tick size 1, lot size 1, zero feed latency and a constant order latency of
//! 10 (entry) + 10 (response), so an order submitted at `t` reaches the exchange at `t + 10` and
//! its response reaches the local at `t + 20` (or `exch_ts + 10` for later fills).

use crate::{
    backtest::{
        Backtest,
        DataSource,
        ExchangeKind,
        L2AssetBuilder,
        assettype::LinearAsset,
        data::Data,
        models::{
            CommonFees,
            ConstantLatency,
            QueueModel,
            RiskAdverseQueueModel,
            TradingValueFeeModel,
        },
    },
    depth::HashMapMarketDepth,
    prelude::{Bot, Event, OrdType, Side, Status, TimeInForce},
    types::{
        EXCH_ASK_DEPTH_EVENT,
        EXCH_BID_DEPTH_EVENT,
        EXCH_BUY_TRADE_EVENT,
        EXCH_EVENT,
        EXCH_SELL_TRADE_EVENT,
        Fill,
        LOCAL_EVENT,
    },
};

pub(crate) fn ev(flags: u64, ts: i64, px: f64, qty: f64) -> Event {
    Event {
        ev: flags | LOCAL_EVENT,
        exch_ts: ts,
        local_ts: ts,
        px,
        qty,
        order_id: 0,
        ival: 0,
        fval: 0.0,
    }
}

pub(crate) fn bid(ts: i64, px: f64, qty: f64) -> Event {
    ev(EXCH_BID_DEPTH_EVENT, ts, px, qty)
}

pub(crate) fn ask(ts: i64, px: f64, qty: f64) -> Event {
    ev(EXCH_ASK_DEPTH_EVENT, ts, px, qty)
}

/// A trade where the seller is the aggressor (hits bids, fills resting buys).
pub(crate) fn sell_trade(ts: i64, px: f64, qty: f64) -> Event {
    ev(EXCH_SELL_TRADE_EVENT, ts, px, qty)
}

/// A trade where the buyer is the aggressor (lifts asks, fills resting sells).
pub(crate) fn buy_trade(ts: i64, px: f64, qty: f64) -> Event {
    ev(EXCH_BUY_TRADE_EVENT, ts, px, qty)
}

/// A no-op event that keeps the replay alive until `ts`.
pub(crate) fn tick(ts: i64) -> Event {
    Event {
        ev: EXCH_EVENT | LOCAL_EVENT,
        exch_ts: ts,
        local_ts: ts,
        px: 0.0,
        qty: 0.0,
        order_id: 0,
        ival: 0,
        fval: 0.0,
    }
}

pub(crate) fn build_with<QM>(
    events: Vec<Event>,
    kind: ExchangeKind,
    queue_model: QM,
) -> Backtest<HashMapMarketDepth>
where
    QM: QueueModel<HashMapMarketDepth> + 'static,
{
    build_opts(events, kind, queue_model, false)
}

pub(crate) fn build_opts<QM>(
    events: Vec<Event>,
    kind: ExchangeKind,
    queue_model: QM,
    cancel_before_ack: bool,
) -> Backtest<HashMapMarketDepth>
where
    QM: QueueModel<HashMapMarketDepth> + 'static,
{
    let mut events = events;
    events.push(tick(1_000_000));
    Backtest::builder()
        .add_asset(
            L2AssetBuilder::default()
                .data(vec![DataSource::Data(Data::from_data(&events))])
                .latency_model(ConstantLatency::new(10, 10))
                .asset_type(LinearAsset::new(1.0))
                .fee_model(TradingValueFeeModel::new(CommonFees::new(0.0, 0.0)))
                .queue_model(queue_model)
                .exchange(kind)
                .cancel_before_ack(cancel_before_ack)
                .depth(|| HashMapMarketDepth::new(1.0, 1.0))
                .build()
                .unwrap(),
        )
        .build()
        .unwrap()
}

pub(crate) fn build(events: Vec<Event>, kind: ExchangeKind) -> Backtest<HashMapMarketDepth> {
    build_with(events, kind, RiskAdverseQueueModel::new())
}

/// Advances the backtest to the absolute timestamp `ts`.
pub(crate) fn goto(bt: &mut Backtest<HashMapMarketDepth>, ts: i64) {
    if bt.current_timestamp() == i64::MAX {
        // Upstream needs a priming elapse before the clock holds a real timestamp.
        bt.elapse(0).unwrap();
    }
    let now = bt.current_timestamp();
    assert!(ts >= now, "cannot go back in time: {now} -> {ts}");
    bt.elapse(ts - now).unwrap();
    assert_eq!(bt.current_timestamp(), ts);
}

/// Book: bid 99 x 5, ask 101 x 5.
pub(crate) fn base_book() -> Vec<Event> {
    vec![bid(1, 99.0, 5.0), ask(1, 101.0, 5.0)]
}

// ------------------------------------------------------------------------------------------------
// H1: book crossing fills a resting order in full, whatever traded.
// ------------------------------------------------------------------------------------------------

/// Documents the upstream (default) behaviour that is kept: the opposite best crossing a resting
/// order fills it in full although nothing traded.
#[test]
fn default_partial_fill_exchange_fills_whole_order_on_book_cross() {
    let mut events = base_book();
    events.push(ask(200, 100.0, 3.0)); // best ask moves down onto our buy at 100; no trade
    let mut bt = build(events, ExchangeKind::PartialFillExchange);

    goto(&mut bt, 100);
    bt.submit_buy_order(0, 1, 100.0, 5.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();
    goto(&mut bt, 300);

    let o = bt.orders(0).get(&1).unwrap();
    assert_eq!(o.status, Status::Filled);
    assert_eq!(o.leaves_qty, 0.0);
}

/// Trade-capped mode: the same book cross without any trade leaves the order resting, unfilled.
#[test]
fn trade_capped_book_cross_without_trade_does_not_fill() {
    let mut events = base_book();
    events.push(ask(200, 100.0, 3.0)); // best ask moves down onto our buy at 100; no trade
    let mut bt = build(events, ExchangeKind::TradeCappedPartialFillExchange);

    goto(&mut bt, 100);
    bt.submit_buy_order(0, 1, 100.0, 5.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();
    goto(&mut bt, 300);

    let o = bt.orders(0).get(&1).unwrap();
    assert_eq!(o.status, Status::New);
    assert_eq!(o.leaves_qty, 5.0);
}

/// Trade-capped mode: fills come from trades only, capped by the traded quantity, both at the
/// order price (after the queue ahead, here zero) and through it.
#[test]
fn trade_capped_fills_are_capped_by_traded_quantity() {
    let mut events = base_book();
    events.push(ask(200, 100.0, 3.0)); // cross, no fill
    events.push(sell_trade(400, 100.0, 2.0)); // at our price: fills 2 of 5
    events.push(sell_trade(500, 99.0, 1.0)); // through our price: fills 1, not the rest
    let mut bt = build(events, ExchangeKind::TradeCappedPartialFillExchange);

    goto(&mut bt, 100);
    bt.submit_buy_order(0, 1, 100.0, 5.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();

    goto(&mut bt, 450);
    let o = bt.orders(0).get(&1).unwrap();
    assert_eq!(o.status, Status::PartiallyFilled);
    assert_eq!(o.leaves_qty, 3.0);

    goto(&mut bt, 600);
    let o = bt.orders(0).get(&1).unwrap();
    assert_eq!(o.status, Status::PartiallyFilled);
    assert_eq!(o.leaves_qty, 2.0);
}

/// Trade-capped mode: a trade at our price first consumes the queue ahead.
#[test]
fn trade_capped_trade_at_price_fills_after_queue_ahead() {
    let mut events = base_book();
    events.push(sell_trade(200, 99.0, 4.0)); // 4 of the 5 ahead of us
    events.push(sell_trade(300, 99.0, 3.0)); // 1 ahead, then 2 fill us
    let mut bt = build(events, ExchangeKind::TradeCappedPartialFillExchange);

    goto(&mut bt, 100);
    bt.submit_buy_order(0, 1, 99.0, 5.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();

    goto(&mut bt, 250);
    assert_eq!(bt.orders(0).get(&1).unwrap().leaves_qty, 5.0);
    goto(&mut bt, 350);
    let o = bt.orders(0).get(&1).unwrap();
    assert_eq!(o.status, Status::PartiallyFilled);
    assert_eq!(o.leaves_qty, 3.0);
}

/// Trade-capped mode: one trade is shared by all our resting orders it reaches, most aggressive
/// first, so the total fill never exceeds the traded quantity.
#[test]
fn trade_capped_one_trade_is_shared_between_orders() {
    let mut events = base_book();
    events.push(buy_trade(200, 103.0, 3.0)); // through both sells at 102 and 103
    let mut bt = build(events, ExchangeKind::TradeCappedPartialFillExchange);

    goto(&mut bt, 100);
    bt.submit_sell_order(0, 1, 102.0, 2.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();
    bt.submit_sell_order(0, 2, 103.0, 2.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();
    goto(&mut bt, 300);

    let o1 = bt.orders(0).get(&1).unwrap();
    let o2 = bt.orders(0).get(&2).unwrap();
    assert_eq!(o1.status, Status::Filled);
    // The trade at 103 had 3; 2 went to the better-priced order at 102, the queue at 103 (empty)
    // comes first and then 1 fills order 2.
    assert_eq!(o2.leaves_qty, 1.0);
}

/// Trade-capped mode: a GTC buy crossing the book takes the displayed depth up to its price and
/// rests the remainder instead of filling it at its own price.
#[test]
fn trade_capped_crossing_gtc_rests_the_remainder() {
    let mut bt = build(base_book(), ExchangeKind::TradeCappedPartialFillExchange);

    goto(&mut bt, 100);
    bt.submit_buy_order(0, 1, 101.0, 8.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();
    goto(&mut bt, 300);

    let o = bt.orders(0).get(&1).unwrap();
    assert_eq!(o.status, Status::PartiallyFilled);
    assert_eq!(o.leaves_qty, 3.0);
}

// ------------------------------------------------------------------------------------------------
// H2: executions that do not end in `Filled` never reach the local position and balance.
// ------------------------------------------------------------------------------------------------

/// Book for the taker tests: bid 99 x 5, ask 100 x 3, ask 101 x 2.
fn two_level_ask_book() -> Vec<Event> {
    vec![bid(1, 99.0, 5.0), ask(1, 100.0, 3.0), ask(1, 101.0, 2.0)]
}

/// An IOC larger than the reachable depth executes 3 @ 100 + 2 @ 101 and expires the rest; the
/// local position and balance must hold the executed 5.
#[test]
fn ioc_larger_than_depth_applies_executed_part() {
    let mut bt = build(two_level_ask_book(), ExchangeKind::PartialFillExchange);

    goto(&mut bt, 100);
    bt.submit_buy_order(0, 1, 101.0, 10.0, TimeInForce::IOC, OrdType::Limit, false)
        .unwrap();
    goto(&mut bt, 300);

    assert_eq!(bt.orders(0).get(&1).unwrap().status, Status::Expired);
    let sv = bt.state_values(0);
    assert_eq!(sv.position, 5.0);
    assert_eq!(sv.balance, -(3.0 * 100.0 + 2.0 * 101.0));
    assert_eq!(sv.num_trades, 2);
}

/// A GTC taking two levels then filling the rest at its price: all 4 must reach the position.
#[test]
fn gtc_multi_level_take_applies_every_execution() {
    let mut bt = build(two_level_ask_book(), ExchangeKind::PartialFillExchange);

    goto(&mut bt, 100);
    bt.submit_buy_order(0, 1, 101.0, 4.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();
    goto(&mut bt, 300);

    assert_eq!(bt.orders(0).get(&1).unwrap().status, Status::Filled);
    let sv = bt.state_values(0);
    assert_eq!(sv.position, 4.0);
    assert_eq!(sv.balance, -(3.0 * 100.0 + 1.0 * 101.0));
}

/// A FOK across two levels: both executions reach the position.
#[test]
fn fok_multi_level_applies_every_execution() {
    let mut bt = build(two_level_ask_book(), ExchangeKind::PartialFillExchange);

    goto(&mut bt, 100);
    bt.submit_buy_order(0, 1, 101.0, 5.0, TimeInForce::FOK, OrdType::Limit, false)
        .unwrap();
    goto(&mut bt, 300);

    assert_eq!(bt.orders(0).get(&1).unwrap().status, Status::Filled);
    assert_eq!(bt.position(0), 5.0);
}

/// A resting order partially filled by a trade, then canceled: the partial execution counts once.
#[test]
fn maker_partial_fill_applies_once_then_cancel_keeps_it() {
    let mut events = base_book();
    events.push(sell_trade(200, 100.0, 2.0)); // fills 2 of our 5 at 100 (queue ahead 0)
    let mut bt = build(events, ExchangeKind::PartialFillExchange);

    goto(&mut bt, 100);
    bt.submit_buy_order(0, 1, 100.0, 5.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();
    goto(&mut bt, 300);

    assert_eq!(bt.orders(0).get(&1).unwrap().status, Status::PartiallyFilled);
    assert_eq!(bt.position(0), 2.0);

    bt.cancel(0, 1, false).unwrap();
    goto(&mut bt, 400);
    assert_eq!(bt.orders(0).get(&1).unwrap().status, Status::Canceled);
    let sv = bt.state_values(0);
    assert_eq!(sv.position, 2.0);
    assert_eq!(sv.balance, -200.0);
    assert_eq!(sv.num_trades, 1);
}

/// Trade-capped mode: the displayed depth taken by a crossing GTC reaches the position; the rested
/// remainder does not.
#[test]
fn trade_capped_crossing_gtc_applies_taken_part() {
    let mut bt = build(base_book(), ExchangeKind::TradeCappedPartialFillExchange);

    goto(&mut bt, 100);
    bt.submit_buy_order(0, 1, 101.0, 8.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();
    goto(&mut bt, 300);

    assert_eq!(bt.position(0), 5.0);
    assert_eq!(bt.state_values(0).num_trades, 1);
}

// ------------------------------------------------------------------------------------------------
// H3: the clock starts at the `i64::MAX` sentinel until the first elapse.
// ------------------------------------------------------------------------------------------------

/// The clock holds the first event's timestamp right after build.
#[test]
fn clock_starts_at_first_event() {
    let bt = build(base_book(), ExchangeKind::PartialFillExchange);
    assert_eq!(bt.current_timestamp(), 1);
}

/// An order submitted before any elapse is stamped with the first event's timestamp (upstream:
/// `i64::MAX + entry latency` overflows).
#[test]
fn submit_before_first_elapse_works() {
    let mut bt = build(base_book(), ExchangeKind::PartialFillExchange);
    bt.submit_buy_order(0, 1, 98.0, 1.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();
    bt.elapse(100).unwrap();
    assert_eq!(bt.current_timestamp(), 101);
    let o = bt.orders(0).get(&1).unwrap();
    assert_eq!(o.status, Status::New);
    assert_eq!(o.local_timestamp, 1);
}

/// Waiting for an order response before any elapse does not overflow the clock.
#[test]
fn wait_order_response_before_first_elapse_works() {
    let mut bt = build(base_book(), ExchangeKind::PartialFillExchange);
    bt.wait_order_response(0, 1, 100).unwrap();
    assert_eq!(bt.current_timestamp(), 101);
}

// ------------------------------------------------------------------------------------------------
// H4: a cancel of an order not yet acknowledged is refused.
// ------------------------------------------------------------------------------------------------

/// Default (upstream) behaviour is kept: the cancel is refused while the new order is in flight.
#[test]
fn default_cancel_before_ack_is_refused() {
    let mut bt = build(base_book(), ExchangeKind::PartialFillExchange);
    goto(&mut bt, 100);
    bt.submit_buy_order(0, 1, 98.0, 1.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();
    goto(&mut bt, 101);
    assert!(matches!(
        bt.cancel(0, 1, false),
        Err(crate::backtest::BacktestError::OrderRequestInProcess)
    ));
}

/// Opt-in: a cancel 1 after the send is accepted, reaches the exchange after the new order and
/// cancels it.
#[test]
fn cancel_before_ack_is_queued_behind_the_new_order() {
    let mut bt = build_opts(
        base_book(),
        ExchangeKind::PartialFillExchange,
        RiskAdverseQueueModel::new(),
        true,
    );
    goto(&mut bt, 100);
    bt.submit_buy_order(0, 1, 98.0, 1.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();
    goto(&mut bt, 101);
    bt.cancel(0, 1, false).unwrap();
    goto(&mut bt, 200);
    let o = bt.orders(0).get(&1).unwrap();
    assert_eq!(o.status, Status::Canceled);
    assert_eq!(o.req, Status::None);
}

/// Opt-in: when the new order executes on arrival, the in-flight cancel is rejected and the fill
/// stands.
#[test]
fn cancel_before_ack_loses_the_race_to_a_fill() {
    let mut bt = build_opts(
        base_book(),
        ExchangeKind::PartialFillExchange,
        RiskAdverseQueueModel::new(),
        true,
    );
    goto(&mut bt, 100);
    bt.submit_buy_order(0, 1, 101.0, 2.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();
    goto(&mut bt, 101);
    bt.cancel(0, 1, false).unwrap();
    goto(&mut bt, 200);
    let o = bt.orders(0).get(&1).unwrap();
    assert_eq!(o.status, Status::Filled);
    assert_eq!(o.req, Status::None);
    assert_eq!(bt.position(0), 2.0);
}

// ------------------------------------------------------------------------------------------------
// H5: fills are observable only by polling the order state.
// ------------------------------------------------------------------------------------------------

/// Each execution of a step is recorded once, with id, side, price, quantity, maker flag and
/// timestamps; the record is cleared when the next step starts.
#[test]
fn fills_of_a_step_are_recorded_once() {
    let mut bt = build(two_level_ask_book(), ExchangeKind::PartialFillExchange);

    goto(&mut bt, 100);
    bt.submit_buy_order(0, 7, 101.0, 10.0, TimeInForce::IOC, OrdType::Limit, false)
        .unwrap();
    goto(&mut bt, 300);

    let fills = bt.fills(0);
    assert_eq!(fills.len(), 2);
    assert_eq!(
        fills[0],
        Fill {
            order_id: 7,
            side: Side::Buy,
            price: 100.0,
            qty: 3.0,
            leaves_qty: 7.0,
            maker: false,
            exch_ts: 110,
            local_ts: 120,
        }
    );
    assert_eq!((fills[1].price, fills[1].qty, fills[1].leaves_qty), (101.0, 2.0, 5.0));

    goto(&mut bt, 400);
    assert!(bt.fills(0).is_empty());
}

/// A fill that happens while a cancel is in flight is recorded, then the order is canceled.
#[test]
fn fill_inside_a_cancel_race_is_recorded() {
    let mut events = base_book();
    events.push(sell_trade(200, 100.0, 2.0)); // fills 2 of 5 while our cancel is in flight
    let mut bt = build(events, ExchangeKind::PartialFillExchange);

    goto(&mut bt, 100);
    bt.submit_buy_order(0, 1, 100.0, 5.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();
    goto(&mut bt, 195);
    bt.cancel(0, 1, false).unwrap(); // reaches the exchange at 205
    goto(&mut bt, 300);

    let fills = bt.fills(0);
    assert_eq!(fills.len(), 1);
    assert_eq!((fills[0].qty, fills[0].maker, fills[0].exch_ts), (2.0, true, 200));
    assert_eq!(bt.orders(0).get(&1).unwrap().status, Status::Canceled);
    assert_eq!(bt.position(0), 2.0);
}

// ------------------------------------------------------------------------------------------------
// H6: pro-rata queue model.
// ------------------------------------------------------------------------------------------------

/// End to end in trade-capped mode: our buy joins 4 ahead at 99; half of the level cancels, so 2
/// remain ahead pro rata, and a 3-lot trade fills 1.
#[test]
fn pro_rata_queue_fills_after_cancels_ahead() {
    use crate::backtest::models::ProRataQueueModel;

    let mut events = vec![bid(1, 99.0, 4.0), ask(1, 101.0, 5.0)];
    events.push(bid(200, 99.0, 2.0)); // 2 of the 4 ahead cancel: 4 * (1 - 2/4) = 2 ahead
    events.push(sell_trade(300, 99.0, 3.0)); // 2 ahead, then 1 fills us
    let mut bt = build_with(
        events,
        ExchangeKind::TradeCappedPartialFillExchange,
        ProRataQueueModel::new(),
    );

    goto(&mut bt, 100);
    bt.submit_buy_order(0, 1, 99.0, 5.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();
    goto(&mut bt, 400);
    let o = bt.orders(0).get(&1).unwrap();
    assert_eq!(o.leaves_qty, 4.0);
    assert_eq!(bt.position(0), 1.0);
}
