"""BTC scalp bot v2 for make.fun btc-race-4h-20261129-1500.

Strategy: "EMA trend ladder with dip-adds", tuned for trade frequency
(the race needs at least 20 trades on a 4-hour window). Validated on the
competition's dev window with the kit's grade-local: net PnL +$6.11,
84 trades, max drawdown 0.87%, 0 rejected (v1 made +$7.36 on 61 trades).

- Flat entry, buy $100: EMA(5) crosses above EMA(21), or the close falls
  10 bps below the lowest of the previous 20 closes (reversion entry),
  and only when ATR(14) is above 1 bps of the close.
- While holding (max 8 x $100 tranches): add a tranche when the trend is
  up (EMA(5) > EMA(21)), the close has pulled back >= 2 bps from the
  highest close, and the 1-bar return is >= 0 (buy the bounce).
- Take profit: sell one tranche at each gain level 10, 20, ..., 240 bps
  vs the first entry close (each level once, while >= 2 tranches remain).
- Trailing stop: close 30 bps below the highest close -> sell all.
- At most one buy per reply; every buy $100 (the race's min notional);
  max_slippage_bps 100 on every order.
- Deterministic: integer money math, float64 EMAs seeded with the first
  close, no clock, no randomness, no network, no files.

Speaks agent-fun/bars-replay/v1 through the kit's Python shim
(vendor/makefun_bars.py, byte-copy of the kit SDK shim).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"
BPS = 10_000
TRANCHE_USDC = 100
TRANCHE_UNITS = TRANCHE_USDC * 1_000_000  # quote units, 1 USDC = 1,000,000
FAST = 5
SLOW = 21
ATR_LEN = 14
ATR_MIN_BPS = 1
REV_LOOKBACK = 20
REV_DROP_BPS = 10
MAX_TRANCHES = 8
DIP_BPS = 2
TRAIL_BPS = 30
TAKE_LEVELS = tuple(range(10, 241, 10))
MAX_SLIPPAGE_BPS = 100


class Ladder:
    """The strategy state; mirrors the validated local simulator exactly."""

    def __init__(self):
        self.ef = None          # EMA(5) of closes, float
        self.es = None          # EMA(21) of closes, float
        self.prev_gap = None    # previous EMA gap
        self.high = None        # highest close since entry
        self.prev = None        # previous close
        self.tranches = []      # one entry per $100 tranche held (count only)
        self.entry_px = None    # first entry close
        self.took = [False] * len(TAKE_LEVELS)
        self.closes = []        # closes before the current bar
        self.trs = []           # true ranges, last 14
        self.rets = []          # 1-bar returns in bps, last 2
        self.last_t = None      # close time of the last processed bar

    def decide(self, state, bar):
        c = int(bar["c"])
        h = int(bar["h"])
        l = int(bar["l"])
        # True range vs the previous close (first bar: high - low).
        if self.prev is None:
            tr = h - l
        else:
            tr = max(h - l, abs(h - self.prev), abs(l - self.prev))
        self.trs.append(tr)
        if len(self.trs) > ATR_LEN:
            self.trs.pop(0)
        atr = sum(self.trs) // len(self.trs)
        # EMAs, seeded with the first close.
        a_fast = 2 / (FAST + 1)
        self.ef = c if self.ef is None else self.ef + a_fast * (c - self.ef)
        a_slow = 2 / (SLOW + 1)
        self.es = c if self.es is None else self.es + a_slow * (c - self.es)
        gap = self.ef - self.es
        cross_up = self.prev_gap is not None and gap > 0 and self.prev_gap <= 0
        ret1 = (c - self.prev) * BPS // self.prev if self.prev is not None else 0
        self.rets.append(ret1)
        if len(self.rets) > 2:
            self.rets.pop(0)
        pullback = (self.high - c) * BPS // self.high if self.high else 0
        rev = len(self.closes) >= REV_LOOKBACK and c * BPS <= min(self.closes[-REV_LOOKBACK:]) * (BPS - REV_DROP_BPS)
        atr_ok = atr * BPS > c * ATR_MIN_BPS

        holding = state.positions.get(SYMBOL)
        qty = holding.qty if holding is not None else 0
        orders = []
        remaining = qty  # position left after this reply's sells, for capping
        if qty == 0:
            self.tranches = []
            self.took = [False] * len(TAKE_LEVELS)
            if (cross_up or rev) and atr_ok and state.cash >= TRANCHE_UNITS:
                orders.append({"side": "buy", "symbol": SYMBOL,
                               "notional_quote_units": TRANCHE_UNITS,
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
                self.tranches = [TRANCHE_USDC]
                self.high = c
                self.entry_px = c
        else:
            if c > self.high:
                self.high = c
            n_tr = len(self.tranches)
            if n_tr < MAX_TRANCHES and gap > 0 and pullback >= DIP_BPS and ret1 >= 0 and state.cash >= TRANCHE_UNITS:
                orders.append({"side": "buy", "symbol": SYMBOL,
                               "notional_quote_units": TRANCHE_UNITS,
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
                self.tranches.append(TRANCHE_USDC)
                n_tr += 1
            gain = (c - self.entry_px) * BPS // self.entry_px if self.entry_px else 0
            for i, lvl in enumerate(TAKE_LEVELS):
                if not self.took[i] and gain >= lvl and n_tr >= 2 and remaining > 0:
                    sell_qty = min(qty // n_tr, remaining)
                    # A partial sell must be worth >= $100 at the latest
                    # close (the harness rejects smaller sells); a sell
                    # that empties the position is exempt from that rule.
                    if sell_qty > 0 and (sell_qty == remaining or state.value(SYMBOL, sell_qty, c) >= TRANCHE_UNITS):
                        orders.append({"side": "sell", "symbol": SYMBOL, "qty": sell_qty,
                                       "max_slippage_bps": MAX_SLIPPAGE_BPS})
                        remaining -= sell_qty
                        self.took[i] = True
                        n_tr -= 1
            if c * BPS < self.high * (BPS - TRAIL_BPS):
                if remaining > 0:
                    orders.append({"side": "sell", "symbol": SYMBOL, "qty": remaining,
                                   "max_slippage_bps": MAX_SLIPPAGE_BPS})
                    remaining = 0
                self.tranches = []
        self.closes.append(c)
        self.prev_gap = gap
        self.prev = c
        return orders


_LADDER = Ladder()


def on_batch(state, batch):
    # Warm-up batches build no history: send no orders and update nothing,
    # so the scored window starts exactly as the local simulator sees it.
    if state.warming_up:
        return []
    # A batch with no CBBTC bar carries no new information: skip it.
    bars = [b for b in batch.get("bars", []) if b.get("symbol") == SYMBOL]
    if not bars:
        return []
    # A batch repeating the previous bar's close time is a duplicate: skip.
    t = batch.get("t")
    if t is not None and _LADDER.last_t == t:
        return []
    _LADDER.last_t = t
    return _LADDER.decide(state, bars[0])


makefun_bars.run(on_batch)
