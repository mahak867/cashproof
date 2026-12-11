"""Synthetic MSME bank statements with ground-truth labels.

Each business has a behaviour profile. Transactions are generated month by month,
then the default label is drawn from a risk score computed from behaviour that is
visible in the statement (bounces, EMI burden, trend, circular flows, cash share,
low balances, size of the request versus balances) plus noise.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .schema import NON_BUSINESS_CREDITS

START = pd.Timestamp("2025-04-01")
PROFILE_MIX = [("healthy", .40), ("seasonal", .15), ("stressed", .15), ("circular_trader", .10),
               ("window_dresser", .08), ("cash_heavy", .07), ("over_leveraged", .05)]
SECTOR_TYPES = {"trading": ["Traders", "Enterprises", "Distributors", "Agencies"],
                "manufacturing": ["Industries", "Engineering Works", "Fabricators", "Polymers"],
                "services": ["Logistics", "Solutions", "Services", "Consultants"],
                "retail": ["Stores", "Mart", "Fashions", "Emporium"],
                "food_processing": ["Foods", "Agro Products", "Masala Works", "Dairy"]}
PREFIX = ["Shree", "Sri", "Sai", "Maa", "Jai", "New", "Royal", "Anand", "Om", "National"]
CORES = ["Ganesh", "Lakshmi", "Venkateshwara", "Balaji", "Krishna", "Sharma", "Gupta", "Reddy", "Patel", "Iyer",
         "Nair", "Mehta", "Jain", "Agarwal", "Verma", "Singh", "Kapoor", "Bhatt", "Desai", "Naidu", "Rao", "Menon",
         "Pillai", "Chopra", "Malhotra", "Joshi", "Kulkarni", "Shetty", "Hegde", "Bansal", "Saxena", "Mishra",
         "Thakur", "Yadav", "Chauhan", "Banerjee", "Ghosh", "Das", "Sen", "Roy", "Mukherjee", "Siddiqui", "Khan",
         "Ansari", "Qureshi", "Fernandes", "DSouza", "Pereira", "Murugan", "Subramanian", "Annapurna", "Mahalakshmi",
         "Durga", "Hanuman", "Vinayaka", "Raghavendra", "Manjunath", "Basavaraj", "Chandra", "Surya"]
CUST_TYPES = ["Kirana", "Medicals", "Hardware", "Electricals", "Textiles", "Provisions", "Wholesale", "Retail",
              "Trading Co", "General Stores", "Mobiles", "Furniture", "Stationers", "Auto Parts", "Bakers"]
SUPP_TYPES = ["Suppliers", "Packaging", "Steel Corp", "Chemicals", "Plastics", "Raw Materials", "Paper Mills",
              "Metals", "Cement Depot", "Grain Merchants", "Oil Mills", "Wire Works"]
LENDERS = ["BAJAJ FINANCE LTD", "TATA CAPITAL", "LENDINGKART", "HDFC BANK LOAN", "FULLERTON INDIA",
           "CLIX CAPITAL", "MUTHOOT FINCORP", "ADITYA BIRLA FINANCE"]
BANKS = ["HDFC", "SBIN", "ICIC", "UTIB", "KKBK", "PUNB", "BARB", "YESB", "IDIB"]
UTILS = ["BESCOM ELECTRICITY BILL", "MSEDCL ELECTRICITY", "TATA POWER BILL", "AIRTEL BROADBAND", "BSNL TELEPHONE"]
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
# hand-picked messy narrations that the rules cannot place (category truth in the second slot)
AMB_CREDIT = ["TRF FROM {n} {nm}", "BY CLG {n}", "PAYMENT RECD {nm}", "FUND TRF {n}", "CREDIT {n} {nm}",
              "MOB BNK TRF/{n}/{ini}"]
AMB_DEBIT = ["TRF TO {n} {nm}", "MISC PMT {n}", "PAYMENT TO {ini}", "DEBIT {n}", "MOB BNK TRF/{n}/{ini}",
             "FUND TRF {nm}"]


class _Biz:
    """Rows and parameters for one business while its statement is being built."""

    def __init__(self, rng, bid, name, sector, profile, used_refs):
        self.rng, self.bid, self.name, self.sector, self.profile = rng, bid, name, sector, profile
        self.rows, self.refs, self.wd_credit, self.ring_credit = [], used_refs, 0.0, 0.0
        self.core = {t.upper() for t in name.split() if t in CORES}

    def ref(self, kind="num", n=12):
        while True:
            r = (str(self.rng.integers(10 ** (n - 1), 10 ** n)) if kind == "num"
                 else "".join(self.rng.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"), n)))
            if r not in self.refs:
                self.refs.add(r); return r

    def add(self, date, narr, debit, credit, cat, cp="", ref="", amb=False):
        self.rows.append(dict(date=pd.Timestamp(date), narration=narr, ref=ref, debit=round(float(debit), 2),
                              credit=round(float(credit), 2), true_category=cat, true_counterparty=cp,
                              is_ambiguous=amb, _seq=len(self.rows)))


def _party(rng, types, avoid):
    while True:
        nm = f"{rng.choice(CORES)} {rng.choice(types)}"
        if not ({t.upper() for t in nm.split()} & avoid):
            return nm.upper()


def _ifsc(rng):
    return f"{rng.choice(BANKS)}0{rng.integers(100000, 999999)}"


def _day(m, d):
    first = START + pd.DateOffset(months=int(m))
    return first + pd.Timedelta(days=int(min(d, first.days_in_month) - 1))


def _rail(b, date, name, amt, side, cat, amb_p=0.0, force_neft=False):
    """One payment narration in a realistic format for the amount and channel.
    For sales credits the category follows the rail (UPI vs NEFT/RTGS)."""
    rng = b.rng
    cr = side == "credit"
    if rng.random() < amb_p:
        narr = str(rng.choice(AMB_CREDIT if cr else AMB_DEBIT)).format(
            n=rng.integers(1000, 99999), nm=name.split()[0], ini="".join(w[0] for w in name.split()[:3]))
        if cat.startswith("sales"):
            cat = "sales_upi" if rng.random() < .5 else "sales_neft_rtgs"
        b.add(date, narr, 0 if cr else amt, amt if cr else 0, cat, name, "", amb=True)
        return
    if not force_neft and amt < 200000 and rng.random() < 0.55:
        ref = b.ref()
        h = name.split()[0].lower()
        narr = f"UPI/{'CR' if cr else 'DR'}/{ref}/{name}/{rng.choice(BANKS)}/{h}@{rng.choice(['ybl', 'oksbi', 'paytm'])}/Payment"
        if cat.startswith("sales"):
            cat = "sales_upi"
        b.add(date, narr, 0 if cr else amt, amt if cr else 0, cat, name, ref)
        return
    rail = "RTGS" if amt >= 200000 else "NEFT"
    ref = b.ref("alnum", 14)
    narr = f"{rail} {'CR' if cr else 'DR'}-{_ifsc(rng)}-{name}-REF {rng.integers(1000, 9999)}"
    if cat.startswith("sales"):
        cat = "sales_neft_rtgs"
    b.add(date, narr, 0 if cr else amt, amt if cr else 0, cat, name, ref)


def _build_business(rng, b: _Biz, scale, months):
    p = b.profile
    avoid = set(b.core)
    cust = [_party(rng, CUST_TYPES, avoid) for _ in range(rng.integers(10, 24))]
    supp = [_party(rng, SUPP_TYPES, avoid) for _ in range(rng.integers(6, 12))]
    cw = 1 / np.arange(1, len(cust) + 1) ** rng.uniform(0.7, 1.4); cw /= cw.sum()
    sw = 1 / np.arange(1, len(supp) + 1) ** 0.8; sw /= sw.sum()
    growth = {"healthy": rng.normal(.012, .008), "stressed": rng.normal(-.035, .01)}.get(p, rng.normal(.004, .01))
    season = np.ones(months)
    if p == "seasonal":
        hot = [6, 7] if rng.random() < .6 else [11, 0]
        season = np.full(months, 0.65); season[hot] = 2.3
    cash_share = {"cash_heavy": rng.uniform(.55, .7)}.get(p, rng.uniform(.03, .14))
    n_emi = {"healthy": rng.choice([0, 1], p=[.55, .45]), "seasonal": rng.choice([0, 1], p=[.6, .4]),
             "stressed": rng.choice([1, 2], p=[.6, .4]), "over_leveraged": rng.integers(3, 6)}.get(p, rng.choice([0, 1], p=[.6, .4]))
    emi_frac = 0.13 if p == "over_leveraged" else rng.uniform(.04, .09)
    lenders = list(rng.choice(LENDERS, n_emi, replace=False)) if n_emi else []
    emi_amt = {l: round(scale * emi_frac * rng.uniform(.8, 1.2), -2) + rng.integers(0, 99) for l in lenders}
    emi_day = {l: int(rng.integers(5, 13)) for l in lenders}
    p_emi_b = {"healthy": .006, "seasonal": .012, "stressed": .0, "over_leveraged": .07}.get(p, .02)
    p_chq_b = {"healthy": .004, "stressed": .0}.get(p, .012)
    sup_ratio = rng.uniform(.64, .76)
    staff, rent = scale * rng.uniform(.06, .1), max(12000, scale * rng.uniform(.025, .045))
    rent = round(rent, -2)
    landlord = _party(rng, ["Properties", "Estates"], avoid)
    owner_rel = _party(rng, ["Brothers", "Family Trust"], set()) if rng.random() < .15 else None
    if owner_rel:
        owner_rel = f"{rng.choice(sorted(b.core))} {rng.choice(['BROTHERS', 'FAMILY TRUST'])}"
    if lenders and rng.random() < .3:  # one loan disbursal early in the period
        b.add(_day(rng.integers(0, 3), 15), f"LOAN DISB {lenders[0]}", 0, round(scale * rng.uniform(1.5, 3), -3),
              "loan_disbursal", lenders[0])
    sales_hist = []
    for m in range(months):
        late = m / max(1, months - 1)
        sales = scale * (1 + growth) ** m * season[m] * rng.lognormal(0, .07)
        sales_hist.append(sales)
        cash_tot = cash_share * sales
        n = int(np.clip(rng.normal(13, 3), 8, 22))
        w = rng.lognormal(0, .6, n); amts = (sales - cash_tot) * w / w.sum()
        for a in amts:
            d = _day(m, rng.integers(1, 29))
            _rail(b, d, str(rng.choice(cust, p=cw)), round(a, 2), "credit", "sales_upi", amb_p=.12)
        if cash_tot > 0:  # cash deposits; cash-heavy businesses split just below reporting thresholds
            if p == "cash_heavy" and rng.random() < .8:
                lo, hi = (45000, 49999) if cash_tot / 47000 <= 6 else (190000, 199999)
                left = cash_tot
                while left > hi:
                    a = rng.uniform(lo, hi); left -= a
                    b.add(_day(m, rng.integers(1, 29)), f"CASH DEPOSIT BY SELF - BRANCH {rng.integers(10, 99)}", 0, round(a, 2), "cash_deposit")
                if left > 500:
                    b.add(_day(m, rng.integers(1, 29)), "CASH DEPOSIT BY SELF - BRANCH", 0, round(left, 2), "cash_deposit")
            else:
                for a in cash_tot * (lambda x: x / x.sum())(rng.lognormal(0, .5, 2)):
                    b.add(_day(m, rng.integers(1, 29)), str(rng.choice(["CASH DEPOSIT BY SELF - BRANCH", f"CASH DEP-CDM {rng.integers(1000, 9999)}"])),
                          0, round(a, 2), "cash_deposit")
        ratio = sup_ratio + (0.15 * late if p == "stressed" else 0)
        ns = int(rng.integers(5, 10)); w = rng.lognormal(0, .5, ns)
        for a in sales * ratio * w / w.sum():
            d, nm = _day(m, rng.integers(1, 29)), str(rng.choice(supp, p=sw))
            if rng.random() < .2:
                no = str(rng.integers(100000, 999999)); b.add(d, f"CHQ PAID-{no}-{nm}", round(a, 2), 0, "supplier_payment", nm, no)
            else:
                _rail(b, d, nm, round(a, 2), "debit", "supplier_payment", amb_p=.12)
        mon = MONTHS[(START.month - 1 + m) % 12]
        b.add(_day(m, rng.integers(1, 6)), f"SALARY {mon} STAFF", round(staff * rng.uniform(.97, 1.03), 2), 0, "salary")
        b.add(_day(m, rng.integers(1, 8)), f"BY TRANSFER RENT SHOP {landlord}" if rng.random() < .5 else f"RENT PAYMENT {landlord}",
              rent, 0, "rent", landlord)
        for u in rng.choice(UTILS, 2, replace=False):
            b.add(_day(m, rng.integers(8, 25)), str(u), round(scale * rng.uniform(.004, .012), 2), 0, "utilities")
        if rng.random() > ({"stressed": .05 + .3 * late}.get(p, .05)):
            no = rng.integers(10 ** 13, 10 ** 14)
            b.add(_day(m, rng.integers(18, 22)), str(rng.choice([f"GST PAYMENT CBDT/CPIN {no}", f"GIB/GSTN/{no}"])),
                  round(sales * rng.uniform(.02, .035), 2), 0, "gst_tax")
        pb = p_emi_b if p != "stressed" else .03 + .3 * late
        for l in lenders:
            if rng.random() < pb:
                b.add(_day(m, emi_day[l]), f"ACH D- RETURN CHGS-{l}", 590.0, 0, "bounce_charge", l)
            else:
                nar = f"ACH D- {l}-EMI-{rng.integers(10 ** 5, 10 ** 6)}" if rng.random() < .6 else f"NACH DR {l} {rng.integers(10 ** 5, 10 ** 6)}"
                b.add(_day(m, emi_day[l]), nar, emi_amt[l], 0, "emi_loan_repayment", l)
        if rng.random() < (p_chq_b if p != "stressed" else .04 + .22 * late):
            no = str(rng.integers(100000, 999999)); amt = round(scale * rng.uniform(.01, .05), 2); d = _day(m, rng.integers(5, 26))
            b.add(d, f"I/W CHQ RETURN - FUNDS INSUFFICIENT {no}", amt, 0, "cheque_return")
            b.add(d, f"CHQ RTN CHGS {no}", 354.0, 0, "bounce_charge", "", no)
        for _ in range(int(rng.integers(2, 4))):
            amt = round(sales * rng.uniform(.015, .03), -2)
            if amt < 20000 and rng.random() < .5:
                b.add(_day(m, rng.integers(1, 29)), f"ATM WDL {rng.integers(10 ** 5, 10 ** 6)}", min(amt, 20000) or 5000, 0, "cash_withdrawal")
            else:
                no = str(rng.integers(100000, 999999)); b.add(_day(m, rng.integers(1, 29)), f"CASH WDL SELF CHQ {no}", amt, 0, "cash_withdrawal", "", no)
        b.add(_day(m, 28), "SMS CHGS", 17.7, 0, "bank_charges")
        if m % 3 == 2:
            b.add(_day(m, 30), "AMC CHGS", 295.0, 0, "bank_charges")
            b.add(_day(m, 30), f"INT.PD:01-{(m - 2) % 12 + 1:02d} TO QTR END", 0, round(scale * rng.uniform(.0008, .002), 2), "interest_received")
        if rng.random() < .15:
            nm = str(rng.choice(supp)); ref = b.ref("alnum", 14)
            b.add(_day(m, rng.integers(3, 27)), f"NEFT CR-{_ifsc(rng)}-{nm}-REFUND CN {rng.integers(100, 999)}", 0,
                  round(scale * rng.uniform(.003, .01), 2), "refund_reversal", nm, ref)
        if owner_rel and m % 2 == 0:
            a = round(sales * rng.uniform(.02, .05), 2)
            _rail(b, _day(m, rng.integers(2, 12)), owner_rel, a, "credit", "related_party_in", force_neft=True)
            b.add(_day(m, rng.integers(15, 27)), f"NEFT DR-{_ifsc(rng)}-{owner_rel}-REF {rng.integers(1000, 9999)}", round(a * rng.uniform(.5, .9), 2), 0,
                  "related_party_out", owner_rel, b.ref("alnum", 14))
    if p == "window_dresser":  # large credit near month end, mostly returned within a week
        for m in (1, 4, 7, 10):
            a = round(float(np.mean(sales_hist)) * rng.uniform(.8, 1.6), 2); ent = _party(rng, ["Enterprises", "Traders"], avoid)
            d = _day(m, 28 + int(rng.integers(0, 3)))
            b.add(d, f"RTGS CR-{_ifsc(rng)}-{ent}-REF {rng.integers(1000, 9999)}", 0, a, "sales_neft_rtgs", ent, b.ref("alnum", 14))
            b.wd_credit += a
            b.add(d + pd.Timedelta(days=int(rng.integers(3, 8))), f"RTGS DR-{_ifsc(rng)}-{ent}-REF {rng.integers(1000, 9999)}", round(a * rng.uniform(.96, .995), 2), 0,
                  "supplier_payment", ent, b.ref("alnum", 14))
    if p == "circular_trader":  # same partner sends money in and takes it back within days
        for _ in range(int(rng.integers(1, 3))):
            ent = _party(rng, ["Trading Co", "Enterprises"], avoid)
            for m in sorted(rng.choice(months, int(rng.integers(5, 10)), replace=False)):
                a = round(scale * rng.uniform(.3, 1.0), 2); d = _day(m, rng.integers(2, 24))
                b.add(d, f"NEFT CR-{_ifsc(rng)}-{ent}-REF {rng.integers(1000, 9999)}", 0, a, "related_party_in", ent, b.ref("alnum", 14))
                b.add(d + pd.Timedelta(days=int(rng.integers(1, 6))), f"NEFT DR-{_ifsc(rng)}-{ent}-REF {rng.integers(1000, 9999)}",
                      round(a * rng.uniform(.97, 1.0), 2), 0, "related_party_out", ent, b.ref("alnum", 14))
                b.ring_credit += a


def _ring_groups(rng, ids, bizs):
    """Cross-business round trips: money goes A->B(->C)->A across the statements of ring members."""
    order = list(rng.permutation(ids))
    groups, i = [], 0
    while i < len(order):
        k = 3 if (len(groups) % 2 == 1 and len(order) - i >= 3) else 2
        grp = order[i:i + k]; i += k
        if len(grp) == 1 and groups:
            groups[-1].append(grp[0])
        elif len(grp) > 1:
            groups.append(grp)
    for grp in groups:
        names = [bizs[g].name.upper() for g in grp]
        for _ in range(int(rng.integers(4, 8))):
            start = int(rng.integers(0, len(grp))); amt = float(bizs[grp[0]].scale) * rng.uniform(.2, .7)
            date = _day(rng.integers(0, 11), rng.integers(2, 24))
            for hop in range(len(grp)):
                u, v = (start + hop) % len(grp), (start + hop + 1) % len(grp)
                amt = round(amt * rng.uniform(.98, 1.0), 2); date = date + pd.Timedelta(days=int(rng.integers(1, 4)))
                ru, rv = rng.integers(1000, 9999), rng.integers(1000, 9999); ref = bizs[grp[u]].ref("alnum", 14)
                bizs[grp[u]].add(date, f"NEFT DR-{_ifsc(rng)}-{names[v]}-REF {ru}", amt, 0, "related_party_out", names[v], ref)
                bizs[grp[v]].add(date, f"NEFT CR-{_ifsc(rng)}-{names[u]}-REF {rv}", 0, amt, "related_party_in", names[u], ref + "X")
                bizs[grp[v]].ring_credit += amt
    return groups


def _finish(b: _Biz, rng, floor_frac, scale):
    df = pd.DataFrame(b.rows).sort_values(["date", "_seq"], kind="stable").reset_index(drop=True)
    cum = (df.credit - df.debit).cumsum()
    start = scale * rng.uniform(.15, .6)
    if floor_frac is not None:  # stressed accounts are left to run into overdraft instead
        start = max(start, floor_frac * scale - cum.min())
    opening = round(float(start), 2)
    df["balance"] = (opening + cum).round(2)
    df.insert(0, "txn_id", [f"{b.bid}-T{i + 1:06d}" for i in range(len(df))])
    df.insert(0, "business_id", b.bid)
    return df.drop(columns="_seq"), opening


def _risk_parts(df, requested, wd_credit=0.0):
    """Behaviour visible in one statement, from ground-truth categories."""
    cr = df[df.credit > 0]
    bus = cr[~cr.true_category.isin(NON_BUSINESS_CREDITS)]
    m = bus.groupby(bus.date.dt.to_period("M")).credit.sum().reindex(pd.period_range(START, periods=12, freq="M"), fill_value=0)
    avg = max(m.mean(), 1)
    abb = max(df.balance.mean(), 1)
    emi = df[df.true_category == "emi_loan_repayment"].debit.sum() / 12
    cust = bus.groupby("true_counterparty").credit.sum().sort_values(ascending=False)
    return dict(
        trend=float(np.polyfit(np.arange(12), m.values, 1)[0] / avg * 100), foir=float(emi / avg),
        bounces=float((df.true_category == "bounce_charge").sum()), chq=float((df.true_category == "cheque_return").sum()),
        circ=float(cr[cr.true_category == "related_party_in"].credit.sum() / max(cr.credit.sum(), 1)),
        cash=float(cr[cr.true_category == "cash_deposit"].credit.sum() / max(bus.credit.sum(), 1)),
        wd=float(wd_credit / max(cr.credit.sum(), 1)), low=float(((df.balance < 0.05 * abb) | (df.balance < 0)).mean()),
        liq=float(abb / avg), ask=float(requested / abb), conc=float(cust.head(5).sum() / max(bus.credit.sum(), 1)),
        gst=float((df.true_category == "gst_tax").sum() / 12))


LATENT_W = dict(b0=-5.3, bounce=.35, chq=.45, foir=3.2, trend=.22, circ=5.0, cash=5.0, wd=5.0, low=1.0, ask=.22, inter=1.2,
                liq=1.5, conc=1.2, gst=2.0, trend_low=.8, cash_hi=1.0)


def latent_logit(p: dict, w=LATENT_W) -> float:
    return float(w["b0"] + w["bounce"] * min(p["bounces"], 8) + w["chq"] * min(p["chq"], 4) + w["foir"] * max(p["foir"] - .2, 0)
                 - w["trend"] * np.clip(p["trend"], -8, 3) + w["circ"] * p["circ"] + w["cash"] * max(p["cash"] - .35, 0)
                 + w["wd"] * p["wd"] + w["low"] * p["low"] + w["ask"] * np.clip(p["ask"] - 2, 0, 5)
                 + w["inter"] * (p["foir"] > .4) * (p["bounces"] >= 2)
                 + w["liq"] * (p["liq"] < .6) + w["conc"] * (p["conc"] > .75) + w["gst"] * (p["gst"] < .75)
                 + w["trend_low"] * (p["trend"] < -2) * (p["low"] > .05) + w["cash_hi"] * (p["cash"] > .5))


def generate(n_businesses=400, months=12, seed=0, noise=0.8):
    rng = np.random.default_rng(seed)
    profs = rng.choice([p for p, _ in PROFILE_MIX], n_businesses, p=[w for _, w in PROFILE_MIX])
    used, names, bizs, refs = set(), [], {}, set()
    for i in range(n_businesses):
        sector = str(rng.choice(list(SECTOR_TYPES)))
        while True:
            nm = f"{rng.choice(PREFIX)} {rng.choice(CORES)} {rng.choice(SECTOR_TYPES[sector])}"
            if nm not in used:
                used.add(nm); break
        bid = f"B{i:04d}"
        b = _Biz(rng, bid, nm, sector, str(profs[i]), refs)
        b.scale = float(np.clip(rng.lognormal(np.log(1_100_000), .6), 2e5, 3e7))
        _build_business(rng, b, b.scale, months)
        bizs[bid] = b
    circ = [bid for bid, b in bizs.items() if b.profile == "circular_trader"]
    _ring_groups(rng, circ, bizs)
    frames, rows = [], []
    for bid, b in bizs.items():
        df, opening = _finish(b, rng, .1 if b.profile != "stressed" else None, b.scale)
        req = max(100000, round(b.scale * rng.uniform(1.5, 5.5), -4))
        parts = _risk_parts(df, req, b.wd_credit)
        z = latent_logit(parts) + rng.normal(0, noise)
        frames.append(df)
        rows.append(dict(business_id=bid, name=b.name, sector=b.sector, profile=b.profile, opening_balance=opening,
                         requested_amount=float(req), defaulted=int(rng.random() < 1 / (1 + np.exp(-z))), latent_risk=round(z, 4), **{f"r_{k}": round(v, 5) for k, v in parts.items()}))
    txns = pd.concat(frames, ignore_index=True)
    return txns, pd.DataFrame(rows)


def inject_tamper(df, kind, seed=0):
    """Return a copy of one business's statement with one tampering edit (balances not repaired)."""
    rng = np.random.default_rng(seed)
    out = df.copy().reset_index(drop=True)
    i = int(rng.integers(1, len(out) - 1))
    if kind == "edit_amount":
        col = "credit" if out.at[i, "credit"] > 0 else "debit"
        out.at[i, col] = round(out.at[i, col] * rng.uniform(1.2, 3.0) + 500, 2)
    elif kind == "delete_row":
        out = out.drop(index=i).reset_index(drop=True)
    elif kind == "edit_balance":
        out.at[i, "balance"] = round(out.at[i, "balance"] + rng.choice([-1, 1]) * rng.uniform(5000, 50000), 2)
    else:
        raise ValueError(kind)
    return out
