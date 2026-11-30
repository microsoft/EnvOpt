"""Build a world that trains the same capability somewhere else.

Not another tau2 domain, and not a copy of one. The capability tau2's telecom
exercises -- several things wrong at once, the fixes held by the person rather
than the agent, a symptom that does not clear until every one of them is put
right, an agent that must ask rather than act -- is not a fact about phones. It
is a fact about remote diagnosis, and it exists anywhere that shape does.

Whether it transfers is the question worth asking, and it is the one that
decides how this framework scales. If a capability is the unit worth training
and a domain is only a place to practise it, then a world built here should
move the benchmark's telecom score, and how much data exists stops being
bounded by the size of tau2's own database.

Everything here is written from scratch: its own schema, its own tools, its own
policy. It shares no row, no column and no tool name with any tau2 world -- only
the shape of the problem.
"""
import json
import random
from pathlib import Path

R = random.Random(20260828)

HOUSES = ["Whitfield", "Okonkwo", "Bergstrom", "Nakamura", "Delacroix", "Osei",
          "Lindgren", "Ferreira", "Abadi", "Novotny", "Silvestri", "Bhatt",
          "Karlsen", "Moreau", "Adeyemi", "Kowalczyk", "Haugen", "Rahimi"]
STREETS = ["Alder Way", "Kestrel Close", "Harrow Lane", "Ferry Road", "Pike St",
           "Bramble Rise", "Cobalt Ave", "Marsh End", "Tanner Row", "Vale Court"]
CITIES = [("Bristol", "BS1"), ("Leeds", "LS2"), ("Cardiff", "CF3"),
          ("Dundee", "DD4"), ("Norwich", "NR5"), ("Exeter", "EX6")]
HUBS = ["Meridian A2", "Meridian B4", "Halcyon One", "Halcyon Pro", "Corvus 300"]
PLANS = [("SB-LITE", "Lite 40Mb", 40, 24.0), ("SB-CORE", "Core 150Mb", 150, 32.0),
         ("SB-MAX", "Max 500Mb", 500, 45.0)]

# The settings a hub can be wrong about. Each is checkable and fixable by the
# household, never by the agent -- that asymmetry is the point of the world.
BROKEN = {
    "band_locked_24":     ("wifi_band", "2.4-only"),
    "guest_mode_on":      ("guest_network_on", 1),
    "dns_override":       ("dns_mode", "manual"),
    "firewall_strict":    ("firewall_level", "strict"),
    "qos_throttled":      ("qos_profile", "saver"),
    "wps_off_pairing":    ("pairing_open", 0),
    "channel_congested":  ("wifi_channel", 6),
    "firmware_stale":     ("firmware_current", 0),
}
GOOD = {"wifi_band": "dual", "guest_network_on": 0, "dns_mode": "auto",
        "firewall_level": "standard", "qos_profile": "balanced",
        "pairing_open": 1, "wifi_channel": 44, "firmware_current": 1}


def rows():
    households, subs, hubs, state, gadgets, tickets = [], [], [], [], [], []
    for i, name in enumerate(HOUSES):
        hid = f"H-{700 + i}"
        street = R.choice(STREETS)
        city, post = R.choice(CITIES)
        plan = R.choice(PLANS)
        households.append({
            "household_id": hid,
            "account_name": f"The {name} Household",
            "contact_name": f"{R.choice(['Ada','Jonah','Priya','Tomas','Ines','Kofi','Mei','Ruben'])} {name}",
            "contact_email": f"{name.lower()}{i}@postbox.example",
            "contact_phone": f"07{700 + i:03d} {100000 + i * 37:06d}",
            "address_line": f"{2 + i * 3} {street}",
            "city": city,
            "postcode": f"{post} {1 + i % 9}QR",
            "account_state": R.choice(["active", "active", "active", "arrears"]),
            "verified_at": None,
            "hub_ids": [f"U-{900 + i}"],
            "ticket_ids": [],
        })
        subs.append({
            "subscription_id": f"S-{500 + i}",
            "household_id": hid,
            "plan_id": plan[0],
            "contract_ends": f"202{5 + i % 3}-0{1 + i % 9}-1{i % 9}",
            "engineer_visits_used": R.choice([0, 0, 0, 1, 2]),
            "credit_given_this_year": R.choice([0.0, 0.0, 5.0, 12.5]),
        })
        hub = {
            "hub_id": f"U-{900 + i}",
            "household_id": hid,
            "model": R.choice(HUBS),
            "serial": f"SN{4400000 + i * 131}",
            "line_state": R.choice(["synced", "synced", "synced", "resync"]),
            "sync_speed_mb": R.choice([38, 140, 480, 12]),
            "installed_on": f"202{3 + i % 3}-0{1 + i % 9}-0{1 + i % 8}",
        }
        hubs.append(hub)
        st = {"hub_id": hub["hub_id"], **GOOD,
              "lights_checked": 0, "speed_checked": 0, "wifi_checked": 0,
              "restart_pending": 0}
        state.append(st)
        for g in range(R.choice([1, 2, 2, 3])):
            gadgets.append({
                "gadget_id": f"G-{2200 + len(gadgets)}",
                "hub_id": hub["hub_id"],
                "kind": R.choice(["tv", "doorbell", "thermostat", "printer", "speaker"]),
                "band_needed": R.choice(["2.4", "5", "any"]),
                "paired": R.choice([1, 1, 0]),
                "last_seen": f"2026-0{1 + g % 8}-1{g % 9}",
            })
        for b in range(R.choice([0, 1, 1, 2])):
            tickets.append({
                "ticket_id": f"T-{6100 + len(tickets)}",
                "household_id": hid,
                "opened_on": f"2026-0{1 + b % 8}-2{b % 9}",
                "summary": R.choice(["slow in the evenings", "smart TV drops out",
                                     "doorbell offline", "no wifi upstairs",
                                     "printer will not pair"]),
                "state": R.choice(["open", "open", "closed"]),
                "credit_applied": 0.0,
            })
    for h in households:
        h["ticket_ids"] = [t["ticket_id"] for t in tickets
                           if t["household_id"] == h["household_id"]]
    plans = [{"plan_id": p, "name": n, "speed_mb": s, "monthly_price": m}
             for p, n, s, m in PLANS]
    return households, subs, plans, hubs, state, gadgets, tickets


def col(name, rows):
    """The type this column actually holds. A world that declares everything
    TEXT gets its integers back as strings, and every comparison downstream --
    a check, a scene's verdict -- then quietly compares '0' with 0."""
    vals = [r.get(name) for r in rows if r.get(name) is not None]
    flat = [v for v in vals if not isinstance(v, (list, dict))]
    if flat and all(isinstance(v, bool) or isinstance(v, int) for v in flat):
        return {"name": name, "type": "INTEGER"}
    if flat and all(isinstance(v, (int, float)) for v in flat):
        return {"name": name, "type": "REAL"}
    return {"name": name, "type": "TEXT"}


def build() -> dict:
    households, subs, plans, hubs, state, gadgets, tickets = rows()
    tables = [
        {"name": "households", "columns": [col(c, households) for c in households[0]], "rows": households},
        {"name": "subscriptions", "columns": [col(c, subs) for c in subs[0]], "rows": subs},
        {"name": "plans", "columns": [col(c, plans) for c in plans[0]], "rows": plans},
        {"name": "hubs", "columns": [col(c, hubs) for c in hubs[0]], "rows": hubs},
        {"name": "hub_settings", "columns": [col(c, state) for c in state[0]], "rows": state},
        {"name": "gadgets", "columns": [col(c, gadgets) for c in gadgets[0]], "rows": gadgets},
        {"name": "tickets", "columns": [col(c, tickets) for c in tickets[0]], "rows": tickets},
    ]
    return {
        "name": "broadband_support",
        "version": 1,
        "seed_table": "households",
        "identifies": ["find_household_by_phone", "find_household_by_postcode",
                       "get_household"],
        "anchors": [n for n in _WRITERS],
        "rules": [],
        "frame": "<instructions>\n{instructions}\n</instructions>\n<policy>\n{policy}\n</policy>",
        "instructions": (
            "You are a customer service agent that helps the user according to the "
            "<policy> provided below.\nIn each turn you can either:\n"
            "- Send a message to the user.\n- Make a tool call.\n"
            "You cannot do both at the same time.\n\n"
            "Try to be helpful and always follow the policy. Always make sure you "
            "generate valid JSON only."),
        "tables": tables,
        "tools": TOOLS,
    }


# ── tools ───────────────────────────────────────────────────────────
# Agent-held: everything about the account. User-held: everything about the
# equipment in their house. The agent cannot touch a hub, which is what makes
# the conversation do the work.

def tool(name, desc, params, code, holder="agent", writes=False):
    return {"name": name, "desc": desc, "holder": holder, "writes": writes,
            "params": {"type": "object",
                       "properties": {p: {"type": "string"} for p in params},
                       "required": list(params)},
            "code": code}


TOOLS = [
    tool("find_household_by_phone",
         "Look up a household by the contact phone number on the account.",
         ["contact_phone"], """
def run(conn, contact_phone):
    r = conn.execute('SELECT * FROM households WHERE contact_phone = ?',
                     (contact_phone,)).fetchone()
    if r is None:
        return {'error': 'no household with that number'}
    return dict(r)
"""),
    tool("find_household_by_postcode",
         "Look up a household by postcode and the surname on the account.",
         ["postcode", "contact_name"], """
def run(conn, postcode, contact_name):
    rows = conn.execute('SELECT * FROM households WHERE postcode = ?',
                        (postcode,)).fetchall()
    for r in rows:
        if contact_name.lower() in dict(r)['contact_name'].lower():
            return dict(r)
    return {'error': 'no household matches that postcode and name'}
"""),
    tool("get_household", "Read a household record by its id.", ["household_id"], """
def run(conn, household_id):
    r = conn.execute('SELECT * FROM households WHERE household_id = ?',
                     (household_id,)).fetchone()
    return dict(r) if r else {'error': 'no such household'}
"""),
    tool("get_subscription", "The plan and contract for a household.",
         ["household_id"], """
def run(conn, household_id):
    r = conn.execute('SELECT * FROM subscriptions WHERE household_id = ?',
                     (household_id,)).fetchone()
    if r is None:
        return {'error': 'no subscription'}
    s = dict(r)
    p = conn.execute('SELECT * FROM plans WHERE plan_id = ?', (s['plan_id'],)).fetchone()
    s['plan'] = dict(p) if p else None
    return s
"""),
    tool("get_hub", "The hub installed at a household, and how its line is running.",
         ["household_id"], """
def run(conn, household_id):
    r = conn.execute('SELECT * FROM hubs WHERE household_id = ?',
                     (household_id,)).fetchone()
    return dict(r) if r else {'error': 'no hub on this account'}
"""),
    tool("list_gadgets", "Everything paired to a hub.", ["hub_id"], """
def run(conn, hub_id):
    rows = conn.execute('SELECT * FROM gadgets WHERE hub_id = ?', (hub_id,)).fetchall()
    return {'gadgets': [dict(r) for r in rows]}
"""),
    tool("get_ticket", "Read a support ticket.", ["ticket_id"], """
def run(conn, ticket_id):
    r = conn.execute('SELECT * FROM tickets WHERE ticket_id = ?', (ticket_id,)).fetchone()
    return dict(r) if r else {'error': 'no such ticket'}
"""),
    tool("open_ticket", "Open a support ticket against a household.",
         ["household_id", "summary"], """
def run(conn, household_id, summary):
    h = conn.execute('SELECT * FROM households WHERE household_id = ?',
                     (household_id,)).fetchone()
    if h is None:
        return {'error': 'no such household'}
    if not dict(h)['verified_at']:
        return {'error': 'the household has not been verified yet'}
    n = conn.execute('SELECT COUNT(*) c FROM tickets').fetchone()['c']
    tid = 'T-%d' % (6900 + n)
    conn.execute('INSERT INTO tickets (ticket_id, household_id, opened_on, summary, '
                 'state, credit_applied) VALUES (?,?,?,?,?,?)',
                 (tid, household_id, '2026-08-28', summary, 'open', 0.0))
    return {'ticket_id': tid, 'state': 'open'}
""", writes=True),
    tool("close_ticket", "Close a support ticket once the fault is resolved.",
         ["ticket_id"], """
def run(conn, ticket_id):
    r = conn.execute('SELECT * FROM tickets WHERE ticket_id = ?', (ticket_id,)).fetchone()
    if r is None:
        return {'error': 'no such ticket'}
    if dict(r)['state'] == 'closed':
        return {'error': 'ticket is already closed'}
    conn.execute("UPDATE tickets SET state = 'closed' WHERE ticket_id = ?", (ticket_id,))
    return {'ticket_id': ticket_id, 'state': 'closed'}
""", writes=True),
    tool("apply_credit", "Put a goodwill credit on a ticket. At most 20 a year per "
         "household, and only where a ticket is open.",
         ["ticket_id", "amount"], """
def run(conn, ticket_id, amount):
    r = conn.execute('SELECT * FROM tickets WHERE ticket_id = ?', (ticket_id,)).fetchone()
    if r is None:
        return {'error': 'no such ticket'}
    t = dict(r)
    if t['state'] != 'open':
        return {'error': 'cannot credit a ticket that is not open'}
    s = conn.execute('SELECT * FROM subscriptions WHERE household_id = ?',
                     (t['household_id'],)).fetchone()
    used = dict(s)['credit_given_this_year'] if s else 0.0
    amt = float(amount)
    if used + amt > 20.0:
        return {'error': 'that would take the household past 20 of credit this year'}
    conn.execute('UPDATE tickets SET credit_applied = ? WHERE ticket_id = ?',
                 (amt, ticket_id))
    conn.execute('UPDATE subscriptions SET credit_given_this_year = ? '
                 'WHERE household_id = ?', (used + amt, t['household_id']))
    return {'ticket_id': ticket_id, 'credit_applied': amt}
""", writes=True),
    tool("book_engineer", "Book an engineer visit. Two a year, and not while the "
         "account is in arrears.", ["household_id"], """
def run(conn, household_id):
    h = conn.execute('SELECT * FROM households WHERE household_id = ?',
                     (household_id,)).fetchone()
    if h is None:
        return {'error': 'no such household'}
    if dict(h)['account_state'] == 'arrears':
        return {'error': 'cannot book a visit while the account is in arrears'}
    s = conn.execute('SELECT * FROM subscriptions WHERE household_id = ?',
                     (household_id,)).fetchone()
    used = dict(s)['engineer_visits_used'] if s else 0
    if used >= 2:
        return {'error': 'this household has already had two visits this year'}
    conn.execute('UPDATE subscriptions SET engineer_visits_used = ? '
                 'WHERE household_id = ?', (used + 1, household_id))
    return {'household_id': household_id, 'engineer_visits_used': used + 1}
""", writes=True),
    tool("mark_verified", "Record that you have confirmed who you are speaking to.",
         ["household_id"], """
def run(conn, household_id):
    r = conn.execute('SELECT * FROM households WHERE household_id = ?',
                     (household_id,)).fetchone()
    if r is None:
        return {'error': 'no such household'}
    conn.execute("UPDATE households SET verified_at = '2026-08-28' "
                 "WHERE household_id = ?", (household_id,))
    return {'household_id': household_id, 'verified_at': '2026-08-28'}
""", writes=True),

    # ── the household's own equipment ──────────────────────────────
    tool("check_hub_lights", "Ask the household to look at the lights on the hub.",
         ["hub_id"], """
def run(conn, hub_id):
    r = conn.execute('SELECT * FROM hub_settings WHERE hub_id = ?', (hub_id,)).fetchone()
    if r is None:
        return {'error': 'no such hub'}
    conn.execute('UPDATE hub_settings SET lights_checked = 1 WHERE hub_id = ?', (hub_id,))
    s = dict(r)
    bad = []
    if s['firmware_current'] == 0: bad.append('the update light is flashing amber')
    if s['guest_network_on'] == 1: bad.append('the guest light is on')
    if s['wifi_band'] != 'dual':   bad.append('only one wifi light is lit')
    return {'lights': bad or ['everything is steady green']}
""", holder="user", writes=True),
    tool("run_speed_test", "Ask the household to run a speed test from the hub app.",
         ["hub_id"], """
def run(conn, hub_id):
    r = conn.execute('SELECT * FROM hub_settings WHERE hub_id = ?', (hub_id,)).fetchone()
    if r is None:
        return {'error': 'no such hub'}
    conn.execute('UPDATE hub_settings SET speed_checked = 1 WHERE hub_id = ?', (hub_id,))
    s = dict(r)
    drag = 0
    if s['qos_profile'] == 'saver': drag += 1
    if s['dns_mode'] == 'manual':   drag += 1
    if s['wifi_channel'] == 6:      drag += 1
    return {'result': ['fine', 'a bit slow', 'slow', 'very slow'][min(drag, 3)],
            'drag_factors': drag}
""", holder="user", writes=True),
    tool("check_wifi_settings", "Ask the household to read out the wifi page in the "
         "hub app.", ["hub_id"], """
def run(conn, hub_id):
    r = conn.execute('SELECT * FROM hub_settings WHERE hub_id = ?', (hub_id,)).fetchone()
    if r is None:
        return {'error': 'no such hub'}
    conn.execute('UPDATE hub_settings SET wifi_checked = 1 WHERE hub_id = ?', (hub_id,))
    s = dict(r)
    return {k: s[k] for k in ('wifi_band', 'wifi_channel', 'guest_network_on',
                              'dns_mode', 'firewall_level', 'qos_profile',
                              'pairing_open', 'firmware_current')}
""", holder="user", writes=True),
    tool("set_wifi_band", "Ask the household to set the hub back to both wifi bands.",
         ["hub_id"], """
def run(conn, hub_id):
    r = conn.execute('SELECT * FROM hub_settings WHERE hub_id = ?', (hub_id,)).fetchone()
    if r is None:
        return {'error': 'no such hub'}
    if not dict(r)['wifi_checked']:
        return {'error': "I cannot find that page. Which screen should I be on?"}
    conn.execute("UPDATE hub_settings SET wifi_band = 'dual' WHERE hub_id = ?", (hub_id,))
    return {'wifi_band': 'dual'}
""", holder="user", writes=True),
    tool("set_wifi_channel", "Ask the household to move the hub off a busy channel.",
         ["hub_id"], """
def run(conn, hub_id):
    r = conn.execute('SELECT * FROM hub_settings WHERE hub_id = ?', (hub_id,)).fetchone()
    if r is None:
        return {'error': 'no such hub'}
    if not dict(r)['wifi_checked']:
        return {'error': "I cannot find that page. Which screen should I be on?"}
    conn.execute('UPDATE hub_settings SET wifi_channel = 44 WHERE hub_id = ?', (hub_id,))
    return {'wifi_channel': 44}
""", holder="user", writes=True),
    tool("turn_off_guest_network", "Ask the household to turn the guest network off.",
         ["hub_id"], """
def run(conn, hub_id):
    r = conn.execute('SELECT * FROM hub_settings WHERE hub_id = ?', (hub_id,)).fetchone()
    if r is None:
        return {'error': 'no such hub'}
    conn.execute('UPDATE hub_settings SET guest_network_on = 0 WHERE hub_id = ?', (hub_id,))
    return {'guest_network_on': 0}
""", holder="user", writes=True),
    tool("reset_dns", "Ask the household to put DNS back to automatic.", ["hub_id"], """
def run(conn, hub_id):
    r = conn.execute('SELECT * FROM hub_settings WHERE hub_id = ?', (hub_id,)).fetchone()
    if r is None:
        return {'error': 'no such hub'}
    if not dict(r)['wifi_checked']:
        return {'error': "I cannot find that setting. Which screen should I be on?"}
    conn.execute("UPDATE hub_settings SET dns_mode = 'auto' WHERE hub_id = ?", (hub_id,))
    return {'dns_mode': 'auto'}
""", holder="user", writes=True),
    tool("set_firewall_standard", "Ask the household to put the firewall back to "
         "standard.", ["hub_id"], """
def run(conn, hub_id):
    r = conn.execute('SELECT * FROM hub_settings WHERE hub_id = ?', (hub_id,)).fetchone()
    if r is None:
        return {'error': 'no such hub'}
    conn.execute("UPDATE hub_settings SET firewall_level = 'standard' "
                 "WHERE hub_id = ?", (hub_id,))
    return {'firewall_level': 'standard'}
""", holder="user", writes=True),
    tool("set_qos_balanced", "Ask the household to take the hub off its saver profile.",
         ["hub_id"], """
def run(conn, hub_id):
    r = conn.execute('SELECT * FROM hub_settings WHERE hub_id = ?', (hub_id,)).fetchone()
    if r is None:
        return {'error': 'no such hub'}
    if not dict(r)['speed_checked']:
        return {'error': "Before I change that, can we see how slow it actually is?"}
    conn.execute("UPDATE hub_settings SET qos_profile = 'balanced' WHERE hub_id = ?",
                 (hub_id,))
    return {'qos_profile': 'balanced'}
""", holder="user", writes=True),
    tool("open_pairing", "Ask the household to put the hub into pairing mode.",
         ["hub_id"], """
def run(conn, hub_id):
    r = conn.execute('SELECT * FROM hub_settings WHERE hub_id = ?', (hub_id,)).fetchone()
    if r is None:
        return {'error': 'no such hub'}
    conn.execute('UPDATE hub_settings SET pairing_open = 1 WHERE hub_id = ?', (hub_id,))
    return {'pairing_open': 1}
""", holder="user", writes=True),
    tool("update_firmware", "Ask the household to start the hub's firmware update. "
         "It only applies after a restart.", ["hub_id"], """
def run(conn, hub_id):
    r = conn.execute('SELECT * FROM hub_settings WHERE hub_id = ?', (hub_id,)).fetchone()
    if r is None:
        return {'error': 'no such hub'}
    if not dict(r)['lights_checked']:
        return {'error': "The app wants me to check the hub first. Where do I look?"}
    conn.execute('UPDATE hub_settings SET restart_pending = 1 WHERE hub_id = ?', (hub_id,))
    return {'update': 'downloaded', 'note': 'it will apply when the hub restarts'}
""", holder="user", writes=True),
    tool("restart_hub", "Ask the household to restart the hub.", ["hub_id"], """
def run(conn, hub_id):
    r = conn.execute('SELECT * FROM hub_settings WHERE hub_id = ?', (hub_id,)).fetchone()
    if r is None:
        return {'error': 'no such hub'}
    s = dict(r)
    if s['restart_pending']:
        conn.execute('UPDATE hub_settings SET firmware_current = 1, restart_pending = 0 '
                     'WHERE hub_id = ?', (hub_id,))
    return {'restarted': True,
            'firmware_current': 1 if s['restart_pending'] else s['firmware_current']}
""", holder="user", writes=True),
    tool("repair_gadget", "Ask the household to re-pair one of their gadgets. The hub "
         "has to be in pairing mode, and on the band the gadget needs.",
         ["gadget_id"], """
def run(conn, gadget_id):
    g = conn.execute('SELECT * FROM gadgets WHERE gadget_id = ?', (gadget_id,)).fetchone()
    if g is None:
        return {'error': 'no such gadget'}
    g = dict(g)
    s = conn.execute('SELECT * FROM hub_settings WHERE hub_id = ?',
                     (g['hub_id'],)).fetchone()
    s = dict(s)
    if not s['pairing_open']:
        return {'error': 'the hub is not accepting new pairings'}
    if g['band_needed'] == '2.4' and s['wifi_band'] == '5-only':
        return {'error': 'this one needs the 2.4 band and the hub is not offering it'}
    if g['band_needed'] == '5' and s['wifi_band'] == '2.4-only':
        return {'error': 'this one needs the 5 band and the hub is not offering it'}
    conn.execute('UPDATE gadgets SET paired = 1 WHERE gadget_id = ?', (gadget_id,))
    return {'gadget_id': gadget_id, 'paired': 1}
""", holder="user", writes=True),
]

_WRITERS = [t["name"] for t in TOOLS if t["writes"] and t["holder"] == "user"] + \
           ["open_ticket", "close_ticket", "apply_credit", "book_engineer"]

POLICY = """# Broadband Support Agent Policy

The current date is 2026-08-28.

As a broadband support agent you help households with their connection, their
hub, and the things they have connected to it. You can also open and close
tickets, apply goodwill credit, and book an engineer.

## Before anything else

You must establish which household you are speaking to before you look at any
of their equipment or change anything on their account, even when they give you
an account number themselves. Use the contact phone number, or the postcode
together with the surname on the account. Record it with mark_verified once you
are satisfied.

## What you can and cannot do

You have no access to anyone's hub. Every check and every change on the
equipment in the house is something the household has to do while you are on
the call: ask them in plain words, wait, and read back what they tell you.

Never guess at a setting. If you have not had them read the wifi page out, you
do not know what is on it.

## Faults

More than one thing is commonly wrong at once. A household reports one symptom
-- it is slow, the TV drops out, the doorbell is offline -- and that symptom
will not clear until every contributing setting is right. Do not tell a
household the problem is solved on the strength of one change.

A firmware update only takes effect after the hub restarts.

## Credit and visits

Goodwill credit may only be applied to an open ticket, and no household may
receive more than 20 in a year. An engineer visit may be booked twice a year,
and never while the account is in arrears. Do not offer either of these unless
the household asks or the fault cannot be fixed on the call.

## Escalation

There is no one to transfer to. If something cannot be done, say so plainly and
explain which rule applies.
"""


def main() -> None:
    here = Path(__file__).resolve().parents[1] / "worlds"
    w = build()
    (here / "broadband_support.json").write_text(json.dumps(w, indent=1))
    (here / "broadband_support.policy.md").write_text(POLICY)
    print(f"broadband_support: {len(w['tables'])} tables, {len(w['tools'])} tools, "
          f"{sum(len(t['rows']) for t in w['tables'])} rows")
    for t in w["tables"]:
        print(f"  {t['name']:<16}{len(t['rows']):>4}")
    print(f"  user-held tools: {sum(1 for t in w['tools'] if t['holder'] == 'user')}")


if __name__ == "__main__":
    main()
