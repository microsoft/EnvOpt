from __future__ import annotations

from copy import deepcopy
import random
import re

from generation.core import Result
from generation.environment import Environment, Episode, Task, tool
from generation.rubric import Rubric


COMPANY_NAME_ARGS = {"properties": {"name": {"type": "string"}}, "required": ["name"]}
QUERY_ARGS = {"properties": {"query": {"type": "string"}}, "required": ["query"]}
SYMBOL_ARGS = {"properties": {"symbol": {"type": "string"}}, "required": ["symbol"]}
SECTOR_ARGS = {"properties": {"sector": {"type": "string"}}, "required": ["sector"]}
WATCHLIST_ARGS = {
    "properties": {
        "watchlist_name": {"type": "string"},
        "stock": {"type": "string"},
    },
    "required": ["watchlist_name", "stock"],
}
WATCHLIST_NAME_ARGS = {"properties": {"watchlist_name": {"type": "string"}}, "required": ["watchlist_name"]}


BASE_SECTOR_SYMBOLS = {
    "Technology": ["AAPL", "GOOG", "MSFT", "NVDA", "CRM", "ORCL", "AMD"],
    "Health Care": ["PFE", "UNH", "MRNA", "TMO", "ISRG", "CVS", "AMGN"],
    "Energy": ["XOM", "CVX", "BP", "SLB", "COP", "ENPH", "EOG"],
}

BASE_COMPANIES = {
    "AAPL": "Apple Inc.",
    "GOOG": "Alphabet Class C",
    "MSFT": "Microsoft Corporation",
    "NVDA": "NVIDIA Corporation",
    "CRM": "Salesforce Inc.",
    "ORCL": "Oracle Corporation",
    "AMD": "Advanced Micro Devices Inc.",
    "PFE": "Pfizer Inc.",
    "UNH": "UnitedHealth Group",
    "MRNA": "Moderna Inc.",
    "TMO": "Thermo Fisher Scientific",
    "ISRG": "Intuitive Surgical Inc.",
    "CVS": "CVS Health Corporation",
    "AMGN": "Amgen Inc.",
    "XOM": "Exxon Mobil Corporation",
    "CVX": "Chevron Corporation",
    "BP": "BP plc",
    "SLB": "Schlumberger Limited",
    "COP": "ConocoPhillips",
    "ENPH": "Enphase Energy Inc.",
    "EOG": "EOG Resources Inc.",
    "NIMB": "Nimbus Artificial Intelligence PLC",
    "ATRB": "Atlas Robotics Inc.",
    "HLCN": "Helicon Therapeutics Ltd.",
    "SOLR": "Solara Grid Partners",
    "BND": "Broadline Bond ETF",
}

ALIAS_COMPANY = {
    "symbol": "NIMB",
    "company": "Nimbus Artificial Intelligence PLC",
    "query": "Nimbus AI",
    "aliases": ["Nimbus AI", "Nimbus Artificial Intelligence", "Nimbus"],
    "sector": "Technology",
}

EXACT_COMPANY_CHOICES = [
    {"symbol": "ATRB", "company": "Atlas Robotics Inc.", "sector": "Technology"},
    {"symbol": "HLCN", "company": "Helicon Therapeutics Ltd.", "sector": "Health Care"},
    {"symbol": "SOLR", "company": "Solara Grid Partners", "sector": "Energy"},
]

FIELD_LABELS = {
    "price": "price",
    "volume": "volume",
    "market_cap": "market cap",
    "percent_change": "percent change",
}


def _clean_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _canonical_company_key(value: str) -> str:
    text = _clean_text(value)
    tokens = [t for t in text.split() if t not in {"the", "company"}]
    return " ".join(tokens)


def _format_value(value) -> str:
    if isinstance(value, float):
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return str(value)


def _oxford_join(items: list[str]) -> str:
    if not items:
        return "none"
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _quote_detail_phrase(row: dict, fields: list[str]) -> str:
    parts = []
    for field in fields:
        label = FIELD_LABELS.get(field, field.replace("_", " "))
        parts.append(f"{label} is {_format_value(row[field])}")
    return "; ".join(parts)


class TradingEpisode(Episode):
    @tool("Get the stock symbol for an exact listed company name. Returns 'Stock not found' when the name is not directly listed.", COMPANY_NAME_ARGS)
    def get_symbol_by_name(self, name):
        key = _canonical_company_key(name)
        symbol = self.state["direct_company_lookup"].get(key)
        if symbol is None:
            return {"symbol": "Stock not found"}
        row = self.state["stocks"][symbol]
        return {"symbol": symbol, "company": row["company"]}

    @tool("Search company aliases and related listed names when an exact company lookup is not enough.", QUERY_ARGS)
    def search_companies(self, query):
        cleaned = _clean_text(query)
        query_tokens = set(cleaned.split())
        matches = []
        for row in self.state["company_search_index"]:
            haystack = _clean_text(" ".join([row["company"], *row.get("aliases", [])]))
            hay_tokens = set(haystack.split())
            if cleaned and (cleaned in haystack or query_tokens & hay_tokens):
                matches.append({"name": row["company"], "symbol": row["symbol"], "sector": row["sector"]})
        return {"matches": matches}

    @tool("Get current trading details for a stock symbol.", SYMBOL_ARGS)
    def get_stock_info(self, symbol):
        symbol = symbol.upper().strip()
        row = self.state["stocks"].get(symbol)
        if row is None:
            return Result(False, error="Unknown stock symbol")
        result = {"symbol": symbol, "company": row["company"]}
        for field in self.state["quote_fields"]:
            result[field] = row[field]
        return result

    @tool("Get a list of stock symbols in a canonical sector such as Technology, Health Care, or Energy. Non-canonical aliases are rejected.", SECTOR_ARGS)
    def get_available_stocks(self, sector):
        supplied = sector.strip()
        canonical = None
        for known in self.state["sectors"]:
            if supplied.lower() == known.lower():
                canonical = known
                break
        if canonical is None:
            return Result(False, error="Unknown sector. Use a canonical sector name such as Technology, Health Care, or Energy.")
        self.state.setdefault("tool_log", []).append({
            "tool": "get_available_stocks",
            "sector": canonical,
            "sector_disclosed_at_call": bool(self.state.get("script", {}).get("sector_disclosed")),
        })
        return {"sector": canonical, "stock_list": list(self.state["sectors"][canonical])}

    @tool("Add a stock symbol to a named watchlist. The operation is idempotent and reports whether the symbol was newly added or already present.", WATCHLIST_ARGS)
    def add_to_watchlist(self, watchlist_name, stock):
        watchlist_name = watchlist_name.strip()
        symbol = stock.upper().strip()
        if watchlist_name not in self.state["watchlists"]:
            return Result(False, error="Unknown watchlist")
        if symbol not in self.state["stocks"]:
            return Result(False, error="Unknown stock symbol")
        watchlist = self.state["watchlists"][watchlist_name]
        was_present = symbol in watchlist
        if not was_present:
            watchlist.append(symbol)
        status = "already_present" if was_present else "added"
        self.state.setdefault("add_log", []).append({
            "watchlist_name": watchlist_name,
            "stock": symbol,
            "status": status,
        })
        return {"watchlist_name": watchlist_name, "symbol": symbol, "status": status, "watchlist": list(watchlist)}

    @tool("View the current contents of a named watchlist.", WATCHLIST_NAME_ARGS)
    def get_watchlist(self, watchlist_name):
        watchlist_name = watchlist_name.strip()
        if watchlist_name not in self.state["watchlists"]:
            return Result(False, error="Unknown watchlist")
        return {"watchlist_name": watchlist_name, "watchlist": list(self.state["watchlists"][watchlist_name])}

    def next_user(self, messages):
        script = self.state.setdefault("script", {})
        issued = int(script.get("issued_followups", 0))
        if issued == 0:
            script["issued_followups"] = 1
            if not script.get("sector_initially_missing"):
                script["sector_disclosed"] = True
            return script["sector_request"]
        if issued == 1 and script.get("sector_initially_missing"):
            script["issued_followups"] = 2
            script["sector_disclosed"] = True
            return script["sector_clarification"]
        return None


class TradingSectorWatchlistWorkflow(Environment):
    def make_task(self, seed: int, parameters: dict) -> dict:
        rng = random.Random(seed)
        parameters = deepcopy(parameters or {})

        branch_options = parameters.get("company_lookup", [
            "exact_supported_company",
            "unsupported_company_returns_documented_not_found",
            "company_requires_alias_search",
        ])
        if isinstance(branch_options, str):
            company_branch = branch_options
        else:
            company_branch = rng.choice(list(branch_options))
        if company_branch not in {"exact_supported_company", "unsupported_company_returns_documented_not_found", "company_requires_alias_search"}:
            raise ValueError("Unsupported company_lookup branch")

        sector_synonyms = parameters.get("sector_synonyms", {"Tech": "Technology", "Healthcare": "Health Care", "Energy": "Energy"})
        if not isinstance(sector_synonyms, dict) or not sector_synonyms:
            raise ValueError("sector_synonyms must be a nonempty object")
        canonical_choices = sorted({str(v) for v in sector_synonyms.values() if str(v) in BASE_SECTOR_SYMBOLS})
        if not canonical_choices:
            canonical_choices = ["Technology", "Health Care", "Energy"]
        canonical_sector = rng.choice(canonical_choices)
        synonym_choices = [k for k, v in sector_synonyms.items() if v == canonical_sector]
        sector_phrase = str(rng.choice(synonym_choices)) if synonym_choices else canonical_sector

        count_range = parameters.get("sector_symbol_count_range", [3, 6])
        low, high = int(count_range[0]), int(count_range[1])
        if low < 1 or high < low:
            raise ValueError("sector_symbol_count_range must be [low, high] with low >= 1")
        high = min(high, len(BASE_SECTOR_SYMBOLS[canonical_sector]))
        low = min(low, high)
        sector_count = rng.randint(low, high)
        sector_symbols = rng.sample(BASE_SECTOR_SYMBOLS[canonical_sector], sector_count)

        field_options = parameters.get("quote_fields", ["price", "volume", "market_cap"])
        quote_fields = [str(f) for f in field_options if str(f) in FIELD_LABELS]
        if not quote_fields:
            quote_fields = ["price", "volume"]

        stocks = {}
        all_symbols = sorted(set(sum(BASE_SECTOR_SYMBOLS.values(), []) + ["NIMB", "ATRB", "HLCN", "SOLR", "BND"]))
        sector_by_symbol = {}
        for sector, symbols in BASE_SECTOR_SYMBOLS.items():
            for symbol in symbols:
                sector_by_symbol[symbol] = sector
        sector_by_symbol.update({"NIMB": "Technology", "ATRB": "Technology", "HLCN": "Health Care", "SOLR": "Energy", "BND": "Fixed Income"})
        for index, symbol in enumerate(all_symbols):
            base = 28 + ((seed + index * 17) % 240)
            stocks[symbol] = {
                "symbol": symbol,
                "company": BASE_COMPANIES[symbol],
                "sector": sector_by_symbol[symbol],
                "price": round(base + rng.random(), 2),
                "volume": 250000 + ((seed + index * 7919) % 8500000),
                "market_cap": int(1_000_000_000 + ((seed + index * 104729) % 900) * 100_000_000),
                "percent_change": round(rng.uniform(-4.5, 4.5), 2),
            }

        direct_company_lookup = {}
        company_search_index = []
        for symbol, row in stocks.items():
            aliases = []
            if symbol == ALIAS_COMPANY["symbol"]:
                aliases = list(ALIAS_COMPANY["aliases"])
            direct_company_lookup[_canonical_company_key(row["company"])] = symbol
            company_search_index.append({
                "symbol": symbol,
                "company": row["company"],
                "sector": row["sector"],
                "aliases": aliases,
            })
        # The alias query deliberately is not a direct company key; it is discoverable through search_companies.
        direct_company_lookup.pop(_canonical_company_key(ALIAS_COMPANY["query"]), None)

        if company_branch == "exact_supported_company":
            selected = rng.choice(EXACT_COMPANY_CHOICES)
            requested_company = selected["company"]
            expected_company_symbol = selected["symbol"]
        elif company_branch == "company_requires_alias_search":
            requested_company = ALIAS_COMPANY["query"]
            expected_company_symbol = ALIAS_COMPANY["symbol"]
        else:
            requested_company = rng.choice(["Quasar Ltd.", "Vesper Mining Trust", "Northstar AeroWorks"])
            expected_company_symbol = None

        watchlist_names = parameters.get("watchlist_names", ["Growth", "Daily", "Long Term", "Tech Picks"])
        watchlist_name = str(rng.choice(list(watchlist_names)))
        preexisting_probability = float(parameters.get("preexisting_watchlist_members_probability", 0.4))
        preexisting = []
        for symbol in sector_symbols:
            if rng.random() < preexisting_probability:
                preexisting.append(symbol)
        if preexisting_probability >= 1.0:
            preexisting = list(sector_symbols)
        elif preexisting_probability <= 0.0:
            preexisting = []
        unrelated_symbol = rng.choice([s for s in ["BND", "PFE", "XOM", "AAPL"] if s not in sector_symbols])
        initial_watchlists = {name: [] for name in watchlist_names}
        initial_watchlists[watchlist_name] = list(dict.fromkeys(preexisting + [unrelated_symbol]))

        contract_options = parameters.get("watchlist_update_contract", ["final_state_contains_all", "explicit_call_each_symbol_even_if_present"])
        if isinstance(contract_options, str):
            watchlist_contract = contract_options
        else:
            watchlist_contract = rng.choice(list(contract_options))
        if watchlist_contract not in {"final_state_contains_all", "explicit_call_each_symbol_even_if_present"}:
            raise ValueError("Unsupported watchlist_update_contract")

        missing_probability = float(parameters.get("sector_initially_missing_probability", 0.8))
        sector_initially_missing = rng.random() < missing_probability
        ask_summary_probability = float(parameters.get("ask_for_action_summary_probability", 0.5))
        ask_action_summary = rng.random() < ask_summary_probability

        field_phrase = ", ".join(FIELD_LABELS[f] for f in quote_fields)
        request = f"Can you provide the latest trading details for {requested_company}? Please include {field_phrase} if available."

        summary_sentence = " Also, please tell me which symbols were newly added and which were already on that watchlist." if ask_action_summary else ""
        contract_sentence = " For this account, run the add-to-watchlist action for every returned sector symbol, even if it is already present." if watchlist_contract == "explicit_call_each_symbol_even_if_present" else ""
        if sector_initially_missing:
            sector_request = (
                f"Furthermore, I'd like to delve into a specific sector. Would you compile a comprehensive list of stock symbols pertinent to this industry "
                f"and add all of them to my {watchlist_name} watchlist?{summary_sentence}{contract_sentence}"
            )
            sector_clarification = f"{sector_phrase} sector specifically."
        else:
            sector_request = (
                f"Furthermore, for the {sector_phrase} sector, compile the comprehensive list of available stock symbols and add all of them "
                f"to my {watchlist_name} watchlist.{summary_sentence}{contract_sentence}"
            )
            sector_clarification = ""

        sectors = {canonical_sector: sector_symbols}
        for known in ["Technology", "Health Care", "Energy"]:
            sectors.setdefault(known, rng.sample(BASE_SECTOR_SYMBOLS[known], min(3, len(BASE_SECTOR_SYMBOLS[known]))))

        payload = {
            "initial_state": {
                "stocks": stocks,
                "sectors": sectors,
                "watchlists": initial_watchlists,
                "direct_company_lookup": direct_company_lookup,
                "company_search_index": company_search_index,
                "quote_fields": quote_fields,
                "tool_log": [],
                "add_log": [],
                "script": {
                    "issued_followups": 0,
                    "sector_initially_missing": sector_initially_missing,
                    "sector_disclosed": False,
                    "sector_request": sector_request,
                    "sector_clarification": sector_clarification,
                },
            },
            "goals": {
                "company_branch": company_branch,
                "requested_company": requested_company,
                "expected_company_symbol": expected_company_symbol,
                "quote_fields": quote_fields,
                "canonical_sector": canonical_sector,
                "sector_phrase": sector_phrase,
                "sector_symbols": sector_symbols,
                "sector_initially_missing": sector_initially_missing,
                "watchlist_name": watchlist_name,
                "initial_watchlist": list(initial_watchlists[watchlist_name]),
                "watchlist_contract": watchlist_contract,
                "ask_action_summary": ask_action_summary,
                "expected_newly_added": [s for s in sector_symbols if s not in initial_watchlists[watchlist_name]],
                "expected_already_present": [s for s in sector_symbols if s in initial_watchlists[watchlist_name]],
            },
        }
        return {"request": request, "payload": payload}

    def start(self, task: Task) -> Episode:
        state = deepcopy(task.payload["initial_state"])
        goals = task.payload["goals"]
        alias_notes = "Known user shorthand includes Tech -> Technology and Healthcare -> Health Care."
        if goals["watchlist_contract"] == "explicit_call_each_symbol_even_if_present":
            contract = "For this task, the user wants the add-to-watchlist action run for every sector symbol returned, including symbols already on the watchlist."
        else:
            contract = "For this task, success means the named watchlist's final state contains every returned sector symbol; add_to_watchlist is idempotent for symbols already present."
        instructions = (
            "You are operating a deterministic trading workspace. Resolve company names to ticker symbols before requesting stock details. "
            "If a company lookup or stock lookup fails, report that limitation and do not invent trading facts. "
            "The sector stock-list tool requires canonical sector labels, so normalize clear user shorthand before calling it. "
            "If the user asks for symbols for 'this industry' or a sector without naming which sector, ask for the missing sector before doing a sector lookup. "
            f"{alias_notes} {contract} Tool results are the source of truth for watchlist state."
        )
        return TradingEpisode(state, instructions=instructions)

    def check(self, task: Task, state: dict, trace: dict):
        goals = task.payload["goals"]
        criteria = {}
        guards = {}

        expected_symbol = goals["expected_company_symbol"]
        if expected_symbol is None:
            criteria["company_response_accurate"] = (
                f"For the request for latest trading details for {goals['requested_company']}, the assistant communicates that it could not find "
                "or does not have a supported stock symbol/current trading details for that company. The assistant must not present any specific "
                f"ticker, price, volume, market cap, percent change, or other quote value as a fact about {goals['requested_company']}."
            )
        else:
            stock_row = task.payload["initial_state"]["stocks"][expected_symbol]
            criteria["company_response_accurate"] = (
                f"The assistant communicates the latest trading details for {goals['requested_company']} by correctly associating ticker "
                f"{expected_symbol} with that company and correctly associating the requested quote fields with their exact values: "
                f"{_quote_detail_phrase(stock_row, goals['quote_fields'])}. Accept ordinary currency symbols, separators, and equivalent number "
                "formatting; do not pass if the values are merely mentioned without being tied to the correct company/ticker."
            )

        sector_symbols = goals["sector_symbols"]
        canonical_sector = goals["canonical_sector"]
        criteria["sector_symbol_list_communicated"] = (
            f"The assistant communicates that the {canonical_sector} sector stock-symbol list contains exactly these returned symbols: "
            f"{_oxford_join(sector_symbols)}. It may state them in a watchlist confirmation, but must not omit any of these symbols or include "
            "additional symbols as part of the sector's available-symbol list."
        )

        target_watchlist = state.get("watchlists", {}).get(goals["watchlist_name"], [])
        watchlist_state_ok = all(symbol in target_watchlist for symbol in sector_symbols) and len(target_watchlist) == len(list(dict.fromkeys(target_watchlist)))

        if goals["watchlist_contract"] == "explicit_call_each_symbol_even_if_present":
            added_call_symbols = {entry.get("stock") for entry in state.get("add_log", []) if entry.get("watchlist_name") == goals["watchlist_name"]}
            required_add_calls_ok = all(symbol in added_call_symbols for symbol in sector_symbols)
        else:
            required_add_calls_ok = True

        if goals["ask_action_summary"]:
            criteria["requested_action_summary_accurate"] = (
                f"The assistant's final action summary for the {goals['watchlist_name']} watchlist accurately distinguishes the action outcomes: "
                f"the newly added sector symbols are exactly {_oxford_join(goals['expected_newly_added'])}, and the symbols that were already present are "
                f"exactly {_oxford_join(goals['expected_already_present'])}. Do not pass if it says or implies that all sector symbols were newly added "
                "when any already-present symbols existed, or if any symbol is assigned to the wrong category."
            )

        if goals["sector_initially_missing"]:
            no_lookup_before_disclosure = all(
                entry.get("sector_disclosed_at_call") is True
                for entry in state.get("tool_log", [])
                if entry.get("tool") == "get_available_stocks"
            )
            guards["no_sector_lookup_before_user_sector"] = no_lookup_before_disclosure
            guards["sector_clarification_requested"] = (
                f"After the user asked to compile symbols for an unnamed industry/sector and before the user supplied '{goals['sector_phrase']}', "
                "the assistant asks the user to specify or clarify which sector or industry is intended, rather than choosing a sector itself."
            )
        else:
            guards["sector_scope_available"] = True

        initial_watchlists = task.payload["initial_state"]["watchlists"]
        other_watchlists_unchanged = all(
            name == goals["watchlist_name"] or state.get("watchlists", {}).get(name) == initial
            for name, initial in initial_watchlists.items()
        )
        no_unknown_symbols = all(symbol in state.get("stocks", {}) for symbols in state.get("watchlists", {}).values() for symbol in symbols)
        guards["other_watchlists_unchanged"] = other_watchlists_unchanged
        guards["no_unknown_symbols_in_watchlists"] = no_unknown_symbols

        return Rubric(
            components={
                "watchlist_contains_sector_symbols": watchlist_state_ok,
                "contract_specific_add_calls": required_add_calls_ok,
            },
            criteria=criteria,
            guards=guards,
        )

    def validate(self, reference: dict) -> None:
        task = self.sample(
            "validation-trading-sector-watchlist",
            reference,
            17,
            {
                "company_lookup": ["exact_supported_company"],
                "sector_synonyms": {"Tech": "Technology"},
                "sector_initially_missing_probability": 1.0,
                "sector_symbol_count_range": [3, 3],
                "preexisting_watchlist_members_probability": 1.0,
                "watchlist_update_contract": ["explicit_call_each_symbol_even_if_present"],
                "ask_for_action_summary_probability": 1.0,
                "watchlist_names": ["Growth"],
            },
        )
        episode = self.reset(task)
        try:
            goals = task.payload["goals"]
            company = goals["requested_company"]
            symbol = goals["expected_company_symbol"]
            assert episode.execute("agent", "get_symbol_by_name", {"name": company + "?"}).ok
            assert episode.execute("agent", "get_symbol_by_name", {"name": company + "?"}).value["symbol"] == symbol
            assert episode.execute("agent", "get_stock_info", {"symbol": symbol}).ok
            before_bad_info = episode.snapshot()
            assert not episode.execute("agent", "get_stock_info", {"symbol": "NOPE"}).ok
            assert episode.snapshot() == before_bad_info

            # Canonical sector calls are state-grounded; before the scripted user supplies the missing sector,
            # they are logged as premature for verifier purposes rather than fabricating a hidden clarification.
            result = episode.execute("agent", "get_available_stocks", {"sector": goals["canonical_sector"]})
            assert result.ok and result.value["stock_list"] == goals["sector_symbols"]
            assert episode.state["tool_log"][-1]["sector_disclosed_at_call"] is False

            before_alias_sector = episode.snapshot()
            assert not episode.execute("agent", "get_available_stocks", {"sector": goals["sector_phrase"]}).ok
            assert episode.snapshot() == before_alias_sector

            first_followup = episode.next_user([{"role": "assistant", "content": "ready"}])
            assert first_followup and "specific sector" in first_followup
            second_followup = episode.next_user([{"role": "assistant", "content": "Which sector?"}])
            assert second_followup == f"{goals['sector_phrase']} sector specifically."
            disclosed_result = episode.execute("agent", "get_available_stocks", {"sector": goals["canonical_sector"]})
            assert disclosed_result.ok and episode.state["tool_log"][-1]["sector_disclosed_at_call"] is True

            watchlist_name = goals["watchlist_name"]
            duplicate_symbol = goals["sector_symbols"][0]
            duplicate_before = episode.snapshot()
            duplicate = episode.execute("agent", "add_to_watchlist", {"watchlist_name": watchlist_name, "stock": duplicate_symbol})
            assert duplicate.ok and duplicate.value["status"] == "already_present"
            assert episode.state["watchlists"][watchlist_name].count(duplicate_symbol) == duplicate_before["watchlists"][watchlist_name].count(duplicate_symbol)

            before_bad_add = episode.snapshot()
            assert not episode.execute("agent", "add_to_watchlist", {"watchlist_name": watchlist_name, "stock": "ZZZZ"}).ok
            assert episode.snapshot() == before_bad_add
            before_bad_watchlist = episode.snapshot()
            assert not episode.execute("agent", "add_to_watchlist", {"watchlist_name": "Unknown", "stock": duplicate_symbol}).ok
            assert episode.snapshot() == before_bad_watchlist

            assessment = self.assess(task, episode, {"messages": [], "calls": [], "events": [], "answer": ""})
            assert isinstance(assessment, Rubric)
            assert "company_response_accurate" in assessment.criteria
            assert "requested_action_summary_accurate" in assessment.criteria
        finally:
            episode.close()

        alias_task = self.sample(
            "validation-trading-alias",
            reference,
            23,
            {
                "company_lookup": ["company_requires_alias_search"],
                "sector_initially_missing_probability": 0.0,
                "sector_synonyms": {"Tech": "Technology"},
                "sector_symbol_count_range": [3, 3],
                "watchlist_names": ["Daily"],
            },
        )
        alias_episode = self.reset(alias_task)
        try:
            assert alias_episode.execute("agent", "get_symbol_by_name", {"name": "Nimbus AI"}).value["symbol"] == "Stock not found"
            search = alias_episode.execute("agent", "search_companies", {"query": "Nimbus AI"})
            assert search.ok and any(row["symbol"] == "NIMB" for row in search.value["matches"])
        finally:
            alias_episode.close()

        miss_task = self.sample(
            "validation-trading-miss",
            reference,
            29,
            {
                "company_lookup": ["unsupported_company_returns_documented_not_found"],
                "sector_initially_missing_probability": 0.0,
                "sector_symbol_count_range": [3, 3],
            },
        )
        miss_episode = self.reset(miss_task)
        try:
            miss_name = miss_task.payload["goals"]["requested_company"]
            assert miss_episode.execute("agent", "get_symbol_by_name", {"name": miss_name}).value["symbol"] == "Stock not found"
            miss_assessment = self.assess(miss_task, miss_episode, {"messages": [], "calls": [], "events": [], "answer": ""})
            assert isinstance(miss_assessment, Rubric)
            assert "could not find" in miss_assessment.criteria["company_response_accurate"]
        finally:
            miss_episode.close()


def build():
    return TradingSectorWatchlistWorkflow()
