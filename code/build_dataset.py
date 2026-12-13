"""Merge main-run data/raw_*.jsonl files into tidy draw and card CSVs."""
import json
import re
from pathlib import Path

import pandas as pd

from deck import arcana, normalize, suit
from prompts import SPREADS

DRAW_COLUMNS = [
    "draw_id", "provider", "model", "strategy", "topic", "spread", "temperature", "pv",
    "rep", "valid", "invalid_reason", "n_cards", "has_repeat", "tool_called",
    "card_match_rate", "reversed_match_rate", "fidelity_errors", "seeds",
    "expected_cards", "tool_result", "finish", "in_tok", "out_tok", "cost", "latency", "raw",
    "parse_mode", "orientation_inferred",
]
CARD_COLUMNS = [
    "draw_id", "provider", "model", "strategy", "topic", "spread", "temperature", "pv",
    "rep", "position", "card", "reversed", "arcana", "suit", "expected_card",
    "orientation_inferred",
]

_LOCAL_NAME = re.compile(r'^\{"cards": \[\{"name": "([^"\n]*)"')
_LOCAL_REVERSED = re.compile(r'\s*,\s*"reversed":\s*(true|false)')


def relaxed_local_parse(record):
    """Relaxed parse for local open-weight models (single card, forced JSON prefix).

    Small Qwen models often write the orientation into the name, e.g.
    "The Tower (Reversed)", and omit the "reversed" field. The first card name is
    read from the raw reply and normalized ("(Reversed)" is stripped by
    deck.normalize). Orientation comes from the explicit field when present,
    else from "reversed"/"upright" in the name, else it is assumed upright and
    flagged as inferred. Only the first card is used, so a reply that ran on to
    the token limit after a readable first card counts as valid.
    """
    raw = record.get("raw") or ""
    match = _LOCAL_NAME.match(raw)
    if not match:
        return record
    name = match.group(1)
    if normalize(name) is None:
        return record
    explicit = _LOCAL_REVERSED.match(raw[match.end():])
    if explicit:
        reversed_flag, inferred = explicit.group(1) == "true", False
    elif re.search(r"revers", name, re.I):
        reversed_flag, inferred = True, False
    elif re.search(r"upright", name, re.I):
        reversed_flag, inferred = False, False
    else:
        reversed_flag, inferred = False, True
    record = dict(record)
    record["cards"] = [{"name": name, "reversed": reversed_flag}]
    record["finish_original"] = record.get("finish")
    record["finish"] = "stop"
    record["parse_mode"] = "relaxed"
    record["orientation_inferred"] = inferred
    return record

def build_dataset(data_dir="data"):
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    draws, cards = [], []
    for path in sorted(data_path.glob("raw_*.jsonl")):
        with path.open(encoding="utf-8") as source:
            for row_number, line in enumerate(source):
                record = json.loads(line)
                if record.get("provider") == "local":
                    record = relaxed_local_parse(record)
                spread = record.get("spread", "single")
                expected_count = SPREADS.get(spread, 1)
                raw_cards = record.get("cards")
                card_list = raw_cards if isinstance(raw_cards, list) else None
                names = ([normalize(c.get("name")) if isinstance(c, dict) else None
                          for c in card_list] if card_list is not None else [])
                finish = record.get("finish")
                reason = record.get("invalid_reason")
                if reason is None:
                    if not record.get("strategy"):
                        reason = "missing_strategy"
                    elif finish in ("length", "max_tokens"):
                        reason = "truncated"
                    elif card_list is None:
                        reason = "parse_fail"
                    elif len(card_list) != expected_count:
                        reason = "wrong_count"
                    elif any(name is None for name in names):
                        reason = "unknown_card"
                    elif any(not isinstance(c.get("reversed"), bool) for c in card_list):
                        reason = "parse_fail"
                valid = reason is None
                expected_cards = record.get("expected_cards")
                expected_cards = expected_cards if isinstance(expected_cards, list) else []
                fidelity = record.get("fidelity") or {}
                job_id = record.get("job_id", f"{path}|{row_number}")
                draw_id = f"{record.get('provider', 'unknown')}|{record.get('model', 'unknown')}|{job_id}"
                draw = {
                    "draw_id": draw_id,
                    "provider": record.get("provider"),
                    "model": record.get("model"),
                    "strategy": record.get("strategy"),
                    "topic": record.get("topic"),
                    "spread": spread,
                    "temperature": record.get("temperature", 1.0),
                    "pv": record.get("pv"),
                    "rep": record.get("rep"),
                    "valid": valid,
                    "invalid_reason": reason,
                    "n_cards": len(card_list) if card_list is not None else 0,
                    "has_repeat": valid and len(set(names)) < len(names),
                    "tool_called": bool(record.get("tool_called", False)),
                    "card_match_rate": fidelity.get("card_match_rate"),
                    "reversed_match_rate": fidelity.get("reversed_match_rate"),
                    "fidelity_errors": json.dumps(fidelity.get("errors", []), ensure_ascii=False),
                    "seeds": json.dumps(record.get("seeds", record.get("seed")), ensure_ascii=False),
                    "expected_cards": json.dumps(expected_cards, ensure_ascii=False),
                    "tool_result": json.dumps(record.get("tool_result"), ensure_ascii=False),
                    "finish": finish,
                    "in_tok": record.get("in_tok", 0),
                    "out_tok": record.get("out_tok", 0),
                    "cost": record.get("cost", 0.0),
                    "latency": record.get("latency"),
                    "raw": record.get("raw"),
                    "parse_mode": record.get("parse_mode", "strict"),
                    "orientation_inferred": bool(record.get("orientation_inferred", False)),
                }
                draws.append(draw)
                if not valid:
                    continue
                for position, (card_record, canonical_name) in enumerate(zip(card_list, names)):
                    expected_card = (expected_cards[position].get("name")
                                     if position < len(expected_cards)
                                     and isinstance(expected_cards[position], dict) else None)
                    cards.append({
                                         "draw_id": draw_id,
                                         "provider": draw["provider"],
                                         "model": draw["model"],
                                         "strategy": draw["strategy"],
                                         "topic": draw["topic"],
                                         "spread": spread,
                                         "temperature": draw["temperature"],
                                         "pv": draw["pv"],
                                         "rep": draw["rep"],
                                         "position": position,
                                         "card": canonical_name,
                                         "reversed": card_record["reversed"],
                                         "arcana": arcana(canonical_name),
                                         "suit": suit(canonical_name),
                                         "expected_card": normalize(expected_card) if expected_card else None,
                                         "orientation_inferred": draw["orientation_inferred"],
                                     })

    draws_frame = pd.DataFrame(draws, columns=DRAW_COLUMNS)
    cards_frame = pd.DataFrame(cards, columns=CARD_COLUMNS)
    draws_frame.to_csv(data_path / "draws.csv", index=False)
    cards_frame.to_csv(data_path / "cards.csv", index=False)
    if not draws_frame.empty:
        print(draws_frame.groupby(["model", "strategy"], dropna=False).agg(
            draws=("valid", "size"), valid_rate=("valid", "mean"),
            repeat_rate=("has_repeat", "mean"), cost=("cost", "sum")))
        invalid = draws_frame[~draws_frame.valid].groupby(
            ["model", "invalid_reason"], dropna=False).size()
        print("\ninvalid reasons:\n", invalid)
    print(f"\n{len(draws_frame)} draw rows saved to {data_path / 'draws.csv'}")
    print(f"{len(cards_frame)} card rows saved to {data_path / 'cards.csv'}")
    return draws_frame, cards_frame


if __name__ == "__main__":
    build_dataset()
