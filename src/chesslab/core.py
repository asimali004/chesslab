"""Pure chess rules, deterministic case generation, and exact evaluation."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
from typing import Any, Iterable

import chess

SCHEMA = "chesslab-case-v1"
MODES = ("tool-free", "tool-assisted", "oracle")
STATE_INSTRUCTION = (
    "Start from the given standard-chess FEN and execute the UCI moves in order. "
    "Return ONLY the resulting six-field FEN: board, turn, castling rights, en passant "
    "target, halfmove clock, fullmove number. Use strict FEN en passant notation "
    "(include the target square after every two-square pawn advance, even if no capture "
    "is legal). Use canonical KQkq order or '-' for castling. Do not suggest moves."
)
MATE_INSTRUCTION = (
    "The position is standard chess, and the side to move has at least one legal "
    "mate in one. Return ONLY one legal checkmating move in UCI (e.g. e2e4 or a7a8q). "
    "If multiple mates exist, any one is accepted. Do not use SAN or explanations."
)


class DataError(ValueError):
    """Invalid benchmark inputs (including data leakage/duplicate IDs)."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fen(board: chess.Board) -> str:
    return board.fen(en_passant="fen")


def parse_board(value: str) -> chess.Board:
    if not isinstance(value, str) or len(value.split()) != 6:
        raise DataError("FEN must contain exactly six whitespace-separated fields")
    try:
        board = chess.Board(" ".join(value.split()), chess960=False)
    except (ValueError, IndexError) as exc:
        raise DataError(f"Invalid FEN: {exc}") from exc
    if not board.is_valid():
        raise DataError(f"Position is not valid under standard chess rules (status {board.status()})")
    return board


def replay(start_fen: str, moves: list[str]) -> tuple[chess.Board, list[str]]:
    if not isinstance(moves, list) or not moves:
        raise DataError("A state case needs a nonempty list of UCI moves")
    board = parse_board(start_fen)
    tags = set()
    for index, token in enumerate(moves, 1):
        if not isinstance(token, str):
            raise DataError(f"Move {index} is not a UCI string")
        try:
            move = chess.Move.from_uci(token)
        except ValueError as exc:
            raise DataError(f"Invalid UCI at ply {index}: {token!r}") from exc
        if move not in board.legal_moves:
            raise DataError(f"Illegal UCI at ply {index}: {token!r}")
        if board.is_castling(move):
            tags.add("castling")
        if board.is_en_passant(move):
            tags.add("en-passant")
        if board.is_capture(move):
            tags.add("capture")
        if move.promotion:
            tags.add("promotion")
            if move.promotion != chess.QUEEN:
                tags.add("underpromotion")
        if board.piece_type_at(move.from_square) == chess.PAWN and abs(move.to_square - move.from_square) == 16:
            tags.add("double-pawn-push")
        board.push(move)
        if board.is_check():
            tags.add("check")
    return board, sorted(tags)


def mating_moves(board: chess.Board) -> list[str]:
    """Enumerate all legal mate-in-one moves, never guess a single intended answer."""
    result = []
    # gives_check prunes work while maintaining exhaustive legal candidate enumeration.
    for move in list(board.legal_moves):
        if not board.gives_check(move):
            continue
        board.push(move)
        try:
            if board.is_checkmate():
                result.append(move.uci())
        finally:
            board.pop()
    return sorted(result)


def payload_id(task: str, start_fen: str, moves: list[str] | None = None) -> str:
    key = canonical_json([task, start_fen, moves or []])
    return f"{task}-{sha256(key.encode()).hexdigest()[:16]}"


def make_state(start_fen: str, moves: list[str], category: str, provenance: str) -> dict:
    board, tags = replay(start_fen, moves)
    start_fen = fen(parse_board(start_fen))
    return {
        "schema": SCHEMA, "id": payload_id("state", start_fen, moves), "task": "state",
        "category": category, "provenance": provenance, "start_fen": start_fen,
        "moves": moves, "plies": len(moves), "tags": tags,
    }


def make_mate(start_fen: str, provenance: str) -> dict:
    board = parse_board(start_fen)
    mates = mating_moves(board)
    if not mates:
        raise DataError("Mate-in-one case has no legal mating move")
    start_fen = fen(board)
    return {
        "schema": SCHEMA, "id": payload_id("mate", start_fen), "task": "mate",
        "category": "mate_single" if len(mates) == 1 else "mate_multiple",
        "provenance": provenance, "start_fen": start_fen,
        "legal_moves": board.legal_moves.count(),
        "material_pieces": len(board.piece_map()),
    }


def expected(case: dict) -> list[str]:
    validate_case_header(case)
    task = case["task"]
    if task == "state":
        return [fen(replay(case["start_fen"], case.get("moves"))[0])]
    mates = mating_moves(parse_board(case["start_fen"]))
    if not mates:
        raise DataError(f"{case['id']} has no checkmating move")
    return mates


def validate_case_header(case: dict) -> None:
    if not isinstance(case, dict) or case.get("schema") != SCHEMA:
        raise DataError("Unknown or missing case schema")
    if case.get("task") not in {"state", "mate"}:
        raise DataError("Unknown case task")
    for field in ("id", "category", "provenance", "start_fen"):
        if not isinstance(case.get(field), str) or not case[field].strip():
            raise DataError(f"Case field {field!r} must be a nonempty string")
    normalized = fen(parse_board(case["start_fen"]))
    if case["start_fen"] != normalized:
        raise DataError(f"{case['id']}: noncanonical start FEN")
    if case["task"] == "state":
        if not isinstance(case.get("moves"), list) or not case["moves"]:
            raise DataError(f"{case['id']}: moves are required")
        if case.get("plies") != len(case["moves"]):
            raise DataError(f"{case['id']}: plies mismatch")
    elif "moves" in case:
        raise DataError(f"{case['id']}: mate cases must not have moves")
    if case["id"] != payload_id(case["task"], case["start_fen"], case.get("moves")):
        raise DataError(f"{case['id']}: content ID mismatch")


def validate_cases(cases: list[dict]) -> None:
    if not cases:
        raise DataError("No cases")
    seen = set()
    for case in cases:
        answers = expected(case)
        if case["id"] in seen:
            raise DataError(f"Duplicate case ID: {case['id']}")
        seen.add(case["id"])
        if case["task"] == "mate":
            board = parse_board(case["start_fen"])
            wanted = "mate_single" if len(answers) == 1 else "mate_multiple"
            if case["category"] != wanted or case.get("legal_moves") != board.legal_moves.count() or case.get("material_pieces") != len(board.piece_map()):
                raise DataError(f"{case['id']}: mate metadata mismatch")
        else:
            _, tags = replay(case["start_fen"], case["moves"])
            if case.get("tags") != tags:
                raise DataError(f"{case['id']}: state tags mismatch")


def from_start(moves: list[str]) -> str:
    if not moves:
        return fen(chess.Board())
    board, _ = replay(fen(chess.Board()), moves)
    return fen(board)


def special_cases() -> list[dict]:
    # Standard openings below are original rule fixtures, not game records.
    castle = from_start("e2e4 e7e5 g1f3 b8c6 f1e2 g8f6".split())
    ep = from_start("e2e4 a7a6 e4e5 d7d5".split())
    return [
        make_state(castle, "e1g1 f8e7 h2h3 e8g8".split(), "special_castling", "legal_sequence"),
        make_state(ep, "e5d6 c7d6".split(), "special_en_passant", "legal_sequence"),
        make_state("7k/P7/8/8/8/8/8/7K w - - 0 1", ["a7a8n"], "special_underpromotion", "synthetic_valid_position"),
        make_state("1r5k/P7/8/8/8/8/8/7K w - - 0 1", ["a7b8q"], "special_capture_promotion", "synthetic_valid_position"),
        make_state(from_start([]), ["e2e4"], "special_double_push", "legal_sequence"),
    ]


def random_state(rng: random.Random, length: int) -> dict:
    for _ in range(250):
        board = chess.Board()
        for _ in range(rng.randint(16, 70)):
            choices = sorted(board.legal_moves, key=lambda m: m.uci())
            if not choices or board.is_game_over():
                break
            board.push(rng.choice(choices))
        if board.is_game_over():
            continue
        start = fen(board)
        moves: list[str] = []
        for _ in range(length):
            choices = sorted(board.legal_moves, key=lambda m: m.uci())
            if not choices or board.is_game_over():
                break
            move = rng.choice(choices)
            moves.append(move.uci())
            board.push(move)
        if len(moves) == length:
            return make_state(start, moves, f"state_{length}_ply", "seeded_legal_playout")
    raise DataError(f"Unable to generate a {length}-ply legal continuation")


def synthetic_mate(rng: random.Random) -> dict:
    # Constructed endgames are structurally valid according to python-chess.
    # We make no retrograde proof that each occurs in an actual game.
    for _ in range(20000):
        board = chess.Board(None)
        side = rng.choice([chess.WHITE, chess.BLACK])
        board.turn = side
        count = rng.choice([3, 4, 4, 5])
        squares = rng.sample(list(chess.SQUARES), count)
        board.set_piece_at(squares[0], chess.Piece(chess.KING, side))
        board.set_piece_at(squares[1], chess.Piece(chess.KING, not side))
        board.set_piece_at(squares[2], chess.Piece(rng.choice([chess.QUEEN, chess.ROOK]), side))
        for sq in squares[3:]:
            board.set_piece_at(sq, chess.Piece(rng.choice([chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]), rng.choice([side, side, not side])))
        if board.is_valid() and not board.is_game_over() and mating_moves(board):
            return make_mate(fen(board), "synthetic_valid_position")
    raise DataError("Unable to generate a valid endgame mate-in-one")


def generate(seed: int, states: int, mates: int, lengths: list[int]) -> list[dict]:
    if states < 0 or mates < 0 or states + mates > 10000:
        raise DataError("Case counts must be nonnegative, at most 10,000 combined")
    if not lengths or any(n < 1 or n > 180 for n in lengths):
        raise DataError("State plies must be 1–180")
    rng = random.Random(seed)
    cases = special_cases()
    used = {case["id"] for case in cases}
    for i in range(states):
        for _ in range(100):
            case = random_state(rng, lengths[i % len(lengths)])
            if case["id"] not in used:
                cases.append(case)
                used.add(case["id"])
                break
        else:
            raise DataError("Unable to generate distinct state case")
    known = [
        make_mate(from_start("f2f3 e7e5 g2g4".split()), "legal_sequence"),
        make_mate(from_start("e2e4 e7e5 d1h5 b8c6 f1c4 g8f6".split()), "legal_sequence"),
        make_mate("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", "synthetic_valid_position"),
    ]
    for case in known[:mates]:
        cases.append(case)
        used.add(case["id"])
    for _ in range(max(0, mates - len(known))):
        for _ in range(200):
            case = synthetic_mate(rng)
            if case["id"] not in used:
                cases.append(case)
                used.add(case["id"])
                break
        else:
            raise DataError("Unable to generate distinct mate case")
    validate_cases(cases)
    return cases


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataError(f"{path}:{i}: malformed JSON: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise DataError(f"{path}:{i}: expected a JSON object")
            rows.append(record)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(canonical_json(row) + "\n")


def dataset_hash(cases: list[dict]) -> str:
    payload = "\n".join(canonical_json(case) for case in sorted(cases, key=lambda c: c["id"]))
    return sha256(payload.encode()).hexdigest()


def prompt(case: dict) -> str:
    if case["task"] == "state":
        moves = "\n".join(f"{i}. {m}" for i, m in enumerate(case["moves"], 1))
        return f"{STATE_INSTRUCTION}\n\nStarting FEN: {case['start_fen']}\nUCI plies:\n{moves}\n\nFinal FEN:"
    color = "White" if parse_board(case["start_fen"]).turn else "Black"
    return f"{MATE_INSTRUCTION}\n\nFEN: {case['start_fen']}\nSide to move: {color}\n\nUCI mating move:"


def evaluate(cases: list[dict], predictions: list[dict], model: str, mode: str, reveal: bool = False) -> dict:
    validate_cases(cases)
    if mode not in MODES or not model.strip():
        raise DataError("Model name and a valid access mode are required")
    case_ids = {case["id"] for case in cases}
    answers: dict[str, str] = {}
    for row in predictions:
        if not isinstance(row.get("id"), str) or not isinstance(row.get("answer"), str):
            raise DataError("Each prediction needs string id and answer fields")
        cid = row["id"]
        if cid not in case_ids:
            raise DataError(f"Prediction has an unknown case ID: {cid}")
        if cid in answers:
            raise DataError(f"Duplicate prediction: {cid}")
        answers[cid] = row["answer"]
    results = []
    groups = defaultdict(lambda: {"passed": 0, "total": 0})
    for case in cases:
        possible = expected(case)
        cid = case["id"]
        category = case["category"]
        raw = answers.get(cid)
        if raw is None:
            correct, reason = False, "missing"
        else:
            normal = " ".join(raw.split())
            if case["task"] == "mate":
                correct = normal in possible
                reason = "exact_mate" if correct else "not_a_valid_mating_uci"
            else:
                correct = normal in possible
                reason = "exact_fen" if correct else "wrong_fen"
        row = {"id": cid, "task": case["task"], "category": category, "correct": correct, "reason": reason}
        if reveal:
            row["response"] = raw
            row["accepted_answers"] = possible
        results.append(row)
        groups[category]["total"] += 1
        groups[category]["passed"] += int(correct)
    passed = sum(row["correct"] for row in results)
    count = len(results)
    return {
        "schema": "chesslab-run-v1", "model": model.strip(), "mode": mode,
        "dataset_sha256": dataset_hash(cases), "python_chess_version": chess.__version__,
        "passed": passed, "total": count, "accuracy": passed / count,
        "attempted": len(answers), "missing": count - len(answers),
        "by_category": dict(sorted(groups.items())), "results": results,
    }
