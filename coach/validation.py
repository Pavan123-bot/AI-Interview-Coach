"""Input validation.  Every function raises ValidationError with a user-readable message."""
from __future__ import annotations
from pathlib import Path
from . import config


class ValidationError(ValueError):
    pass


def validate_upload_name(filename: str) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext not in config.SUPPORTED_UPLOADS:
        raise ValidationError(f"Unsupported file type '{ext or filename}'. Supported: {', '.join(config.SUPPORTED_UPLOADS)}")
    return ext


def validate_upload_size(path_or_file) -> None:
    """Reject files larger than config.MAX_UPLOAD_MB."""
    import os
    if isinstance(path_or_file, (str, Path)):
        n = os.path.getsize(path_or_file)
    elif hasattr(path_or_file, "getbuffer"):
        n = len(path_or_file.getbuffer())
    else:
        pos = path_or_file.tell(); path_or_file.seek(0, 2); n = path_or_file.tell(); path_or_file.seek(pos)
    if n > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise ValidationError(f"This file is too large ({n / 1048576:.1f} MB). The limit is {config.MAX_UPLOAD_MB} MB.")


def validate_document(text: str, kind: str = "resume") -> str:
    t = (text or "").strip()
    if not t:
        raise ValidationError(f"The {kind} is empty.")
    if len(t) < config.MIN_TEXT_CHARS:
        raise ValidationError(f"The {kind} is too short to analyse ({len(t)} characters; need at least {config.MIN_TEXT_CHARS}).")
    if len(t) > config.MAX_TEXT_CHARS:
        raise ValidationError(f"The {kind} is too long ({len(t):,} characters; the limit is {config.MAX_TEXT_CHARS:,}).")
    return t


def validate_answer(text: str) -> str:
    t = (text or "").strip()
    if not t:
        raise ValidationError("The answer is empty. Please write or record an answer before submitting.")
    if len(t) > config.MAX_ANSWER_CHARS:
        raise ValidationError(f"The answer is too long ({len(t):,} characters; the limit is {config.MAX_ANSWER_CHARS:,}). Please shorten it.")
    return t


def validate_question_count(n) -> int:
    try:
        n = int(n)
    except (TypeError, ValueError):
        raise ValidationError(f"Number of questions must be an integer, got {n!r}.")
    if not config.MIN_QUESTIONS <= n <= config.MAX_QUESTIONS:
        raise ValidationError(f"Number of questions must be between {config.MIN_QUESTIONS} and {config.MAX_QUESTIONS}.")
    return n


def validate_difficulty(d: str) -> str:
    if d not in config.DIFFICULTY_LEVELS:
        raise ValidationError(f"Invalid difficulty {d!r}. Choose one of {config.DIFFICULTY_LEVELS}.")
    return d


def validate_mode(mode: str) -> str:
    if mode not in config.INTERVIEW_MODES:
        raise ValidationError(f"Invalid interview mode {mode!r}. Choose one of {config.INTERVIEW_MODES}.")
    return mode


def validate_role(role: str) -> str:
    if role not in config.TARGET_ROLES:
        raise ValidationError(f"Unknown target role {role!r}. Choose one of {config.TARGET_ROLES}.")
    return role
