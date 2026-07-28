from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

CUT_OFF_COLUMNS = ["OC", "BC", "BCM", "MBC", "SC", "SCA"]
REQUIRED_COLUMNS = ["college_code", "college_name", "branch_name", *CUT_OFF_COLUMNS]
DEFAULT_CSV_NAME = "Cutoff_1_processed.csv"
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODELS = ["llama3.1:8b "]


class OllamaError(RuntimeError):
    pass


def project_root() -> Path:
    return Path(__file__).resolve().parent


def resolve_data_path(csv_path: str | Path | None = None) -> Path:
    if csv_path:
        candidate = Path(csv_path).expanduser()
        if candidate.exists():
            return candidate

    candidates = [
        project_root() / DEFAULT_CSV_NAME,
        Path.cwd() / DEFAULT_CSV_NAME,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    searched = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find {DEFAULT_CSV_NAME}. Searched:\n{searched}")


def load_cutoff_data(csv_path: str | Path | None = None) -> pd.DataFrame:
    path = resolve_data_path(csv_path)
    df = pd.read_csv(path)
    df.columns = [str(col).strip() for col in df.columns]

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    numeric_columns = [column for column in CUT_OFF_COLUMNS if column in df.columns]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    return df.fillna(0)


def normalize_category(category: str) -> str:
    normalized = category.strip().upper()
    if normalized not in CUT_OFF_COLUMNS:
        raise ValueError(f"Invalid category '{category}'. Choose one of: {', '.join(CUT_OFF_COLUMNS)}")
    return normalized


def filter_cutoff_matches(df: pd.DataFrame, category: str, cutoff_value: float) -> pd.DataFrame:
    normalized_category = normalize_category(category)
    matches = df[df[normalized_category] <= float(cutoff_value)].copy()
    if matches.empty:
        return matches

    return matches.sort_values(
        by=[normalized_category, "college_name", "branch_name"],
        ascending=[False, True, True],
    )


def build_context(matches: pd.DataFrame, category: str, limit: int = 5) -> str:
    normalized_category = normalize_category(category)
    if matches.empty:
        return "No matching colleges were found for the selected cutoff."

    columns = ["college_name", "branch_name", normalized_category]
    return matches.loc[:, columns].head(limit).to_string(index=False)


def build_prompt(category: str, cutoff_value: float, context: str, question: str) -> str:
    normalized_category = normalize_category(category)
    return (
        "You are a friendly TNEA admission counselor.\n"
        f"The student cutoff category is {normalized_category} with value {cutoff_value}.\n"
        "Use the matching colleges and branches below as your main context.\n\n"
        f"{context}\n\n"
        f"Question: {question}\n\n"
        "Answer clearly, practically, and with short bullet points when useful."
    )


def ask_ollama(
    model: str,
    prompt: str,
    *,
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = 60,
) -> str:
    payload = {"model": model, "prompt": prompt, "stream": False}
    try:
        response = requests.post(base_url, json=payload, timeout=timeout)
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:
        raise OllamaError(f"Could not reach Ollama at {base_url}: {exc}") from exc

    try:
        data = response.json()
    except ValueError as exc:
        raise OllamaError("Ollama returned invalid JSON.") from exc

    answer = data.get("response")
    if not answer:
        raise OllamaError("Ollama response did not include an answer.")
    return answer


def summarize_matches(matches: pd.DataFrame) -> dict[str, int]:
    if matches.empty:
        return {"matches": 0, "colleges": 0, "branches": 0}

    return {
        "matches": int(len(matches)),
        "colleges": int(matches["college_name"].nunique()),
        "branches": int(matches["branch_name"].nunique()),
    }
