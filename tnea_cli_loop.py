import argparse

from tnea_utils import (
    DEFAULT_MODELS,
    OllamaError,
    ask_ollama,
    build_context,
    build_prompt,
    filter_cutoff_matches,
    load_cutoff_data,
    normalize_category,
    summarize_matches,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TNEA cutoff search and counselor assistant")
    parser.add_argument("--csv", dest="csv_path", default=None, help="Path to Cutoff_1_processed.csv")
    parser.add_argument("--model", choices=DEFAULT_MODELS, default=DEFAULT_MODELS[0], help="Ollama model")
    parser.add_argument("--category", choices=["OC", "BC", "BCM", "MBC", "SC", "SCA"], default=None)
    parser.add_argument("--cutoff", type=float, default=None, help="Student cutoff value")
    return parser


def prompt_category() -> str:
    while True:
        raw = input("Enter category (OC/BC/BCM/MBC/SC/SCA): ").strip()
        try:
            return normalize_category(raw)
        except ValueError as exc:
            print(exc)


def prompt_cutoff() -> float:
    while True:
        raw = input("Enter cutoff value (0-200): ").strip()
        try:
            value = float(raw)
        except ValueError:
            print("Please enter a valid number.")
            continue

        if 0 <= value <= 200:
            return value
        print("Cutoff must be between 0 and 200.")


def prompt_question() -> str:
    return input("\nAsk your counselor-style question (or type 'exit' to quit): ").strip()


def main() -> None:
    print("🎓 TNEA Cutoff Search & Counselor Assistant\n")

    parser = build_parser()
    args = parser.parse_args()

    try:
        df = load_cutoff_data(args.csv_path)
    except Exception as exc:
        print(f"❌ {exc}")
        return

    category = args.category or prompt_category()
    cutoff_value = args.cutoff if args.cutoff is not None else prompt_cutoff()

    filtered = filter_cutoff_matches(df, category, cutoff_value)
    summary = summarize_matches(filtered)

    print("\n📊 Matching Colleges & Branches")
    print(f"Matches: {summary['matches']} | Colleges: {summary['colleges']} | Branches: {summary['branches']}")
    if filtered.empty:
        print("No matches found for the selected cutoff.")
    else:
        print(filtered.loc[:, ["college_code", "college_name", "branch_name", category]].head(10).to_string(index=False))

    while True:
        user_question = prompt_question()
        if user_question.lower() in {"exit", "quit", "bye"}:
            print("\n👋 Session ended. Good luck with your admissions!")
            break
        if not user_question:
            print("Please enter a question.")
            continue

        context = build_context(filtered, category, limit=5)
        prompt = build_prompt(category, cutoff_value, context, user_question)
        print("\n🤖 Thinking... please wait\n")

        try:
            advice = ask_ollama(args.model, prompt)
        except OllamaError as exc:
            print(f"❌ {exc}")
            continue

        print("🎯 Counselor Advice:\n")
        print(advice)


if __name__ == "__main__":
    main()
