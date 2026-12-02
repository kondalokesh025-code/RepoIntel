ALIASES = {
    "python3": "python",
    "python 3": "python",
    "ipython": "python",
    "py": "python",
}

TREE_SITTER_LANGUAGES = {
    "python": "python",
}


def normalize_language(language):
    if not isinstance(language, str):
        return None

    cleaned = language.strip().lower()
    return ALIASES.get(cleaned, cleaned) if cleaned else None