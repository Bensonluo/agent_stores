"""Copy only local model settings into a private, temporary Compose env file."""

import os
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
DESTINATION = Path('/private/tmp/agent-store-visitor-dev-model.env')
ALLOWED = {
    'OPENAI_API_KEY', 'OPENAI_MODEL', 'OPENAI_EMBEDDING_MODEL', 'OPENAI_BASE_URL',
    'ANTHROPIC_API_KEY', 'ANTHROPIC_MODEL', 'GLM_API_KEY', 'GLM_MODEL',
    'GLM_LIGHT_MODEL', 'GLM_FALLBACK_API_KEY', 'GLM_BASE_URL', 'GLM_EMBEDDING_BASE_URL',
    'MINIMAX_API_KEY', 'MINIMAX_MODEL', 'MINIMAX_LIGHT_MODEL', 'MINIMAX_BASE_URL',
    'KIMI_API_KEY', 'KIMI_MODEL', 'KIMI_INTENT_MODEL', 'KIMI_BASE_URL',
    'EMBEDDING_PROVIDER', 'EMBEDDING_MODEL', 'EMBEDDING_CACHE_TTL', 'EMBEDDING_DEVICE',
}


def model_settings(values: dict[str, str | None]) -> dict[str, str | None]:
    """Keep ingestion and query embeddings on the same provider-native model."""
    selected = {key: value for key, value in values.items() if key in ALLOWED}
    provider = (selected.get('EMBEDDING_PROVIDER') or 'local').lower()
    if provider == 'glm':
        selected['EMBEDDING_MODEL'] = 'embedding-2'
    elif provider == 'openai':
        selected['EMBEDDING_MODEL'] = selected.get('OPENAI_EMBEDDING_MODEL') or 'text-embedding-3-small'
    return selected


def main() -> None:
    source = ROOT / '.env'
    if not source.is_file():
        raise SystemExit('Project .env is missing; configure model access before starting.')
    values = model_settings(dict(dotenv_values(source)))
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_NOFOLLOW', 0)
    descriptor = os.open(DESTINATION, flags, 0o600)
    os.fchmod(descriptor, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
        for key in sorted(ALLOWED):
            value = values.get(key)
            if value is None:
                continue
            if '\n' in value or '\r' in value:
                raise SystemExit('A model configuration value contains a newline.')
            escaped = value.replace('\\', '\\\\').replace("'", "\\'")
            stream.write(f"{key}='{escaped}'\n")
    print('Prepared private local model configuration.')


if __name__ == '__main__':
    main()
