// Default live Hugging Face Space backend origin (overridable via NEXT_PUBLIC_API_URL).
const PRODUCTION_BACKEND_ORIGIN = 'https://yashasvi2007-neuroscan-backend.hf.space';
const LOCAL_BACKEND_ORIGIN = 'http://localhost:8000';

/**
 * Normalize a backend origin or API base URL into `<origin>/api/v1`
 * with zero trailing slashes and zero duplicate `/api/v1` segments.
 */
export function normalizeApiBase(rawUrl: string): string {
  const trimmed = rawUrl.trim().replace(/\/+$/, '');
  if (!trimmed) return '';
  return /\/api\/v1$/i.test(trimmed) ? trimmed : `${trimmed}/api/v1`;
}

/**
 * Resolve the active backend API base URL across Vercel, Hugging Face Spaces, and local dev.
 * Supports NEXT_PUBLIC_API_URL, NEXT_PUBLIC_BACKEND_URL, and NEXT_PUBLIC_API_BASE_URL.
 */
export function resolveApiBase(): string {
  const envUrl =
    process.env.NEXT_PUBLIC_API_URL ||
    process.env.NEXT_PUBLIC_BACKEND_URL ||
    process.env.NEXT_PUBLIC_API_BASE_URL ||
    '';

  if (envUrl.trim()) {
    return normalizeApiBase(envUrl);
  }

  const defaultOrigin =
    process.env.NODE_ENV === 'production'
      ? PRODUCTION_BACKEND_ORIGIN
      : LOCAL_BACKEND_ORIGIN;

  return normalizeApiBase(defaultOrigin);
}

export const API_BASE = resolveApiBase();
