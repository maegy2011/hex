# Hex Android agent guide

This repository is **Android only**. Desktop (Rust/Rune), iOS and the website are gone from the
`mobile-only` branch. Do not reintroduce them.

## Layout

- `android/` is the Gradle project. Run every Gradle command from that directory.
- `android/sounds/` holds the dictation sound sets copied into generated assets at build time.
- `android/test-fixtures/hex-words/` holds the shared `.hexwords` cases used by JVM tests.
- `docs/specs/hex-words.md` is the file-format contract.

## Rules

- Branch from `mobile-only`; open pull requests against `mobile-only`.
- Use `./gradlew test assembleDebug` for local verification. Release builds need a private
  upload keystore outside the repository.
- Never commit `android/local.properties`, keystores, build outputs or private transcripts.
- Keep `docs/specs/hex-words.md` and `android/test-fixtures/hex-words/` in sync when changing
  `.hexwords` behaviour.
- No force pushes and no destructive deletes without explicit approval.
