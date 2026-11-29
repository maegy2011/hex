# Hex for Android

Hold the Hex key, speak, release: the text lands in the current app. Hex for Android is local
voice dictation and a keyboard for Android 12+ (ARM64). Speech stays on the phone.

This fork keeps only the Android app. The desktop and iOS sources were removed on the
`mobile-only` branch; the history still contains them.

## Build

```sh
cd android
./gradlew test assembleDebug
```

See [`android/README.md`](android/README.md) for setup, speech models, keyboard behaviour,
Preview releases and Play packaging.

## Contract

The `.hexwords` import/export format is specified in
[`docs/specs/hex-words.md`](docs/specs/hex-words.md). The shared cases live in
[`android/test-fixtures/hex-words/`](android/test-fixtures/hex-words/).
