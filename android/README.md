# JungleKit for Android

An ordinary app: no Termux, and it asks for no permissions. For 64-bit phones with Android 8 or newer.

The app runs JungleKit as it is. It carries Python 3.14, NumPy and JungleKit, unpacks them at the first
start, and runs `python -m junglekit` as a process of its own in a full-screen terminal view. Sound goes
through `junglekit/audio/aaudio.py`, as in Termux.

A tap shows the buttons: pause, next track, drop, scene, style and mood. A pinch changes the size. A long
press opens the keyboard, for the rest of JungleKit's keys (mixer, tempo, help).

Back and Home leave the music playing, with controls on the lock screen and among the notifications.
Swiping the app away from the recent apps closes it, as does the cross in those controls.

## How it plays on without the screen

`PlayerService` owns the terminal session, and the activity only shows it. The two sides speak through the
terminal: the app writes escape sequences no key sends (`_TILDE_KEYS` in `junglekit/term.py`: hide, show,
hush, unhush, peek), and JungleKit writes the track, style and mood into the terminal's title.

- Out of sight, JungleKit draws nothing.
- A pause fades the sound out, then stops all of JungleKit's processes (SIGSTOP). A paused app uses no
  processor time, and the music goes on from the same place.
- It pauses for calls and goes on after them, and pauses when another app plays or headphones come off.

## Build

Needs Python 3.14 (`prepare.py` compiles the modules for the phone), a JDK (17 or newer), and the Android
SDK with an NDK.

    python3 prepare.py arm64                      # Python, NumPy, JungleKit -> build/stage/arm64
    ./gradlew :app:assembleArm64Release           # -> app/build/outputs/apk/arm64/release

Run `prepare.py` again after every change to JungleKit. For the emulator: `prepare.py x86_64`, then
`:app:assembleX86_64Debug`.

The release APK is signed with the key named in `~/.config/junglekit-android/signing.properties`
(`storeFile`, `storePassword`, `keyAlias`, `keyPassword`); without that file it is left unsigned. Android
updates an app only when the key stays the same: keep a copy of that folder somewhere safe, and out of this
repository. A lost key means that everyone has to uninstall the app before they can get a newer one.

## Parts

| | |
|---|---|
| `prepare.py` | downloads (checked against SHA-256) and stages everything that is not Java |
| `app/src/main/java` | the player service, the activity and its buttons, and the unpacking and environment of the Python process |
| `app/src/main/cpp/launcher.c` | the Python interpreter as a program |
| `terminal/` | Termux's terminal view, Apache License 2.0: see its README |
