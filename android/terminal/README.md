# Terminal component

`src/` and `../app/src/main/cpp/termux.c` are the `terminal-view` and `terminal-emulator` libraries of
[termux-app](https://github.com/termux/termux-app) v0.118.3. They are derived from
[Terminal Emulator for Android](https://github.com/jackpal/Android-Terminal-Emulator) and are under the
[Apache License 2.0](LICENSE), as termux-app's `LICENSE.md` states.

Changed for JungleKit (each place is marked `JungleKit:`):

* `TerminalSession`: larger read buffers, for full-colour frames.
* `TerminalRenderer`: block elements (U+2580 to U+259F) are drawn as rectangles, so that they fill the
  cell whatever font the phone has, and backgrounds are drawn without seams between cells.
* `TerminalRenderer`, `WcWidth`: box drawing and blocks skip the width look-ups, several thousand a frame.
