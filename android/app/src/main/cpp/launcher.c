// SPDX-License-Identifier: AGPL-3.0-or-later
// The Python interpreter as a program of its own. It runs apart from the Java process, so that JungleKit
// can fork its audio engine and sound builders as it does on Linux.
#include <Python.h>

int main(int argc, char **argv) { return Py_BytesMain(argc, argv); }
