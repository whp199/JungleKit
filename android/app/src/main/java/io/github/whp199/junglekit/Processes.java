// SPDX-License-Identifier: AGPL-3.0-or-later
package io.github.whp199.junglekit;

import android.system.ErrnoException;
import android.system.Os;
import android.system.OsConstants;
import android.util.Log;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;

/** Stops and resumes a process with everything it has started: the picture, the sound engine, its helpers. */
final class Processes {
    private Processes() { }

    /** Parents first: a stopped process starts no more children. */
    static void stop(int pid) {
        send(pid, OsConstants.SIGSTOP);
        for (int child : children(pid)) stop(child);
    }

    /** Children first: they are at work again before their parent looks at them. */
    static void resume(int pid) {
        for (int child : children(pid)) resume(child);
        send(pid, OsConstants.SIGCONT);
    }

    /** Asks a process to end. */
    static void end(int pid) { send(pid, OsConstants.SIGTERM); }

    private static void send(int pid, int signal) {
        if (pid <= 0) return;
        try {
            Os.kill(pid, signal);
        } catch (ErrnoException e) {
            Log.w("JungleKit", "signal " + signal + " to " + pid + ": " + e.getMessage());
        }
    }

    /** From /proc, where Android shows an app its own processes only. */
    private static List<Integer> children(int parent) {
        List<Integer> found = new ArrayList<>();
        String[] names = new File("/proc").list();
        if (names == null) return found;
        for (String name : names) {
            if (!Character.isDigit(name.charAt(0))) continue;
            try {
                String stat = new String(Files.readAllBytes(new File("/proc/" + name, "stat").toPath()), StandardCharsets.ISO_8859_1);
                // "pid (name) state parent ...", where the name may hold anything
                String[] rest = stat.substring(stat.lastIndexOf(')') + 2).split(" ");
                if (Integer.parseInt(rest[1]) == parent) found.add(Integer.parseInt(name));
            } catch (IOException | RuntimeException e) {
                // it has ended meanwhile
            }
        }
        return found;
    }
}
