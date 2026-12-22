// SPDX-License-Identifier: AGPL-3.0-or-later
package io.github.whp199.junglekit;

import android.content.Context;

import java.io.BufferedInputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/** Python, NumPy and JungleKit on the phone: unpacked from the APK once per version, and how to run them. */
final class PythonFiles {
    private PythonFiles() { }

    /** The folder with the files of this APK; unpacks them if an earlier start has not. */
    static File unpack(Context c) throws IOException {
        String id;
        try (InputStream in = c.getAssets().open("runtime.id")) {
            byte[] b = new byte[64];
            id = new String(b, 0, Math.max(0, in.read(b)), StandardCharsets.US_ASCII).trim();
        }
        File base = new File(c.getFilesDir(), "runtime");
        File done = new File(base, id);
        if (done.isDirectory()) return done;
        delete(base);                                   // another version, or an unpacking that was cut short
        File part = new File(base, id + ".part");
        String root = part.getCanonicalPath() + File.separator;
        byte[] buffer = new byte[1 << 16];
        try (ZipInputStream zip = new ZipInputStream(new BufferedInputStream(c.getAssets().open("runtime.zip"), 1 << 16))) {
            for (ZipEntry e; (e = zip.getNextEntry()) != null; ) {
                File f = new File(part, e.getName());
                if (!f.getCanonicalPath().startsWith(root)) throw new IOException("bad entry " + e.getName());
                File dir = f.getParentFile();
                if (!dir.isDirectory() && !dir.mkdirs()) throw new IOException("cannot create " + dir);
                try (OutputStream out = new FileOutputStream(f)) {
                    for (int n; (n = zip.read(buffer)) > 0; ) out.write(buffer, 0, n);
                }
                if (f.getName().endsWith(".so")) f.setReadOnly();
            }
        }
        if (!part.renameTo(done)) throw new IOException("cannot rename " + part);
        return done;
    }

    private static void delete(File f) {
        File[] inside = Files.isSymbolicLink(f.toPath()) ? null : f.listFiles();
        if (inside != null) for (File g : inside) delete(g);
        f.delete();
    }

    static String program(Context c) {
        return c.getApplicationInfo().nativeLibraryDir + "/libjunglekit.so";
    }

    static String[] arguments(Context c) {
        return new String[] {program(c), "-m", "junglekit"};
    }

    static File home(Context c) {
        return new File(c.getFilesDir(), "home");
    }

    /** The settings of the first start: hi-res blocks, which suit a phone's screen better than the ASCII mode. */
    static void firstSettings(Context c) throws IOException {
        File config = new File(home(c), ".config/junglekit/config.toml");
        if (config.exists()) return;
        Files.createDirectories(config.getParentFile().toPath());
        Files.write(config.toPath(), "render_mode = \"blocks\"\n".getBytes(StandardCharsets.US_ASCII));
    }

    static String[] environment(Context c, File runtime) {
        List<String> env = new ArrayList<>();
        for (Map.Entry<String, String> e : System.getenv().entrySet()) {
            if (e.getKey().startsWith("ANDROID_")) env.add(e.getKey() + "=" + e.getValue());
        }
        env.add("HOME=" + home(c));
        env.add("XDG_CACHE_HOME=" + c.getCacheDir());
        env.add("TMPDIR=" + c.getCacheDir());
        env.add("PATH=/system/bin");
        env.add("LANG=C.UTF-8");
        env.add("TERM=xterm-256color");
        env.add("COLORTERM=truecolor");
        env.add("JUNGLEKIT_HOSTED=1");              // there are buttons: no key hints
        env.add("LD_LIBRARY_PATH=" + c.getApplicationInfo().nativeLibraryDir);
        env.add("PYTHONHOME=" + runtime);
        env.add("PYTHONPATH=" + runtime + "/app");
        env.add("PYTHONNOUSERSITE=1");
        env.add("PYTHONDONTWRITEBYTECODE=1");
        return env.toArray(new String[0]);
    }
}
