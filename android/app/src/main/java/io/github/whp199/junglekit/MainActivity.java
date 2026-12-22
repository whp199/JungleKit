// SPDX-License-Identifier: AGPL-3.0-or-later
package io.github.whp199.junglekit;

import android.app.Activity;
import android.content.ComponentName;
import android.content.Intent;
import android.content.ServiceConnection;
import android.content.res.Configuration;
import android.graphics.Color;
import android.graphics.Typeface;
import android.media.AudioManager;
import android.os.Build;
import android.os.Bundle;
import android.os.IBinder;
import android.util.Log;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.WindowManager;
import android.view.inputmethod.InputMethodManager;
import android.widget.FrameLayout;
import android.widget.TextView;

import com.termux.terminal.TerminalSession;
import com.termux.view.TerminalView;
import com.termux.view.TerminalViewClient;

import java.io.File;

/**
 * Shows the running JungleKit in a full-screen terminal. A tap brings up the buttons, a long press the
 * keyboard, a pinch changes the size. Back leaves the music playing: PlayerService has it.
 */
public final class MainActivity extends Activity implements TerminalViewClient, ServiceConnection, PlayerService.Screen {
    private static final String TAG = "JungleKit";
    /** Columns across the short and the long side of the screen, before any pinch. */
    private static final int COLUMNS_SHORT = 80, COLUMNS_LONG = 150;

    private FrameLayout root;
    private TerminalView terminal;
    private TextView note;
    private Controls controls;
    private PlayerService player;
    private boolean visible;
    /** Unpacked while the user was elsewhere: JungleKit starts when they come back. */
    private File waiting;
    private int textSize;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        setVolumeControlStream(AudioManager.STREAM_MUSIC);
        root = new FrameLayout(this);
        root.setBackgroundColor(Color.BLACK);
        setContentView(root);
        hideBars();
        note = message(getString(R.string.unpacking));
        bindService(new Intent(this, PlayerService.class), this, BIND_AUTO_CREATE);
    }

    @Override
    public void onServiceConnected(ComponentName name, IBinder link) {
        player = ((PlayerService.Link) link).service();
        player.setScreen(this);
        if (player.session() != null) {                 // it has been playing all along
            show(player.session());
            return;
        }
        new Thread(() -> {
            try {
                File runtime = PythonFiles.unpack(this);
                PythonFiles.firstSettings(this);
                runOnUiThread(() -> { if (visible) show(player.begin(runtime)); else waiting = runtime; });
            } catch (Exception e) {
                Log.e(TAG, "unpack", e);
                runOnUiThread(() -> note.setText(getString(R.string.unpack_failed, e.getMessage())));
            }
        }, "unpack").start();
    }

    private TextView message(String text) {
        TextView v = new TextView(this);
        v.setText(text);
        v.setTextColor(Color.LTGRAY);
        v.setTextSize(18);
        v.setGravity(Gravity.CENTER);
        v.setPadding(48, 48, 48, 48);
        root.addView(v);
        return v;
    }

    @Override public void onServiceDisconnected(ComponentName name) { }

    private void show(TerminalSession session) {
        root.removeView(note);
        terminal = new TerminalView(this, null);
        terminal.setTerminalViewClient(this);
        terminal.setFocusable(true);
        terminal.setFocusableInTouchMode(true);
        fitText();
        terminal.setTypeface(Typeface.MONOSPACE);
        root.addView(terminal);
        terminal.attachSession(session);
        terminal.requestFocus();
        controls = new Controls(this, () -> { if (player.isPlaying()) player.pause(); else player.play(); }, player::press);
        root.addView(controls);
        placeControls();
        onPlaying(player.isPlaying());
        player.setVisible(visible);
    }

    /** At the bottom, above the line where JungleKit says what is playing. */
    private void placeControls() {
        android.util.DisplayMetrics m = getResources().getDisplayMetrics();
        int edge = Math.round(8 * m.density), wide = Math.round(600 * m.density);
        FrameLayout.LayoutParams p = new FrameLayout.LayoutParams(Math.min(m.widthPixels - 2 * edge, Math.round(760 * m.density)),
            FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
        p.bottomMargin = 2 * textSize + edge;
        controls.setLayoutParams(p);
        controls.build(m.widthPixels >= wide);
    }

    /** The largest text that still gives the wanted number of columns. */
    private void fitText() {
        android.util.DisplayMetrics m = getResources().getDisplayMetrics();
        int columns = m.widthPixels > m.heightPixels ? COLUMNS_LONG : COLUMNS_SHORT;
        android.graphics.Paint p = new android.graphics.Paint();
        p.setTypeface(Typeface.MONOSPACE);
        p.setTextSize(100);
        textSize = Math.max(6, (int) (m.widthPixels / (float) columns / p.measureText("X") * 100));
        terminal.setTextSize(textSize);
    }

    // -- the player's events
    @Override public void onDrawn() { if (terminal != null) terminal.onScreenUpdated(); }

    @Override
    public void onPlaying(boolean playing) {
        if (controls == null) return;
        if (playing != controls.isPlaying()) controls.setPlaying(playing);
        terminal.setAlpha(playing ? 1f : 0.45f);
        if (playing) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }

    @Override
    public void onEnded(boolean ok) {
        if (ok) { finishAndRemoveTask(); return; }
        if (controls != null) root.removeView(controls);        // the terminal shows what went wrong
        controls = null;
    }

    // -- the activity
    @Override
    protected void onStart() {
        super.onStart();
        visible = true;
        if (terminal != null) player.setVisible(true);
        else if (waiting != null) { show(player.begin(waiting)); waiting = null; }
    }

    @Override
    protected void onStop() {
        visible = false;
        if (terminal != null) player.setVisible(false);
        super.onStop();
    }

    /** Before Android 12, Back would end the activity; since then it does this by itself. */
    @SuppressWarnings("deprecation")
    @Override
    public void onBackPressed() { moveTaskToBack(true); }

    @Override
    protected void onDestroy() {
        if (player != null) player.setScreen(null);
        unbindService(this);
        super.onDestroy();
    }

    @Override
    public void onConfigurationChanged(Configuration c) {
        super.onConfigurationChanged(c);
        if (terminal != null) fitText();
        if (controls != null) placeControls();
    }

    @Override
    public void onWindowFocusChanged(boolean focus) {
        super.onWindowFocusChanged(focus);
        if (focus) hideBars();
    }

    @SuppressWarnings("deprecation")
    private void hideBars() {
        if (Build.VERSION.SDK_INT >= 30) {
            getWindow().setDecorFitsSystemWindows(false);
            WindowInsetsController c = getWindow().getInsetsController();
            if (c != null) {
                c.hide(WindowInsets.Type.systemBars());
                c.setSystemBarsBehavior(WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
            }
        } else {
            getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                | View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION);
        }
    }

    // -- the view's events
    @Override
    public float onScale(float scale) {
        if (scale > 0.9f && scale < 1.1f) return scale;
        textSize = Math.max(6, Math.min(80, textSize + (scale > 1 ? 1 : -1)));
        terminal.setTextSize(textSize);
        return 1f;
    }
    @Override
    public void onSingleTapUp(MotionEvent e) {
        if (controls == null) return;
        controls.toggle();
        if (controls.getVisibility() == View.VISIBLE) player.say(PlayerService.PEEK);
    }
    @Override
    public boolean onLongPress(MotionEvent e) {                 // in place of the terminal's text selection
        getSystemService(InputMethodManager.class).showSoftInput(terminal, 0);
        return true;
    }
    @Override public boolean shouldBackButtonBeMappedToEscape() { return false; }
    @Override public boolean shouldEnforceCharBasedInput() { return true; }
    @Override public boolean shouldUseCtrlSpaceWorkaround() { return false; }
    @Override public boolean isTerminalViewSelected() { return true; }
    @Override public void copyModeChanged(boolean on) { }
    @Override public boolean onKeyDown(int code, KeyEvent e, TerminalSession s) { return false; }
    @Override public boolean onKeyUp(int code, KeyEvent e) { return false; }
    @Override public boolean readControlKey() { return false; }
    @Override public boolean readAltKey() { return false; }
    @Override public boolean readShiftKey() { return false; }
    @Override public boolean readFnKey() { return false; }
    @Override public boolean onCodePoint(int c, boolean ctrl, TerminalSession s) { return false; }
    @Override public void onEmulatorSet() { }

    @Override public void logError(String t, String m) { Log.e(t, m); }
    @Override public void logWarn(String t, String m) { Log.w(t, m); }
    @Override public void logInfo(String t, String m) { Log.i(t, m); }
    @Override public void logDebug(String t, String m) { }
    @Override public void logVerbose(String t, String m) { }
    @Override public void logStackTraceWithMessage(String t, String m, Exception e) { Log.e(t, m, e); }
    @Override public void logStackTrace(String t, Exception e) { Log.e(t, "", e); }
}
