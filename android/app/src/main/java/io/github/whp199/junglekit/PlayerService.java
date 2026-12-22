// SPDX-License-Identifier: AGPL-3.0-or-later
package io.github.whp199.junglekit;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.Icon;
import android.media.AudioAttributes;
import android.media.AudioFocusRequest;
import android.media.AudioManager;
import android.media.MediaMetadata;
import android.media.session.MediaSession;
import android.media.session.PlaybackState;
import android.os.Binder;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.PowerManager;
import android.util.Log;

import com.termux.terminal.TerminalSession;
import com.termux.terminal.TerminalSessionClient;

import java.io.File;

/**
 * Owns the running JungleKit, so that the music goes on without the screen, and answers the phone's media
 * controls. A pause fades the sound out and then stops JungleKit's processes: it costs no battery, and the
 * music goes on from the same place.
 */
public final class PlayerService extends Service implements TerminalSessionClient, AudioManager.OnAudioFocusChangeListener {
    private static final String TAG = "JungleKit", CHANNEL = "playing";
    private static final String PLAY = "play", PAUSE = "pause", NEXT = "next", CLOSE = "close";
    /** What JungleKit understands beside its keys: see _TILDE_KEYS in junglekit/term.py. */
    static final String HIDE = "\033[90~", SHOW = "\033[91~", HUSH = "\033[92~", UNHUSH = "\033[93~", PEEK = "\033[94~";
    /** From the word to fade out until the silence has reached the speaker. */
    private static final int FADE_MS = 500;
    /** JungleKit saves its settings when it is asked to end; after this long it is ended. */
    private static final int CLOSE_MS = 3000;

    /** The activity, while there is one. */
    interface Screen {
        void onDrawn();
        void onPlaying(boolean playing);
        /** @param ok false when JungleKit stopped by itself with an error, which the terminal shows. */
        void onEnded(boolean ok);
    }

    final class Link extends Binder { PlayerService service() { return PlayerService.this; } }

    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable freeze = this::freeze;
    private Screen screen;
    private TerminalSession session;
    private MediaSession media;
    private AudioManager audio;
    private AudioFocusRequest focus;
    private PowerManager.WakeLock awake;
    private Bitmap art;
    private boolean playing, frozen, closing, foreground;
    /** Paused for a call or the like: goes on when that is over. */
    private boolean interrupted;

    /** Headphones came off: do not go on through the speaker. */
    private final BroadcastReceiver unplugged = new BroadcastReceiver() {
        @Override public void onReceive(Context c, Intent i) { pause(); }
    };

    // -- for the activity
    @Override public IBinder onBind(Intent i) { return new Link(); }

    TerminalSession session() { return session; }
    boolean isPlaying() { return playing; }

    void setScreen(Screen s) { screen = s; }

    /** The screen came into sight or went out of it. */
    void setVisible(boolean on) {
        say(on ? SHOW : HIDE);
        if (on) toForeground();
    }

    /** Android lets only an app in sight do this. When the user has left already, the next look at it does. */
    private void toForeground() {
        if (foreground || closing || session == null || !session.isRunning()) return;
        try {
            startForegroundService(new Intent(this, PlayerService.class));
        } catch (IllegalStateException e) {
            Log.w(TAG, "not in the foreground yet", e);
        }
    }

    /** Starts JungleKit; it runs once a terminal view has given the session its size. */
    TerminalSession begin(File runtime) {
        session = new TerminalSession(PythonFiles.program(this), PythonFiles.home(this).getPath(),
            PythonFiles.arguments(this), PythonFiles.environment(this, runtime), 100, this);
        media.setActive(true);
        registerReceiver(unplugged, new IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY));
        audio.requestAudioFocus(focus);
        playing = true;
        awake.acquire();
        toForeground();
        tell();
        return session;
    }

    /** A key press, or a word of ours. Any key also ends a pause. */
    void press(String key) {
        play();
        say(key);
    }

    void say(String text) {
        if (session != null && session.isRunning()) session.write(text);
    }

    void play() {
        interrupted = false;
        if (session == null || playing || closing) return;
        if (audio.requestAudioFocus(focus) != AudioManager.AUDIOFOCUS_REQUEST_GRANTED) return;    // a call
        playing = true;
        awake.acquire();
        handler.removeCallbacks(freeze);
        if (frozen) Processes.resume(session.getPid());
        frozen = false;
        say(UNHUSH);
        tell();
    }

    void pause() {
        interrupted = false;
        if (!playing) return;
        audio.abandonAudioFocusRequest(focus);
        silence();
    }

    private void silence() {
        playing = false;
        say(HUSH);
        handler.postDelayed(freeze, FADE_MS);
        tell();
    }

    private void freeze() {
        if (playing || closing || session == null || session.getPid() <= 0) return;
        Processes.stop(session.getPid());
        frozen = true;
        if (awake.isHeld()) awake.release();
    }

    /** Ends JungleKit, and the app with it. */
    void close() {
        if (closing) return;
        closing = true;
        handler.removeCallbacks(freeze);
        if (session == null || session.getPid() <= 0) { ended(true); return; }
        Processes.end(session.getPid());
        if (frozen) Processes.resume(session.getPid());
        frozen = false;
        handler.postDelayed(this::kill, CLOSE_MS);
    }

    private void kill() {
        if (session != null && session.getPid() > 0) session.finishIfRunning();     // 0: it has not started yet
    }

    private void ended(boolean ok) {
        playing = false;
        if (awake.isHeld()) awake.release();
        audio.abandonAudioFocusRequest(focus);
        media.setActive(false);
        stopForeground(STOP_FOREGROUND_REMOVE);
        stopSelf();
        if (screen != null) screen.onEnded(ok);
    }

    // -- the service
    @Override
    public void onCreate() {
        super.onCreate();
        audio = getSystemService(AudioManager.class);
        awake = getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "JungleKit:playing");
        awake.setReferenceCounted(false);
        focus = new AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
            .setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC).build())
            .setOnAudioFocusChangeListener(this, handler).build();
        NotificationChannel ch = new NotificationChannel(CHANNEL, getString(R.string.channel), NotificationManager.IMPORTANCE_LOW);
        ch.setShowBadge(false);
        getSystemService(NotificationManager.class).createNotificationChannel(ch);

        int size = Math.round(160 * getResources().getDisplayMetrics().density);
        art = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(art);
        for (int id : new int[] {R.drawable.ic_background, R.drawable.ic_foreground}) {
            Drawable d = getDrawable(id);
            d.setBounds(0, 0, size, size);
            d.draw(canvas);
        }

        media = new MediaSession(this, TAG);
        media.setSessionActivity(openApp());
        media.setCallback(new MediaSession.Callback() {
            @Override public void onPlay() { play(); }
            @Override public void onPause() { pause(); }
            @Override public void onStop() { pause(); }
            @Override public void onSkipToNext() { press("n"); }
            @Override public void onCustomAction(String action, Bundle extras) { if (CLOSE.equals(action)) close(); }
        }, handler);
    }

    @Override
    public int onStartCommand(Intent i, int flags, int id) {
        String what = i == null || i.getAction() == null ? "" : i.getAction();
        startForeground(1, notification());         // owed for every startForegroundService
        foreground = true;
        switch (what) {
            case PLAY: play(); break;
            case PAUSE: pause(); break;
            case NEXT: press("n"); break;
            case CLOSE: close(); break;
        }
        if (session == null) close();               // a button of a notification that outlived the music
        return START_NOT_STICKY;
    }

    /** Swiped away from the recent apps: that closes it. */
    @Override public void onTaskRemoved(Intent i) { close(); }

    @Override
    public void onDestroy() {
        handler.removeCallbacksAndMessages(null);
        if (session != null) {
            if (frozen) Processes.resume(session.getPid());
            kill();
            unregisterReceiver(unplugged);
        }
        if (awake.isHeld()) awake.release();
        media.release();
        super.onDestroy();
    }

    @Override
    public void onAudioFocusChange(int change) {
        if (change == AudioManager.AUDIOFOCUS_GAIN) {
            if (interrupted) play();
        } else if (change == AudioManager.AUDIOFOCUS_LOSS) {
            pause();
        } else if (change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT && playing) {
            silence();                              // the focus stays ours, so its return is told
            interrupted = true;
        }                                           // for a short notice Android itself turns the music down
    }

    // -- what the phone shows
    private void tell() {
        if (closing) return;
        media.setPlaybackState(new PlaybackState.Builder()
            .setState(playing ? PlaybackState.STATE_PLAYING : PlaybackState.STATE_PAUSED,
                PlaybackState.PLAYBACK_POSITION_UNKNOWN, 1f)
            .setActions(PlaybackState.ACTION_PLAY | PlaybackState.ACTION_PAUSE | PlaybackState.ACTION_PLAY_PAUSE
                | PlaybackState.ACTION_STOP | PlaybackState.ACTION_SKIP_TO_NEXT)
            .addCustomAction(CLOSE, getString(R.string.close), R.drawable.ic_close).build());
        String[] t = title();
        media.setMetadata(new MediaMetadata.Builder().putString(MediaMetadata.METADATA_KEY_TITLE, t[0])
            .putString(MediaMetadata.METADATA_KEY_ARTIST, t[1])
            .putBitmap(MediaMetadata.METADATA_KEY_ALBUM_ART, art).build());
        getSystemService(NotificationManager.class).notify(1, notification());
        if (screen != null) screen.onPlaying(playing);
    }

    /** The track, and its style and mood: JungleKit writes both into the terminal's title. */
    private String[] title() {
        String s = session == null ? null : session.getTitle();
        int cut = s == null ? -1 : s.indexOf(" — ");
        return cut < 0 ? new String[] {getString(R.string.app_name), ""}
            : new String[] {s.substring(0, cut), s.substring(cut + 3)};
    }

    private Notification notification() {
        String[] t = title();
        Notification.Builder b = new Notification.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_note).setLargeIcon(art).setContentTitle(t[0]).setContentText(t[1])
            .setContentIntent(openApp()).setDeleteIntent(order(CLOSE))
            .setVisibility(Notification.VISIBILITY_PUBLIC).setCategory(Notification.CATEGORY_TRANSPORT)
            .setShowWhen(false).setOngoing(playing)
            .addAction(playing ? button(R.drawable.ic_pause, R.string.pause, PAUSE) : button(R.drawable.ic_play, R.string.play, PLAY))
            .addAction(button(R.drawable.ic_next, R.string.next, NEXT))
            .addAction(button(R.drawable.ic_close, R.string.close, CLOSE))
            .setStyle(new Notification.MediaStyle().setMediaSession(media.getSessionToken()).setShowActionsInCompactView(0, 1));
        if (Build.VERSION.SDK_INT >= 31) b.setForegroundServiceBehavior(Notification.FOREGROUND_SERVICE_IMMEDIATE);
        return b.build();
    }

    private Notification.Action button(int icon, int text, String action) {
        return new Notification.Action.Builder(Icon.createWithResource(this, icon), getString(text), order(action)).build();
    }

    private PendingIntent order(String action) {
        return PendingIntent.getService(this, 0, new Intent(this, PlayerService.class).setAction(action), PendingIntent.FLAG_IMMUTABLE);
    }

    private PendingIntent openApp() {
        return PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class), PendingIntent.FLAG_IMMUTABLE);
    }

    // -- the session's events
    @Override public void onTextChanged(TerminalSession s) { if (screen != null) screen.onDrawn(); }
    @Override public void onTitleChanged(TerminalSession s) { tell(); }
    @Override public void onSessionFinished(TerminalSession s) {
        Log.i(TAG, "JungleKit ended with status " + s.getExitStatus());
        ended(closing || s.getExitStatus() == 0);
    }
    @Override public void onCopyTextToClipboard(TerminalSession s, String text) { }
    @Override public void onPasteTextFromClipboard(TerminalSession s) { }
    @Override public void onBell(TerminalSession s) { }
    @Override public void onColorsChanged(TerminalSession s) { }
    @Override public void onTerminalCursorStateChange(boolean state) { }
    @Override public Integer getTerminalCursorStyle() { return null; }
    @Override public void logError(String t, String m) { Log.e(t, m); }
    @Override public void logWarn(String t, String m) { Log.w(t, m); }
    @Override public void logInfo(String t, String m) { Log.i(t, m); }
    @Override public void logDebug(String t, String m) { }
    @Override public void logVerbose(String t, String m) { }
    @Override public void logStackTraceWithMessage(String t, String m, Exception e) { Log.e(t, m, e); }
    @Override public void logStackTrace(String t, Exception e) { Log.e(t, "", e); }
}
