// SPDX-License-Identifier: AGPL-3.0-or-later
package io.github.whp199.junglekit;

import android.content.Context;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.widget.Button;
import android.widget.LinearLayout;

import java.util.function.Consumer;

/** The buttons over the picture. A tap on the picture brings them up; they leave by themselves while it plays. */
final class Controls extends LinearLayout {
    private static final int SHOWN_MS = 8000, LIT = 0xFF39D98A, PLAIN = 0xB3202428;

    private final Runnable playPause;
    private final Consumer<String> press;
    private final Runnable hide = () -> setVisibility(GONE);
    private Button main;
    private boolean playing = true;

    /** @param press gets the JungleKit key of a button */
    Controls(Context c, Runnable playPause, Consumer<String> press) {
        super(c);
        this.playPause = playPause;
        this.press = press;
        setOrientation(VERTICAL);
        build(false);
    }

    /** One row of buttons where there is room for it, else two. */
    void build(boolean wide) {
        removeAllViews();
        LinearLayout a = row(), b = wide ? a : row();
        main = button(a, R.string.pause, LIT, playPause);
        key(a, R.string.next, "n");
        key(a, R.string.drop, " ");
        key(b, R.string.scene_back, "\033[D");
        key(b, R.string.scene_on, "\033[C");
        key(b, R.string.style, "g");
        key(b, R.string.mood, "b");
        setPlaying(playing);
    }

    boolean isPlaying() { return playing; }

    void setPlaying(boolean on) {
        playing = on;
        main.setText(on ? R.string.pause : R.string.play);
        show();
    }

    void show() {
        removeCallbacks(hide);
        setVisibility(VISIBLE);
        if (playing) postDelayed(hide, SHOWN_MS);       // in a pause they are the way out of it
    }

    void toggle() {
        if (getVisibility() == VISIBLE && playing) {
            removeCallbacks(hide);
            setVisibility(GONE);
        } else {
            show();
        }
    }

    private LinearLayout row() {
        LinearLayout r = new LinearLayout(getContext());
        addView(r, new LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT));
        return r;
    }

    private void key(LinearLayout row, int text, String key) {
        button(row, text, PLAIN, () -> press.accept(key));
    }

    private Button button(LinearLayout row, int text, int color, Runnable action) {
        float dp = getResources().getDisplayMetrics().density;
        Button b = new Button(getContext());
        b.setText(text);
        b.setAllCaps(false);
        b.setSingleLine();
        b.setTextSize(15);
        b.setTextColor(color == LIT ? Color.BLACK : Color.WHITE);
        b.setPadding(0, 0, 0, 0);
        b.setMinWidth(0);
        b.setMinimumWidth(0);
        b.setStateListAnimator(null);
        b.setFocusable(false);                          // the keyboard stays with the terminal
        GradientDrawable shape = new GradientDrawable();
        shape.setColor(color);
        shape.setCornerRadius(14 * dp);
        b.setBackground(new RippleDrawable(ColorStateList.valueOf(0x66FFFFFF), shape, null));
        b.setOnClickListener(v -> { action.run(); show(); });
        LayoutParams p = new LayoutParams(0, Math.round(52 * dp), 1);
        int gap = Math.round(3 * dp);
        p.setMargins(gap, gap, gap, gap);
        row.addView(b, p);
        return b;
    }
}
