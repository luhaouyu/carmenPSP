package com.godseaterburst.port;

import android.content.Context;
import android.content.res.AssetManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.ColorFilter;
import android.graphics.LightingColorFilter;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.Typeface;

import java.io.InputStream;

/**
 * Zero-allocation O(1) bitmap atlas and Genshin-style minimalist monochrome white frosted-glass
 * button renderer for Dissidia: Final Fantasy touch icons under assets/dissidia_icons/.
 */
public final class DissidiaIconAtlas {
    private static final String ASSET_DIR = "dissidia_icons/";

    public static final int D_NONE   = 0;
    public static final int D_BRAVE  = 101;
    public static final int D_HP     = 102;
    public static final int D_JUMP   = 103;
    public static final int D_DASH   = 104;
    public static final int D_GUARD  = 105;
    public static final int D_LOCK   = 106;
    public static final int D_EX     = 107;
    public static final int D_SUMMON = 108;

    private final Bitmap[] icons = new Bitmap[9];
    private boolean loaded = false;

    private final Paint fillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint strokePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint bmpPaint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF dst = new RectF();

    private final ColorFilter pressedWhiteFilter = new LightingColorFilter(0xFFFFFFFF, 0x00262626);

    public DissidiaIconAtlas() {
        strokePaint.setStyle(Paint.Style.STROKE);
        strokePaint.setStrokeCap(Paint.Cap.ROUND);
        textPaint.setTextAlign(Paint.Align.CENTER);
        textPaint.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
    }

    public void ensureLoaded(Context ctx) {
        if (loaded || ctx == null) return;
        loaded = true;
        AssetManager am = ctx.getAssets();
        icons[1] = loadBmp(am, "dissidia_brave.png");
        icons[2] = loadBmp(am, "dissidia_hp.png");
        icons[3] = loadBmp(am, "dissidia_jump.png");
        icons[4] = loadBmp(am, "dissidia_dash.png");
        icons[5] = loadBmp(am, "dissidia_guard.png");
        icons[6] = loadBmp(am, "dissidia_lock.png");
        icons[7] = loadBmp(am, "dissidia_ex.png");
        icons[8] = loadBmp(am, "dissidia_summon.png");
    }

    private static Bitmap loadBmp(AssetManager am, String name) {
        try (InputStream in = am.open(ASSET_DIR + name)) {
            BitmapFactory.Options opts = new BitmapFactory.Options();
            opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
            return BitmapFactory.decodeStream(in, null, opts);
        } catch (Exception ignored) {
            return null;
        }
    }

    public static boolean isDissidiaIcon(int iconType) {
        return iconType >= D_BRAVE && iconType <= D_SUMMON;
    }

    public void drawButton(Canvas c, float cx, float cy, float r,
                           int iconType, String hint, int hintSide,
                           boolean pressed, boolean selectedForEdit, float opacity) {
        int slot = iconType - 100;
        if (slot < 1 || slot >= icons.length) return;

        // Clean Genshin-style soft white press ripple
        if (pressed) {
            fillPaint.setColor(LiquidGlassTheme.withAlpha(0xFFFFFF, Math.round(0x22 * opacity)));
            c.drawCircle(cx, cy, r * 1.10f, fillPaint);
        }

        // Ultra-clean frosted dark translucent body (zero colored tint)
        fillPaint.setColor(LiquidGlassTheme.withAlpha(pressed ? 0xFFFFFF : 0x000000,
                Math.round((pressed ? 0x36 : 0x2A) * opacity)));
        c.drawCircle(cx, cy, r, fillPaint);

        // Minimalist crisp pure-white hairline border (Genshin Impact HUD style)
        strokePaint.setStrokeWidth(Math.max(1.3f, r * (selectedForEdit ? 0.072f : 0.036f)));
        strokePaint.setColor(selectedForEdit ? 0xFFFFD43B
                : LiquidGlassTheme.withAlpha(0xFFFFFF, Math.round((pressed ? 0xF5 : 0x8C) * opacity)));
        c.drawCircle(cx, cy, r, strokePaint);

        // Crisp pure-white RPG emblem bitmap
        Bitmap bmp = icons[slot];
        if (bmp != null && !bmp.isRecycled()) {
            float half = r * 0.72f;
            dst.set(cx - half, cy - half, cx + half, cy + half);
            bmpPaint.setAlpha(Math.max(36, Math.min(255, Math.round((pressed ? 255f : 236f) * opacity))));
            bmpPaint.setColorFilter(pressed ? pressedWhiteFilter : null);
            c.drawBitmap(bmp, null, dst, bmpPaint);
            bmpPaint.setColorFilter(null);
        }

        // Clean white action hint label
        if (hint != null && !hint.isEmpty()) {
            float hs = r * 0.26f;
            textPaint.setTextSize(hs);
            textPaint.setColor(LiquidGlassTheme.withAlpha(0xFFFFFF, Math.round(0xC0 * opacity)));
            if (hintSide < 0) {
                textPaint.setTextAlign(Paint.Align.RIGHT);
                c.drawText(hint, cx - r * 1.12f, cy + hs * 0.35f, textPaint);
            } else if (hintSide == 1) {
                textPaint.setTextAlign(Paint.Align.LEFT);
                c.drawText(hint, cx + r * 1.12f, cy + hs * 0.35f, textPaint);
            } else if (hintSide == 2) {
                textPaint.setTextAlign(Paint.Align.CENTER);
                c.drawText(hint, cx, cy + r * 1.28f, textPaint);
            } else {
                textPaint.setTextAlign(Paint.Align.CENTER);
                c.drawText(hint, cx, cy - r * 1.10f, textPaint);
            }
            textPaint.setTextAlign(Paint.Align.CENTER);
        }
    }
}
