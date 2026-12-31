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
 * Zero-allocation O(1) bitmap atlas and crystal-frosted button renderer for custom
 * Dissidia: Final Fantasy Action-RPG touch control icons under assets/dissidia_icons/.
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

    private final ColorFilter pressedCrystalFilter = new LightingColorFilter(0xFFD8F3FF, 0x00183654);
    private final ColorFilter pressedGoldFilter    = new LightingColorFilter(0xFFFFF4C2, 0x00322400);

    public DissidiaIconAtlas() {
        strokePaint.setStyle(Paint.Style.STROKE);
        strokePaint.setStrokeCap(Paint.Cap.ROUND);
        textPaint.setTextAlign(Paint.Align.CENTER);
        textPaint.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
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
        boolean isSpecial = (iconType == D_EX || iconType == D_SUMMON);
        boolean isPrimary = (iconType == D_BRAVE || iconType == D_HP);

        // Soft sapphire/gold crystal halo when pressed
        int accentRgb = isSpecial ? 0xFBBF24 : (isPrimary ? 0x60A5FA : 0x93C5FD);
        if (pressed) {
            fillPaint.setColor(LiquidGlassTheme.withAlpha(accentRgb, Math.round(0x40 * opacity)));
            c.drawCircle(cx, cy, r * 1.15f, fillPaint);
        }

        // Translucent frosted midnight-crystal body
        int bodyRgb = pressed ? accentRgb : (isSpecial ? 0x161224 : 0x0A101C);
        int bodyAlpha = Math.round((pressed ? 0x48 : 0x3C) * opacity);
        fillPaint.setColor(LiquidGlassTheme.withAlpha(bodyRgb, bodyAlpha));
        c.drawCircle(cx, cy, r, fillPaint);

        // Subtle inner crystal ring
        strokePaint.setStrokeWidth(Math.max(1.0f, r * 0.030f));
        strokePaint.setColor(LiquidGlassTheme.withAlpha(accentRgb, Math.round((pressed ? 0xAA : 0x46) * opacity)));
        c.drawCircle(cx, cy, r * 0.86f, strokePaint);

        // Crisp outer rim
        strokePaint.setStrokeWidth(Math.max(1.6f, r * (selectedForEdit ? 0.080f : (isPrimary ? 0.052f : 0.044f))));
        strokePaint.setColor(selectedForEdit ? 0xFFFFD43B
                : LiquidGlassTheme.withAlpha(pressed ? 0xFFFFFF : accentRgb, Math.round((pressed ? 0xFF : 0xBA) * opacity)));
        c.drawCircle(cx, cy, r, strokePaint);

        // Luminous RPG emblem bitmap
        Bitmap bmp = icons[slot];
        if (bmp != null && !bmp.isRecycled()) {
            float half = r * 0.72f;
            dst.set(cx - half, cy - half, cx + half, cy + half);
            bmpPaint.setAlpha(Math.max(36, Math.min(255, Math.round((pressed ? 255f : 238f) * opacity))));
            bmpPaint.setColorFilter(pressed ? (isSpecial ? pressedGoldFilter : pressedCrystalFilter) : null);
            c.drawBitmap(bmp, null, dst, bmpPaint);
            bmpPaint.setColorFilter(null);
        }

        // Subtle action hint label
        if (hint != null && !hint.isEmpty()) {
            float hs = r * 0.27f;
            textPaint.setTextSize(hs);
            textPaint.setColor(LiquidGlassTheme.withAlpha(isSpecial ? 0xFEF08A : 0xE2E8F0, Math.round(0xCC * opacity)));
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
