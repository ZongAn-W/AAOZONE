from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(r"E:\AAOzone")
FIG_DIR = ROOT / "figures"
OUT = FIG_DIR / "figure1_motivation_nonstationarity_premium_preview.png"

PANELS = {
    "a": FIG_DIR / "ls_nonstationarity_A_latitude_ls_heatmap.png",
    "b": FIG_DIR / "ls_nonstationarity_B_temperature_response.png",
    "c": FIG_DIR / "ls_nonstationarity_C_solar_response.png",
    "d": FIG_DIR / "ls_nonstationarity_D_conditional_ls_curve.png",
}

TITLES = {
    "a": "Seasonal migration",
    "b": "Temperature-conditioned branching",
    "c": "Solar-flux-conditioned branching",
    "d": "Residual phase signal",
}

CROPS = {
    # Crop out old oversized titles while retaining axes and labels.
    "a": (0, 130, 2254, 1384),
    "b": (0, 130, 2134, 1354),
    "c": (0, 130, 2134, 1354),
    "d": (0, 130, 2134, 1354),
}


def font(size: int, bold: bool = False):
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibrib.ttf" if bold else r"C:\Windows\Fonts\calibri.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def crop_panel(key: str) -> Image.Image:
    im = Image.open(PANELS[key]).convert("RGB")
    im = im.crop(CROPS[key])
    return ImageOps.expand(im, border=1, fill="#d7dce2")


def fit_cover(im: Image.Image, size: tuple[int, int]) -> Image.Image:
    return ImageOps.contain(im, size, Image.Resampling.LANCZOS)


def paste_panel(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    key: str,
    box: tuple[int, int, int, int],
    title_font,
    label_font,
):
    x0, y0, x1, y1 = box
    label = f"({key})"
    title = TITLES[key]
    draw.text((x0, y0), label, font=label_font, fill="#1f2933")
    draw.text((x0 + 64, y0 + 8), title, font=title_font, fill="#1f2933")

    panel_top = y0 + 58
    panel = fit_cover(crop_panel(key), (x1 - x0, y1 - panel_top))
    px = x0 + (x1 - x0 - panel.width) // 2
    py = panel_top + (y1 - panel_top - panel.height) // 2
    canvas.paste(panel, (px, py))


def main():
    for p in PANELS.values():
        if not p.exists():
            raise FileNotFoundError(p)

    w, h = 3000, 1800
    canvas = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(canvas)

    title_font = font(36, True)
    label_font = font(42, True)
    small_font = font(26)
    header_font = font(54, True)

    draw.text((105, 58), "Solar longitude organizes Martian ozone into distinct response regimes", font=header_font, fill="#17212b")
    draw.text(
        (108, 126),
        "Observational motivation for phase-conditioned spatial representation",
        font=small_font,
        fill="#657084",
    )

    # Journal-style asymmetric layout: one dominant evidence panel, three supporting panels.
    left = (105, 210, 1665, 1600)
    right_x0, right_x1 = 1755, 2895
    gap = 50
    panel_h = (1600 - 210 - 2 * gap) // 3
    boxes = {
        "a": left,
        "b": (right_x0, 210, right_x1, 210 + panel_h),
        "c": (right_x0, 210 + panel_h + gap, right_x1, 210 + 2 * panel_h + gap),
        "d": (right_x0, 210 + 2 * (panel_h + gap), right_x1, 1600),
    }

    for key in ("a", "b", "c", "d"):
        paste_panel(canvas, draw, key, boxes[key], title_font, label_font)

    # Minimal visual legend for the logical role of the panels.
    draw.rounded_rectangle((105, 1642, 2895, 1724), radius=16, fill="#f8fafc", outline="#dbe2ea", width=2)
    draw.text(
        (138, 1664),
        "Key message: O3 seasonality is not only a background drift; response branches remain separated after conditioning on environmental variables.",
        font=small_font,
        fill="#3d4754",
    )

    canvas.save(OUT, dpi=(300, 300))
    print(OUT)


if __name__ == "__main__":
    main()
