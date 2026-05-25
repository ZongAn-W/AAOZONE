from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
OUT_BASE = FIG_DIR / "figure1_motivation_nonstationarity_faithful_sci"

PANELS = [
    (
        FIG_DIR / "ls_nonstationarity_A_latitude_ls_heatmap.png",
        "(a)",
        "Zonal-mean O3 seasonal migration",
        (0, 92, 2254, 1384),
    ),
    (
        FIG_DIR / "ls_nonstationarity_B_temperature_response.png",
        "(b)",
        "O3 response under similar temperature",
        (0, 92, 2134, 1354),
    ),
    (
        FIG_DIR / "ls_nonstationarity_C_solar_response.png",
        "(c)",
        "O3 response under similar solar flux",
        (0, 92, 2134, 1354),
    ),
    (
        FIG_DIR / "ls_nonstationarity_D_conditional_ls_curve.png",
        "(d)",
        "Residual Ls dependence after conditioning",
        (0, 92, 2134, 1354),
    ),
]


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "arialbd.ttf" if bold else "arial.ttf",
        "Arial Bold.ttf" if bold else "Arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def crop_and_fit(path: Path, crop: tuple[int, int, int, int], box: tuple[int, int]) -> Image.Image:
    im = Image.open(path).convert("RGB").crop(crop)
    im.thumbnail(box, Image.Resampling.LANCZOS)
    return im


def main() -> None:
    for path, _, _, _ in PANELS:
        if not path.exists():
            raise FileNotFoundError(path)

    # Large enough for Word insertion and still crisp after downscaling.
    canvas_w, canvas_h = 4200, 3000
    margin_l, margin_r = 145, 110
    margin_t, margin_b = 115, 95
    gap_x, gap_y = 145, 145
    title_h = 82
    cell_w = (canvas_w - margin_l - margin_r - gap_x) // 2
    cell_h = (canvas_h - margin_t - margin_b - gap_y) // 2
    image_box = (cell_w, cell_h - title_h)

    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)
    label_font = load_font(58, bold=True)
    title_font = load_font(42, bold=True)

    for idx, (path, label, title, crop) in enumerate(PANELS):
        row = idx // 2
        col = idx % 2
        cell_x = margin_l + col * (cell_w + gap_x)
        cell_y = margin_t + row * (cell_h + gap_y)

        panel = crop_and_fit(path, crop, image_box)
        label_x = cell_x - 78
        label_y = cell_y + 5
        title_x = cell_x + 4
        title_y = cell_y + 12
        draw.text((label_x, label_y), label, fill=(0, 0, 0), font=label_font)
        draw.text((title_x, title_y), title, fill=(0, 0, 0), font=title_font)

        panel_x = cell_x + (cell_w - panel.width) // 2
        panel_y = cell_y + title_h + (image_box[1] - panel.height) // 2
        canvas.paste(panel, (panel_x, panel_y))

    png_path = OUT_BASE.with_suffix(".png")
    pdf_path = OUT_BASE.with_suffix(".pdf")
    canvas.save(png_path, dpi=(600, 600))
    canvas.save(pdf_path, resolution=600.0)
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()
